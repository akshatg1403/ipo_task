"""
IPO Listing Prediction - AI Agent Evaluation Server
True agent evaluation: multi-turn loop inside Docker sandbox
"""

import json
import asyncio
import re
from pathlib import Path

import requests
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .sandbox import (
    build_sandbox_image, start_sandbox, stop_sandbox,
    exec_in_sandbox, read_file_in_sandbox, write_file_in_sandbox,
    run_verification,
)

app = FastAPI(title="IPO Agent Evaluator")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).parent
TASK_DIR = BASE_DIR.parent / "alpha_eval_tasks" / "tasks" / "ipo-listing-prediction"
INSTRUCTION_MD = TASK_DIR / "instruction.md"

MAX_AGENT_TURNS = 25

MODELS = [
    {"id": "anthropic/claude-sonnet-4.6", "name": "Claude Sonnet 4.6"},
    {"id": "anthropic/claude-opus-4.6", "name": "Claude Opus 4.6"},
    {"id": "google/gemini-3-flash-preview", "name": "Gemini 3 Flash"},
    {"id": "google/gemini-3.1-pro-preview", "name": "Gemini 3.1 Pro"},
    {"id": "google/gemini-3.1-flash-lite-preview", "name": "Gemini 3.1 Flash Lite"},
    {"id": "openai/gpt-5.4", "name": "GPT-5.4"},
    {"id": "openai/gpt-5.2", "name": "GPT-5.2"},
    {"id": "openai/gpt-5.2-pro", "name": "GPT-5.2 Pro"},
    {"id": "deepseek/deepseek-v3.2", "name": "DeepSeek V3.2"},
    {"id": "deepseek/deepseek-v3.2-speciale", "name": "DeepSeek V3.2 Speciale"},
]

# ─── Tool definitions for OpenRouter function calling ───

AGENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from the working directory. Use this to examine the training data, instructions, or any file you've created.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to read, relative to /workdir or absolute. Examples: 'data/train.csv', '/workdir/solution.py'"
                    }
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write content to a file. Use this to create solution.py or any helper files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to write, relative to /workdir or absolute."
                    },
                    "content": {
                        "type": "string",
                        "description": "Full content to write to the file."
                    }
                },
                "required": ["path", "content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command in the sandbox. Use this to run Python scripts, install packages, list files, etc.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Shell command to execute. Working directory is /workdir."
                    }
                },
                "required": ["command"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "submit_solution",
            "description": "Submit your final solution. Call this ONLY when you are confident solution.py is correct and ready for evaluation. The solution must define predict_listing(df) -> pd.Series.",
            "parameters": {
                "type": "object",
                "properties": {
                    "message": {
                        "type": "string",
                        "description": "Brief description of your approach and expected accuracy."
                    }
                },
                "required": ["message"]
            }
        }
    },
]

SYSTEM_PROMPT = """You are an AI agent working inside a sandboxed Docker environment. Your goal is to solve a binary classification task: predict IPO listing outcomes.

## Environment
- Working directory: /workdir
- Task instructions: /workdir/instruction.md (READ THIS FIRST)
- Training data: /workdir/data/train.csv
- You MUST create: /workdir/solution.py with a predict_listing(df) function

## Tools
1. `read_file` - Read files in the sandbox
2. `write_file` - Create/overwrite files
3. `run_command` - Execute shell commands (python, pip, ls, etc.)
4. `submit_solution` - Submit when you're confident your solution works

## CRITICAL Workflow (you have limited turns — be efficient!)
1. Turn 1: Read instruction.md to understand requirements and constraints
2. Turn 2-3: Quickly explore training data (head, describe, value_counts, correlations)
3. Turn 4-6: Write solution.py with your prediction logic, test it with `python -c "..."`
4. Turn 7+: Iterate — fix errors, try different approaches, improve accuracy
5. Call submit_solution when your solution runs without errors

## Key Rules
- Write solution.py EARLY (by turn 4). A working simple solution is better than no solution.
- Your function must return 1 (premium) or 0 (discount) for each row
- Do NOT use listing_open, listing_close, or listing_gain_pct as input features (lookahead bias)
- Available libraries: pandas, numpy, scikit-learn (pre-installed)
- Test your solution locally: `python -c "import solution; import pandas as pd; df=pd.read_csv('data/train.csv'); print(solution.predict_listing(df).value_counts())"`"""


def _friendly_error(status_code: int, detail: str, model: str) -> str:
    d = detail.lower() if detail else ""
    if "insufficient" in d or "credits" in d or "balance" in d or "quota" in d or "billing" in d:
        return "Insufficient credits — your OpenRouter account has no balance. Please add credits at openrouter.ai"
    if "invalid" in d and ("key" in d or "auth" in d or "token" in d):
        return "Invalid API key — please check your OpenRouter API key and try again"
    if status_code == 401 or "unauthorized" in d or "authentication" in d:
        return "Invalid API key — please check your OpenRouter API key and try again"
    if status_code == 403 or "forbidden" in d or "access denied" in d:
        return "Access denied — your API key doesn't have permission for this model"
    if "not a valid model" in d or "model not found" in d or "no endpoints" in d:
        return f"Model unavailable — '{model}' is not available on OpenRouter right now"
    if "context length" in d or "too long" in d or "token limit" in d:
        return "Prompt too large — the training data exceeds this model's context window. Try a different model"
    if "rate limit" in d or status_code == 429:
        return "Rate limited — too many requests. Please wait a moment and try again"
    if "timeout" in d or "timed out" in d:
        return "Model timed out — the provider took too long to respond. Try again or pick a different model"
    if "overloaded" in d or "capacity" in d or "busy" in d:
        return "Model overloaded — the provider is at capacity. Try again later or pick a different model"
    if status_code == 402:
        return "Payment required — your OpenRouter account needs credits. Top up at openrouter.ai"
    if status_code == 503 or "unavailable" in d:
        return f"Service unavailable — '{model}' provider is temporarily down. Try a different model"
    short = detail[:200] if detail else "Unknown error"
    return f"API error ({status_code}): {short}"


async def sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _call_openrouter(api_key: str, model: str, messages: list, tools: list | None = None) -> dict:
    """Make a single OpenRouter API call with retry logic."""
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": 4096,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    max_retries = 3
    for attempt in range(1, max_retries + 1):
        resp = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=180,
        )

        if resp.status_code == 429:
            body_text = resp.text[:500].lower()
            if "insufficient" in body_text or "credits" in body_text or "balance" in body_text:
                return {"error": "Insufficient credits — your OpenRouter account has no balance. Please add credits at openrouter.ai"}
            if attempt < max_retries:
                import time
                time.sleep(2 ** attempt)
                continue
            return {"error": "Rate limited — too many requests. Please wait and try again"}

        if resp.status_code != 200:
            return {"error": _friendly_error(resp.status_code, resp.text[:500], model)}

        data = resp.json()

        if "error" in data:
            err = data["error"]
            err_msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
            return {"error": _friendly_error(err.get("code", 0) if isinstance(err, dict) else 0, err_msg, model)}

        if not data.get("choices"):
            return {"error": "No response from model"}

        return data

    return {"error": "Max retries exceeded"}


async def run_agent_pipeline(api_key: str, model: str):
    """True agent evaluation: multi-turn loop inside Docker sandbox."""

    container = None
    try:
        # ── Step 1: Build & start Docker sandbox ──
        yield await sse_event("step", {"step": 1, "name": "Starting Sandbox"})
        yield await sse_event("log", {"msg": "[SANDBOX] Building Docker image...", "type": "info"})

        try:
            await build_sandbox_image()
        except Exception as e:
            yield await sse_event("log", {"msg": f"[ERROR] Docker build failed: {e}", "type": "error"})
            yield await sse_event("done", {"error": f"Docker build failed: {e}"})
            return

        yield await sse_event("log", {"msg": "[SANDBOX] Docker image built", "type": "success"})
        yield await sse_event("log", {"msg": "[SANDBOX] Starting isolated container...", "type": "info"})

        try:
            container = await start_sandbox()
        except Exception as e:
            yield await sse_event("log", {"msg": f"[ERROR] Failed to start container: {e}", "type": "error"})
            yield await sse_event("done", {"error": f"Container start failed: {e}"})
            return

        yield await sse_event("log", {"msg": f"[SANDBOX] Container running: {container[:16]}...", "type": "success"})
        yield await sse_event("log", {"msg": "[SANDBOX] Isolated: no network, 512MB RAM, 1 CPU", "type": "info"})
        await asyncio.sleep(0.1)

        # Verify sandbox has the data
        rc, out = await exec_in_sandbox(container, "ls /workdir/data/train.csv && wc -l /workdir/data/train.csv")
        yield await sse_event("log", {"msg": f"[SANDBOX] Training data verified: {out.strip()}", "type": "success"})

        # Copy instruction.md into sandbox
        instruction = INSTRUCTION_MD.read_text(encoding="utf-8")
        await write_file_in_sandbox(container, "/workdir/instruction.md", instruction)
        yield await sse_event("log", {"msg": "[SANDBOX] instruction.md loaded into sandbox", "type": "success"})
        await asyncio.sleep(0.1)

        # ── Step 2: Agent loop ──
        yield await sse_event("step", {"step": 2, "name": "Agent Working"})
        yield await sse_event("log", {"msg": f"[AGENT] Starting agent loop (max {MAX_AGENT_TURNS} turns)...", "type": "info"})
        yield await sse_event("log", {"msg": f"[AGENT] Model: {model}", "type": "info"})
        await asyncio.sleep(0.1)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "You are now inside the sandbox. Start by reading the instruction.md and the training data, then build and test your solution. Use the tools to interact with the environment. When done, call submit_solution."},
        ]

        submitted = False
        total_tokens_in = 0
        total_tokens_out = 0

        for turn in range(1, MAX_AGENT_TURNS + 1):
            yield await sse_event("agent_turn", {"turn": turn, "max_turns": MAX_AGENT_TURNS})
            yield await sse_event("log", {"msg": f"", "type": "info"})
            yield await sse_event("log", {"msg": f"[AGENT] ── Turn {turn}/{MAX_AGENT_TURNS} ──", "type": "info"})

            # Inject turn warnings to prevent wasting turns
            if turn == MAX_AGENT_TURNS - 5:
                messages.append({
                    "role": "user",
                    "content": f"⚠️ WARNING: You have only {MAX_AGENT_TURNS - turn} turns left! If you haven't written solution.py yet, do it NOW. A simple rule-based approach is better than no solution."
                })
                yield await sse_event("log", {"msg": f"[SYSTEM] Turn warning injected ({MAX_AGENT_TURNS - turn} turns left)", "type": "warn"})
            elif turn == MAX_AGENT_TURNS - 2:
                messages.append({
                    "role": "user",
                    "content": "🚨 FINAL WARNING: Only 2 turns left! Write solution.py immediately if not done, then call submit_solution. Any working solution is better than none."
                })
                yield await sse_event("log", {"msg": "[SYSTEM] FINAL turn warning injected", "type": "warn"})

            # Call AI with tools
            yield await sse_event("log", {"msg": f"[AGENT] Thinking...", "type": "warn"})

            data = await asyncio.to_thread(
                _call_openrouter, api_key, model, messages, AGENT_TOOLS
            )

            if "error" in data:
                yield await sse_event("log", {"msg": f"[ERROR] {data['error']}", "type": "error"})
                yield await sse_event("done", {"error": data["error"]})
                return

            usage = data.get("usage", {})
            total_tokens_in += usage.get("prompt_tokens", 0)
            total_tokens_out += usage.get("completion_tokens", 0)

            choice = data["choices"][0]
            message = choice["message"]
            messages.append(message)

            # Handle text content
            if message.get("content"):
                text = message["content"].strip()
                # Show first 200 chars of agent's reasoning
                preview = text[:200] + ("..." if len(text) > 200 else "")
                yield await sse_event("log", {"msg": f"[AGENT] {preview}", "type": "info"})
                yield await sse_event("agent_thinking", {"text": text, "turn": turn})

            # Handle tool calls
            tool_calls = message.get("tool_calls", [])
            if not tool_calls:
                # No tool calls and no stop reason = agent is done thinking
                if choice.get("finish_reason") == "stop":
                    yield await sse_event("log", {"msg": "[AGENT] Agent finished without submitting. Checking for solution.py...", "type": "warn"})
                    # Try to extract solution anyway
                    ok, code = await read_file_in_sandbox(container, "/workdir/solution.py")
                    if ok:
                        submitted = True
                        yield await sse_event("log", {"msg": "[AGENT] Found solution.py in sandbox", "type": "success"})
                    break
                continue

            # Process each tool call
            tool_results = []
            for tc in tool_calls:
                fn_name = tc["function"]["name"]
                try:
                    fn_args = json.loads(tc["function"]["arguments"])
                except json.JSONDecodeError:
                    fn_args = {}

                yield await sse_event("agent_tool", {"tool": fn_name, "args": fn_args, "turn": turn})

                if fn_name == "read_file":
                    path = fn_args.get("path", "")
                    if not path.startswith("/"):
                        path = f"/workdir/{path}"
                    yield await sse_event("log", {"msg": f"[TOOL] read_file({path})", "type": "info"})
                    ok, content = await read_file_in_sandbox(container, path)
                    # Truncate very long files
                    if len(content) > 8000:
                        content = content[:8000] + f"\n... (truncated, {len(content)} chars total)"
                    result_str = content
                    yield await sse_event("log", {"msg": f"[TOOL] Read {len(content)} chars", "type": "success" if ok else "error"})

                elif fn_name == "write_file":
                    path = fn_args.get("path", "")
                    file_content = fn_args.get("content", "")
                    if not path.startswith("/"):
                        path = f"/workdir/{path}"
                    yield await sse_event("log", {"msg": f"[TOOL] write_file({path}, {len(file_content)} chars)", "type": "info"})
                    ok, result_str = await write_file_in_sandbox(container, path, file_content)
                    yield await sse_event("log", {"msg": f"[TOOL] {'Written' if ok else 'FAILED'}: {path}", "type": "success" if ok else "error"})
                    if path.endswith("solution.py"):
                        yield await sse_event("code", {"code": file_content})

                elif fn_name == "run_command":
                    command = fn_args.get("command", "")
                    yield await sse_event("log", {"msg": f"[TOOL] run_command: {command[:100]}", "type": "info"})
                    rc, output = await exec_in_sandbox(container, f"cd /workdir && {command}", timeout=30)
                    # Truncate long output
                    if len(output) > 5000:
                        output = output[:5000] + f"\n... (truncated)"
                    result_str = f"Exit code: {rc}\n{output}" if output else f"Exit code: {rc}"
                    log_type = "success" if rc == 0 else "error"
                    preview = output[:200] + ("..." if len(output) > 200 else "")
                    yield await sse_event("log", {"msg": f"[TOOL] (rc={rc}) {preview}", "type": log_type})

                elif fn_name == "submit_solution":
                    msg = fn_args.get("message", "")
                    yield await sse_event("log", {"msg": f"[AGENT] SUBMITTING: {msg}", "type": "success"})
                    submitted = True
                    result_str = "Solution submitted. Evaluation will begin."

                else:
                    result_str = f"Unknown tool: {fn_name}"
                    yield await sse_event("log", {"msg": f"[TOOL] Unknown tool: {fn_name}", "type": "error"})

                tool_results.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": result_str,
                })

            # Add tool results to conversation
            messages.extend(tool_results)

            if submitted:
                break

        yield await sse_event("log", {"msg": f"[AGENT] Total tokens: {total_tokens_in} in / {total_tokens_out} out", "type": "info"})
        await asyncio.sleep(0.1)

        # ── Step 3: Verify solution.py exists in sandbox ──
        yield await sse_event("step", {"step": 3, "name": "Checking Solution"})

        ok, solution_code = await read_file_in_sandbox(container, "/workdir/solution.py")
        if not ok:
            yield await sse_event("log", {"msg": "[ERROR] No solution.py found in sandbox!", "type": "error"})
            yield await sse_event("done", {"error": "Agent did not create solution.py"})
            return

        lines = len(solution_code.strip().split("\n"))
        yield await sse_event("log", {"msg": f"[CODE] solution.py found in sandbox ({lines} lines)", "type": "success"})
        yield await sse_event("code", {"code": solution_code})
        await asyncio.sleep(0.1)

        # ── Step 4: Run test.sh INSIDE Docker (Harbor-style verification) ──
        yield await sse_event("step", {"step": 4, "name": "Verifying (test.sh)"})
        yield await sse_event("log", {"msg": "[VERIFY] Copying hidden test data + test.sh into container...", "type": "info"})
        yield await sse_event("log", {"msg": "[VERIFY] Agent never saw test.csv — injecting now for grading", "type": "info"})
        yield await sse_event("log", {"msg": "[VERIFY] Running test.sh inside Docker container...", "type": "warn"})
        await asyncio.sleep(0.1)

        verify_rc, verify_output, reward_str = await run_verification(container)

        # Stream the test output line by line
        for line in verify_output.split("\n"):
            line = line.strip()
            if not line:
                continue
            if "PASSED" in line or "SUCCESS" in line:
                log_type = "success"
            elif "FAILED" in line or "ERROR" in line or "CHEATING" in line or "AssertionError" in line:
                log_type = "error"
            elif "WARNING" in line:
                log_type = "warn"
            else:
                log_type = "info"
            yield await sse_event("log", {"msg": f"[TEST] {line}", "type": log_type})

        # Parse reward
        try:
            reward = float(reward_str)
        except (ValueError, TypeError):
            reward = 0.0

        passed = verify_rc == 0 and reward > 0

        yield await sse_event("log", {"msg": "", "type": "info"})
        yield await sse_event("log", {"msg": "=" * 50, "type": "info"})
        yield await sse_event("log", {"msg": f"  REWARD:     {reward}", "type": "info"})
        yield await sse_event("log", {"msg": f"  VERDICT:    {'PASSED' if passed else 'FAILED'}", "type": "success" if passed else "error"})
        yield await sse_event("log", {"msg": f"  Agent Turns: {turn}/{MAX_AGENT_TURNS}", "type": "info"})
        yield await sse_event("log", {"msg": f"  Tokens:      {total_tokens_in + total_tokens_out}", "type": "info"})
        yield await sse_event("log", {"msg": "=" * 50, "type": "info"})

        result = {
            "passed": passed,
            "reward": reward,
            "agent_turns": turn,
            "total_tokens": total_tokens_in + total_tokens_out,
            "verify_output": verify_output,
        }

        yield await sse_event("done", {"result": result, "code": solution_code})

    finally:
        # Always clean up container
        if container:
            yield await sse_event("log", {"msg": "[SANDBOX] Cleaning up container...", "type": "info"})
            await stop_sandbox(container)
            yield await sse_event("log", {"msg": "[SANDBOX] Container destroyed", "type": "success"})


@app.get("/")
async def serve_frontend():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/api/models")
async def get_models():
    return MODELS


@app.get("/api/run-sse")
async def run_sse(api_key: str, model: str):
    return StreamingResponse(
        run_agent_pipeline(api_key, model),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
