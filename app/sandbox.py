"""
Docker sandbox manager for agent evaluation.
Starts a container, executes commands inside it, reads/writes files.
Supports verification phase: copy test files + run test.sh inside container.
"""

import asyncio
import subprocess
import uuid
from pathlib import Path


TASK_DIR = Path(__file__).parent.parent / "alpha_eval_tasks" / "tasks" / "ipo-listing-prediction"
SANDBOX_IMAGE = "ipo-agent-sandbox"


def _run_sync(cmd: list[str], timeout: int = 60) -> tuple[int, str, str]:
    """Run a command synchronously — called via to_thread for Windows compatibility."""
    try:
        result = subprocess.run(cmd, capture_output=True, timeout=timeout)
        return result.returncode, result.stdout.decode(errors="replace"), result.stderr.decode(errors="replace")
    except subprocess.TimeoutExpired:
        return -1, "", "Command timed out"
    except Exception as e:
        return -1, "", str(e)


async def _run(cmd: list[str], timeout: int = 60) -> tuple[int, str, str]:
    return await asyncio.to_thread(_run_sync, cmd, timeout)


async def build_sandbox_image():
    """Build the Docker image for the agent sandbox."""
    dockerfile = TASK_DIR / "environment" / "Dockerfile"
    context = TASK_DIR / "environment"
    rc, out, err = await _run(
        ["docker", "build", "-t", SANDBOX_IMAGE, "-f", str(dockerfile), str(context)],
        timeout=120,
    )
    if rc != 0:
        raise RuntimeError(f"Docker build failed: {err[:500]}")
    return True


async def start_sandbox() -> str:
    """Start a new sandbox container. Returns container name."""
    container_name = f"ipo-sandbox-{uuid.uuid4().hex[:8]}"
    rc, out, err = await _run([
        "docker", "run", "-d",
        "--name", container_name,
        "--memory", "512m",
        "--cpus", "1",
        "--network", "none",
        SANDBOX_IMAGE,
        "sleep", "3600",
    ])
    if rc != 0:
        raise RuntimeError(f"Failed to start sandbox: {err}")
    return container_name


async def stop_sandbox(container_name: str):
    """Stop and remove the sandbox container."""
    await _run(["docker", "rm", "-f", container_name], timeout=15)


async def exec_in_sandbox(container_name: str, command: str, timeout: int = 30) -> tuple[int, str]:
    """Execute a command inside the sandbox. Returns (exit_code, output)."""
    rc, out, err = await _run(
        ["docker", "exec", container_name, "bash", "-c", command],
        timeout=timeout,
    )
    combined = out
    if err:
        combined += ("\n" + err if out else err)
    return rc, combined.strip()


async def read_file_in_sandbox(container_name: str, path: str) -> tuple[bool, str]:
    """Read a file from the sandbox."""
    rc, output = await exec_in_sandbox(container_name, f"cat '{path}'")
    if rc != 0:
        return False, f"Error reading {path}: {output}"
    return True, output


async def write_file_in_sandbox(container_name: str, path: str, content: str) -> tuple[bool, str]:
    """Write a file to the sandbox."""
    cmd = f"mkdir -p $(dirname '{path}') && cat > '{path}' << 'SANDBOX_EOF'\n{content}\nSANDBOX_EOF"
    rc, output = await exec_in_sandbox(container_name, cmd, timeout=10)
    if rc != 0:
        return False, f"Error writing {path}: {output}"
    return True, f"Successfully wrote {path}"


async def run_python_in_sandbox(container_name: str, code: str, timeout: int = 30) -> tuple[int, str]:
    """Run Python code in the sandbox."""
    cmd = f"cat > /tmp/_run.py << 'PYEOF'\n{code}\nPYEOF\ncd /workdir && python /tmp/_run.py 2>&1"
    return await exec_in_sandbox(container_name, cmd, timeout=timeout)


async def copy_file_to_sandbox(container_name: str, host_path: str, container_path: str) -> tuple[bool, str]:
    """Copy a file from host into the sandbox container using docker cp."""
    rc, out, err = await _run(
        ["docker", "cp", str(host_path), f"{container_name}:{container_path}"],
        timeout=15,
    )
    if rc != 0:
        return False, f"Error copying {host_path} -> {container_path}: {err}"
    return True, f"Copied {host_path} -> {container_path}"


async def run_verification(container_name: str) -> tuple[int, str, str]:
    """
    Run Harbor-style verification inside the container.

    1. Copy test.sh, test_state.py, and test.csv into the container
    2. Install pytest inside container
    3. Run test.sh
    4. Read /logs/verifier/reward.txt

    Returns: (exit_code, full_output, reward_value)
    """
    tests_dir = TASK_DIR / "tests"
    test_sh = tests_dir / "test.sh"
    test_state = tests_dir / "test_state.py"
    test_csv = tests_dir / "data" / "test.csv"

    # Create /tests directory structure inside container
    await exec_in_sandbox(container_name, "mkdir -p /tests/data /logs/verifier")

    # Copy test files into container
    ok1, _ = await copy_file_to_sandbox(container_name, str(test_sh), "/tests/test.sh")
    ok2, _ = await copy_file_to_sandbox(container_name, str(test_state), "/tests/test_state.py")
    ok3, _ = await copy_file_to_sandbox(container_name, str(test_csv), "/tests/data/test.csv")

    if not (ok1 and ok2 and ok3):
        return 1, "Failed to copy test files into container", "0.0"

    # Make test.sh executable
    await exec_in_sandbox(container_name, "chmod +x /tests/test.sh")

    # Run test.sh inside container (pytest is pre-installed in image)
    rc, output = await exec_in_sandbox(
        container_name,
        "bash /tests/test.sh 2>&1",
        timeout=120,
    )

    # Read reward
    _, reward = await exec_in_sandbox(container_name, "cat /logs/verifier/reward.txt 2>/dev/null || echo '0.0'")

    return rc, output, reward.strip()
