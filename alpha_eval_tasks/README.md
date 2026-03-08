# Alpha Eval Tasks

Evaluation framework for testing AI agents on quantitative trading strategy tasks.

## Setup

### 1. Install Docker

#### Linux (Ubuntu/Debian)

```bash
sudo apt-get update
sudo apt-get install docker.io docker-compose
sudo systemctl start docker
sudo systemctl enable docker
sudo usermod -aG docker $USER
```

Log out and back in for group changes to take effect.

#### macOS

1. Download and install [Docker Desktop](https://www.docker.com/products/docker-desktop/)
2. Open Docker Desktop app to start the Docker daemon
3. Verify installation:

```bash
docker --version
docker ps
```

### 2. Install Harbor

```bash
uv tool install harbor
```

### 3. Set API Key

```bash
export OPENROUTER_API_KEY="your-openrouter-api-key"
```

To persist across sessions, add to your shell config (`~/.bashrc` or `~/.zshrc`):

```bash
echo 'export OPENROUTER_API_KEY="your-key"' >> ~/.zshrc
source ~/.zshrc
```

## Running Tasks

```bash
harbor run -p ./tasks/nifty-alpha-challenge -a terminus-2 -m <model> -e docker -o ./jobs --export-traces
```

### Example

```bash
harbor run \
  -p ./tasks/nifty-alpha-challenge \
  -a terminus-2 \
  -m openrouter/anthropic/claude-sonnet-4 \
  -e docker \
  -n 2 \
  -k 5 \
  -o ./jobs \
  --export-traces
```

## Arguments

| Arg | Description | Default |
|-----|-------------|---------|
| `-p, --path` | Path to task directory | Required |
| `-a, --agent` | Agent name (`terminus-2`, `claude-code`, `aider`, etc.) | `oracle` |
| `-m, --model` | Model name (e.g., `openrouter/anthropic/claude-sonnet-4`) | Agent default |
| `-e, --env` | Environment type (`docker`, `modal`, `e2b`) | `docker` |
| `-o, --jobs-dir` | Output directory for results | `./jobs` |
| `-n, --n-concurrent` | Number of parallel trials | `4` |
| `-k, --n-attempts` | Number of attempts per trial | `1` |
| `--export-traces` | Export traces after completion | Off |
| `-q, --quiet` | Suppress progress output | Off |

## Available Agents

- `terminus-2` - Terminal-based agent
- `claude-code` - Claude Code CLI agent
- `aider` - Aider coding assistant
- `codex` - OpenAI Codex agent
- `swe-agent` - SWE-Agent

## Tasks

### nifty-alpha-challenge

Develop a trading strategy achieving Sharpe ratio ≥ 2.0 on NIFTY 50 index data.

- **Training**: 2010-2022 (13 years)
- **Testing**: 2023-2025 (hidden)
- **Threshold**: Sharpe ≥ 2.0

## Output Structure

```
jobs/
└── 2026-01-25__10-48-53/
    ├── config.json
    ├── result.json
    └── nifty-alpha-challenge__ABC123/
        ├── agent/
        │   ├── trajectory.json
        │   └── episode-*/
        └── verifier/
            ├── test-stdout.txt
            ├── ctrf.json
            └── reward.txt
```
