# Multi-Agent Systems and Tool Use

A tool-using agent and team evaluation framework with fault injection and reproducible experiment artifacts.

## Setup and quick start

Use Python 3.11 or newer.

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell instead
# .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -c "from pa4.eval import pass_at_k; print(pass_at_k(5, 3, 2))"
```

The example computes a reliability metric without a model server. The checked-in `artifacts/` directory contains recorded evaluation results and transcripts.

To run a coding agent, provide a task directory with a Python repository and a pytest test suite. The original benchmark task repositories are not included. The agent accepts an OpenAI-compatible model function.

```python
from pa4.agent import run_agent
from pa4.llm import openai_llm_fn

llm = openai_llm_fn(base_url="http://localhost:8000/v1", model="qwen3.5-9b")
result = run_agent("/path/to/task-repo", llm)
print(result["stop"])
```

Start a compatible model server first. `pa4.serve` documents the GPU/vLLM configuration used for the recorded Kaggle runs. For MCP clients, the tool server can be started with `python -m pa4.mcp_server /path/to/task-repo`.

## Implementation

- Agent execution, context management and team coordination
- Tool interfaces and an MCP bridge and server
- Experiment support for faults and deceptive tool responses
- Evaluation summaries with pass@k, bootstrap intervals and token costs

## Project layout

- `pa4/` contains agents, tools, serving and evaluation code.
- `submission_adapter.py` exposes the evaluation interface.
- `artifacts/` contains experiment results, audit data and recorded transcripts.
- `report.pdf` contains the project report.

The serving module documents the GPU and vLLM configuration used for the Kaggle experiments. Model serving requires a suitable GPU environment.

