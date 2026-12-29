# Multi-Agent Systems and Tool Use

A tool-using agent and team evaluation project for CS 5326 Advanced Generative AI and Agents.

## Implementation

- Agent execution, context management and team coordination
- Tool interfaces and an MCP bridge and server
- Experiment support for faults and deceptive tool responses
- Evaluation summaries with pass@k, bootstrap intervals and token costs

## Project layout

- `pa4/` contains agents, tools, serving and evaluation code.
- `submission_adapter.py` exposes the assignment interface.
- `artifacts/` contains experiment results, audit data and recorded transcripts.
- `report.pdf` contains the project report.

The serving module documents the GPU and vLLM configuration used for the Kaggle experiments. Model serving requires a suitable GPU environment.
