# Deep Research Agent

An agentic AI research system that autonomously plans research tasks, searches the web, collects evidence, and manages research execution using LangGraph.

## Project Objective

Build a reliable AI research agent capable of conducting multi-step research and generating structured reports with verifiable citations.

## Implemented Features

- Automated research planning using an LLM.
- Structured research task generation.
- Web search integration using Tavily.
- Evidence collection and validation using Pydantic.
- URL-based evidence deduplication.
- Research task status tracking.
- Search execution limits and configurable timeouts.
- Error handling and partial failure recovery.
- LangGraph workflow orchestration.
- Automated unit and integration testing.

## Current Architecture

Research Question → Planner → Researcher → Updated Research State

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.11 | Programming language |
| uv | Package and environment management |
| LangChain | LLM integration |
| LangGraph | Agent workflow orchestration |
| Groq | LLM provider |
| GPT-OSS-20B | Language model |
| Tavily | Web search |
| Pydantic | Data validation |
| Pytest | Automated testing |

## Installation

Install project dependencies:

```powershell
uv sync
```

Create a `.env` file using `.env.example` and configure the required API keys.

## Testing

```powershell
uv run python -m pytest tests/ -v
```

## Development Progress

- [x] Day 1 — Project foundation
- [x] Day 2 — Configuration, models, state and research planner
- [x] Day 3 — Web search and researcher workflow
- [ ] Evidence evaluation
- [ ] Iterative research
- [ ] Report generation and citations
- [ ] Advanced reliability and execution controls

## Current Status

Under active development. The planner-to-researcher workflow has been successfully tested using real Groq and Tavily API calls.