# Deep Research Agent

An agentic AI research system that autonomously plans research tasks, searches the web, collects evidence, evaluates research completeness, and performs iterative research using LangGraph.

## Project Objective

Build a reliable AI research agent capable of conducting multi-step research and generating structured reports with verifiable citations.

## Implemented Features

- Automated research planning using an LLM.
- Structured research task generation.
- Critical and optional research task classification.
- Web search integration using Tavily.
- Evidence collection and validation using Pydantic.
- URL-based evidence deduplication.
- Research task status tracking.
- Evidence relevance, credibility, and coverage assessment.
- Missing and conflicting information identification.
- Critical information gating.
- Automatic follow-up research task generation.
- Duplicate search query prevention.
- Iterative research using conditional LangGraph routing.
- Configurable search, LLM, and iteration limits.
- Execution-time checks and configurable search timeouts.
- Error handling and partial failure recovery.
- Automated unit and integration testing.

## Current Architecture

```mermaid
flowchart TD
    A[Research Question] --> B[Planner]
    B --> C[Researcher]
    C --> D[Evaluator]
    D --> E{Termination Check}
    E -->|Continue| F[Follow-up Node]
    F --> G{New Tasks Available?}
    G -->|Yes| C
    G -->|No| H[End Research]
    E -->|Stop| H
```

## Research Workflow

1. The planner divides the research question into smaller research tasks.
2. The researcher searches the web and collects evidence.
3. The evaluator assesses evidence coverage and identifies missing information.
4. The termination check determines whether research should continue.
5. The follow-up node generates additional tasks for unresolved research gaps.
6. The workflow repeats until sufficient evidence is collected or an execution limit is reached.

## Critical Information Gating

A high coverage score alone does not guarantee sufficient research.

If the evaluator identifies missing critical information, the agent continues researching whenever execution budgets allow.

Unresolved critical information is preserved when research terminates because of execution limits.

## Default Execution Limits

| Parameter | Default |
|---|---:|
| Maximum research iterations | 3 |
| Maximum search calls | 15 |
| Maximum LLM calls | 20 |
| Maximum results per search | 5 |
| Execution-time threshold | 300 seconds |
| Search timeout | 30 seconds |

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

The automated test suite covers configuration, data models, state management, research planning, web search, evidence collection, evaluation, follow-up generation, termination conditions, and graph integration.

## Live Research Validation

Research question:

> What are the benefits, security risks, and limitations of Agentic AI?

| Metric | Observed Result |
|---|---:|
| Research tasks | 4 |
| Evidence collected | 20 |
| Research iterations | 1 |
| Search calls | 4 |
| LLM calls | 2 |
| Evaluator coverage score | 0.95 |
| Critical information gaps | 0 |
| Recorded errors | 0 |
| Termination reason | evidence_sufficient |

The live workflow successfully completed research using Groq and Tavily. Multiple research rounds were also verified through mocked integration tests.

## Current Limitations

- Evidence coverage and credibility assessments depend on the LLM and are not independently verified.
- Evidence deduplication is URL-based rather than semantic.
- Search query deduplication uses basic text normalization.
- Execution-time checks do not enforce a strict end-to-end deadline.
- Advanced retry and failure recovery mechanisms are not yet implemented.
- Structured report generation and citation validation are pending.

## Development Progress

- [x] Day 1 — Project foundation
- [x] Day 2 — Configuration, models, state and research planner
- [x] Day 3 — Web search and researcher workflow
- [x] Day 4 — Evidence evaluation, critical gap identification and iterative research
- [ ] Day 5 — Report generation and citation validation
- [ ] Day 6 — Advanced reliability and execution controls
- [ ] Day 7 — System evaluation and benchmarking
- [ ] Day 8 — Streamlit user interface
- [ ] Day 9 — Documentation and packaging
- [ ] Day 10 — Final validation

## Current Status

Under active development. The research planning, evidence collection, evaluation, and iterative research workflow has been implemented.

All current automated tests have passed, and the live research workflow has been successfully verified using Groq and Tavily.