# Deep Research Agent

An agentic AI research system that autonomously plans research tasks, searches the web, collects evidence, evaluates research completeness, performs iterative research, and generates structured reports with validated source references using LangGraph.

## Project Objective

Build a reliable AI research agent capable of conducting multi-step research and generating structured reports with traceable citations.

## Implemented Features

### Research Planning and Execution

- Automated research planning using an LLM.
- Structured research task generation.
- Critical and optional research task classification.
- Web search integration using Tavily.
- Evidence collection and validation using Pydantic.
- URL-based evidence deduplication.
- Research task status tracking.

### Evidence Evaluation and Iterative Research

- Evidence relevance, credibility, and coverage assessment.
- Missing and conflicting information identification.
- Critical information gating.
- Automatic follow-up research task generation.
- Duplicate search query prevention.
- Iterative research using conditional LangGraph routing.

### Report Generation

- Structured report generation using Pydantic schemas.
- Executive summary, research findings, limitations, and conclusion.
- Source ID validation.
- Automatic citation numbering.
- Reference generation from collected evidence.
- Complete and incomplete research status identification.
- Fallback report generation without additional LLM calls.
- Automatic Markdown report storage.
- Unique report filenames.

### Reliability and Resource Management

- Configurable search, LLM, and iteration limits.
- Execution-time checks and configurable search timeouts.
- Error handling and partial failure recovery.
- Input context optimization.
- Output length optimization.
- Reporter-specific reasoning effort configuration.
- Budget-aware retries for reporter rate-limit errors.
- API attempt tracking.
- Automated unit and integration testing.

## Current Architecture

```mermaid
flowchart TD
    A[Research Question] --> B[Planner]
    B --> C[Researcher]
    C --> D[Evaluator]
    D --> E{Termination Check}
    E -->|Continue| F[Follow-up Node]
    F --> G{Continue Research?}
    G -->|Yes| C
    G -->|No| H[Reporter]
    E -->|Stop| H
    H --> I{Report Generation}
    I -->|Successful| J[Validate Citations and Format Report]
    I -->|Failed or Blocked| K[Fallback Report]
    J -->|Valid| L[Save Markdown Report]
    J -->|Validation Failed| K
    K --> L
    L --> M[End]
```

## Research Workflow

1. The planner divides the research question into smaller research tasks.
2. The researcher searches the web and collects evidence.
3. The evaluator assesses evidence coverage and identifies missing information.
4. The termination check determines whether research should continue.
5. The follow-up node generates additional tasks for unresolved research gaps.
6. Research repeats until sufficient evidence is collected or a termination condition is reached.
7. The reporter generates a structured research report.
8. Citations are validated against collected evidence.
9. The report is formatted and saved as a Markdown file.
10. A fallback report is generated if structured report generation fails or is blocked.

## Critical Information Gating

A high coverage score alone does not guarantee sufficient research.

If the evaluator identifies missing critical information, the agent continues researching whenever execution budgets allow.

Unresolved critical information is preserved when research terminates because of execution limits.

## Citation Management

The LLM generates research findings using source IDs from collected evidence.

The citation management system:

- Validates cited source IDs.
- Rejects unknown source IDs.
- Assigns citation numbers in order of first appearance.
- Reuses citation numbers for repeated sources.
- Generates references using original source titles and URLs.

Citation validation ensures source traceability but does not independently verify factual support for every claim.

## Reliability and Failure Recovery

### Context Optimization

Evidence content is limited to 800 characters per source when preparing LLM requests.

Original collected evidence remains unchanged in the research state.

### Output Optimization

The reporter uses concise output instructions and low reasoning effort to reduce completion token consumption.

### Controlled Retries

The reporter retries HTTP 429 rate-limit errors using a budget-aware retry mechanism.

The mechanism:

- Reads the retry delay from API error information when available.
- Allows a maximum of two additional attempts.
- Checks remaining LLM call and execution-time budgets.
- Counts every attempted LLM invocation.
- Avoids retrying non-retryable errors.

### Fallback Reports

If structured report generation fails, the agent generates a basic report using collected evidence without requiring another LLM request.

This preserves research results even when report synthesis cannot be completed.

## Default Execution Limits

| Parameter | Default |
|---|---:|
| Maximum research iterations | 3 |
| Maximum search calls | 15 |
| Maximum LLM calls | 20 |
| Maximum results per search | 5 |
| Execution-time threshold | 300 seconds |
| Search timeout | 30 seconds |
| LLM request timeout | 30 seconds |
| Evidence context length per source | 800 characters |
| Maximum reporter retries | 2 |
| Reporter reasoning effort | Low |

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
| Markdown | Research report format |

## Installation

Install project dependencies:

```powershell
uv sync
```

Create the environment configuration file:

```powershell
Copy-Item .env.example .env
```

Configure the required API keys inside `.env`.

## Running the Research Agent

```powershell
uv run python main.py
```

Enter a research question when prompted.

The agent autonomously conducts research and displays the generated report along with an execution summary.

Generated reports are stored in:

```text
reports/
```

Example filename:

```text
research_20261210_224313_497b01f8.md
```

Generated reports and environment secrets are excluded from Git version control.

## Testing

```powershell
uv run python -m pytest tests/ -v
```

The automated test suite covers:

- Configuration and data models.
- State management.
- Research planning.
- Web search and evidence collection.
- Evidence evaluation.
- Follow-up research generation.
- Termination conditions.
- Graph integration.
- Citation management.
- Structured report generation.
- Fallback reports.
- Markdown storage.
- Context optimization.
- Controlled retries.

## Live Research Validation

### Day 4 — Iterative Research Workflow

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

### Day 5 — End-to-End Report Generation

Research question:

> What are the benefits, security risks, and limitations of Agentic AI in enterprise applications?

| Metric | Observed Result |
|---|---:|
| Research tasks | 4 |
| Evidence collected | 19 |
| Research iterations | 1 |
| Search calls | 4 |
| LLM attempts | 5 |
| Evaluator coverage score | 0.90 |
| Research findings | 5 |
| Cited sources | 8 |
| Critical information gaps | 0 |
| Unresolved errors | 0 |
| Termination reason | evidence_sufficient |
| Structured report generation | Successful |
| Markdown report storage | Successful |

The complete research and report generation workflow was successfully verified using Groq and Tavily.

Multiple research rounds were verified through mocked integration tests.

The coverage scores represent LLM estimates rather than independently measured research accuracy.

## Current Limitations

- Evidence coverage and credibility assessments depend on the LLM.
- Citation validation verifies source IDs rather than factual support for every claim.
- Source credibility is not independently verified.
- Evidence deduplication is URL-based rather than semantic.
- Search query deduplication uses basic text normalization.
- Context truncation may remove relevant information.
- Per-source context limits do not guarantee compliance with aggregate token limits.
- Execution-time checks do not enforce a strict end-to-end deadline.
- Controlled retries are currently implemented only for the reporter.
- Advanced structured logging and failure recovery are pending.
- Report generation remains dependent on provider availability and token limits.
- Live validation of multiple research iterations is pending.

## Development Progress

- [x] Day 1 — Project foundation
- [x] Day 2 — Configuration, models, state and research planner
- [x] Day 3 — Web search and researcher workflow
- [x] Day 4 — Evidence evaluation, critical gap identification and iterative research
- [x] Day 5 — Report generation and citation validation
- [ ] Day 6 — Advanced reliability and execution controls
- [ ] Day 7 — System evaluation and benchmarking
- [ ] Day 8 — Streamlit user interface
- [ ] Day 9 — Documentation and packaging
- [ ] Day 10 — Final validation

## Current Status

Under active development.

The complete research planning, evidence collection, evaluation, iterative research, and structured report generation workflow has been implemented.

Automated tests and live end-to-end execution have successfully verified the core workflow.

Further development will focus on reliability, observability, research quality, benchmarking, and user experience.