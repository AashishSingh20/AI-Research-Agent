# Deep Research Agent

An agentic AI research system that autonomously plans research tasks, searches the web, collects evidence, evaluates research completeness, performs iterative research, and generates structured reports with validated source references using LangGraph.

## Project Objective

Build a reliable AI research agent capable of conducting multi-step research and generating structured reports with traceable citations, controlled resource consumption, and graceful failure recovery.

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

- LLM-based evidence relevance, credibility, and coverage assessment.
- Missing and conflicting information identification.
- Critical information gating.
- Automatic follow-up research task generation.
- Duplicate search query prevention.
- Iterative research using conditional LangGraph routing.

### Report Generation

- Structured report generation using Pydantic schemas.
- Executive summary, research findings, limitations, and conclusion.
- Source ID validation and automatic citation numbering.
- Reference generation from collected evidence.
- Separate research completion and report generation statuses.
- Fallback report generation without additional LLM calls.
- Automatic Markdown report storage with unique filenames.

### Reliability and Resource Management

- Centralized application configuration and validation.
- Configurable application logging.
- External API error classification.
- Budget-aware retries for LLM and search requests.
- Exponential backoff with configurable jitter.
- Provider-specified retry delay handling.
- Search, LLM, iteration, and execution-time budgets.
- Dynamic request timeout calculation.
- Reserved time and LLM resources for report generation.
- Evidence prioritization and aggregate context optimization.
- Graceful recovery from unexpected graph execution failures.
- Recovery from user interruptions using the latest available state.
- Emergency report generation if normal fallback generation fails.
- Execution metrics and resource utilization tracking.
- Automated unit and integration testing.

## Current Architecture

```mermaid
flowchart TD
    A[Research Question] --> B[Execution Wrapper]
    B --> C[Planner]
    C --> D{Planning Successful?}
    D -->|Yes| E[Researcher]
    D -->|No| J[Reporter]
    E --> F[Evaluator]
    F --> G{Termination Check}
    G -->|Continue| H[Follow-up Node]
    H --> I{Continue Research?}
    I -->|Yes| E
    I -->|No| J
    G -->|Stop| J
    J --> K{Structured Report Generation}
    K -->|Successful| L[Validate Citations and Format Report]
    K -->|Failed or Blocked| M[Fallback Report]
    L -->|Valid| N[Save Markdown Report]
    L -->|Validation Failed| M
    M --> N
    N --> O[Execution Metrics]
    B -.->|Unexpected Failure or Interruption| P[Recover Latest Available State]
    P --> Q[Fallback or Emergency Report]
    Q --> R[Attempt Report Storage]
    R --> O
    O --> S[End]
```

## Research Workflow

1. Validate application configuration and initialize the research state.
2. Generate structured research tasks using the planner.
3. Search the web and collect validated evidence.
4. Prepare an optimized evidence context for evaluation.
5. Evaluate evidence coverage and identify unresolved information.
6. Check termination conditions and available execution budgets.
7. Generate follow-up research tasks when necessary.
8. Repeat research while sufficient resources remain.
9. Generate a structured report or a fallback report.
10. Validate citation IDs and format the report.
11. Save the report as a Markdown file.
12. Display execution metrics and resource utilization.

## Critical Information Gating

A high coverage score alone does not guarantee sufficient research.

If the evaluator identifies missing critical information, the agent continues researching whenever execution budgets allow.

Unresolved critical information identified by the evaluator is preserved when research terminates because of execution limits.

## Citation Management

The LLM generates research findings using source IDs from the evidence supplied during report generation.

The citation management system:

- Validates cited source IDs.
- Rejects unknown source IDs.
- Assigns citation numbers in order of first appearance.
- Reuses citation numbers for repeated sources.
- Generates references using original source titles and URLs.

Citation validation ensures source traceability but does not independently verify factual support for every claim.

## Reliability and Failure Recovery

### Centralized Logging

Application components use centralized Python logging to record:

- Research workflow progress.
- API attempts and retry activity.
- Evidence collection and context preparation.
- Budget consumption and termination conditions.
- Report generation and storage.
- Unexpected execution failures.

The logging level is configurable through application settings.

### Error Classification

External API errors are classified to distinguish retryable failures from non-retryable failures.

This prevents unnecessary retries and enables more predictable failure handling.

### Controlled Retries

LLM and search requests use budget-aware retry mechanisms.

The retry system:

- Supports configurable exponential backoff and jitter.
- Uses provider-specified retry delays when available.
- Allows a configurable number of additional attempts.
- Checks remaining execution time and API call budgets.
- Tracks attempted API requests.
- Avoids retrying non-retryable failures.

Successfully recovered errors are logged but are not necessarily included in the final unresolved error list.

### Execution Budget Management

The agent enforces configurable limits for research iterations, search calls, and LLM calls.

Execution-time checks and dynamic request timeouts reduce the risk of excessive execution duration.

Time and LLM calls can be reserved for final report generation to prevent research from consuming all available resources.

### Context Optimization

Evidence preparation uses configurable per-source and aggregate character limits.

The optimization process:

- Prioritizes evidence associated with critical research tasks.
- Uses available relevance scores to prioritize evidence.
- Shortens individual evidence content when necessary.
- Restricts the total serialized evidence context.
- Tracks included, omitted, and shortened evidence.

Original collected evidence remains unchanged in the research state.

Character-based limits are not equivalent to exact model token limits.

### Output Optimization

The reporter uses concise output instructions and low reasoning effort to reduce completion token consumption.

### Graceful Execution Recovery

The execution wrapper tracks the latest available graph state during execution.

If an unexpected graph failure or user interruption occurs, the agent attempts to:

- Preserve the latest available research state.
- Record the termination reason.
- Generate a fallback report.
- Generate an emergency report if normal fallback generation fails.
- Save available research results.

Recovery is limited to available state snapshots. Work performed inside an unfinished node may not be preserved.

### Fallback Reports

If structured report generation fails or is blocked by execution limits, the agent generates a basic report using collected evidence without requiring another LLM request.

Research completion and report synthesis are treated separately. Sufficient evidence may be available even when a complete synthesized report cannot be generated.

### Execution Metrics

The CLI displays:

- Total execution duration.
- Completed, failed, and pending research tasks.
- Evidence count.
- Estimated evidence coverage.
- Research iteration count.
- Search and LLM call counts.
- Resource budget utilization.
- Termination reason.
- Report generation and storage status.
- Recorded error count.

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
| Aggregate serialized evidence context | 24,000 characters |
| Maximum retries per request | 2 |
| Retry base delay | 1 second |
| Maximum exponential backoff delay | 60 seconds |
| Maximum retry jitter | 1 second |
| Report time reserve | 30 seconds |
| Report LLM call reserve | 1 |
| LLM temperature | 0.0 |
| Reporter reasoning effort | Low |
| Logging level | INFO |

These settings are configurable through environment variables.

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
| Pydantic Settings | Application configuration |
| Python Logging | Application observability |
| Pytest | Automated testing |
| pytest-cov | Test coverage measurement |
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

The current research workflow uses Groq and Tavily.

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

Generated reports, environment secrets, and test coverage artifacts are excluded from Git version control.

## Testing

Run the automated test suite:

```powershell
uv run python -m pytest tests/ -v
```

Run tests with statement coverage measurement:

```powershell
uv run python -m pytest --cov=research_agent --cov=main --cov-report=term-missing -q
```

### Test Coverage

Observed results on December 16, 2026:

| Metric | Result |
|---|---:|
| Total test cases | 467 |
| Passed | 467 |
| Failed | 0 |
| Statement coverage | 98% |
| Total executable statements | 1,050 |
| Covered statements | 1,028 |
| Uncovered statements | 22 |
| Test execution duration | 4.47 seconds |

### Critical Component Coverage

| Component | Statement Coverage |
|---|---:|
| Configuration | 100% |
| Execution recovery | 100% |
| Graph orchestration | 100% |
| Data models | 100% |
| Follow-up research | 100% |
| Conditional routing | 100% |
| Budget management | 100% |
| Error classification | 100% |
| Citation management | 100% |
| Logging utilities | 100% |
| Execution metrics | 100% |
| Reporter | 98% |
| Context optimization | 98% |
| Retry mechanism | 97% |
| Evaluator | 97% |
| Researcher | 94% |

The automated test suite covers configuration, models, state management, planning, evidence collection, evaluation, follow-up research, graph integration, citation management, reporting, context optimization, retries, budget enforcement, failure recovery, logging, execution metrics, and CLI behaviour.

Statement coverage measures executed code, not complete behavioural correctness. External API behaviour and research quality require additional validation.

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

### Day 6 — Reliability and Execution Controls

Three live experiments were conducted using Groq and Tavily.

#### Experiment 1 — Normal Execution and Rate-Limit Recovery

Research question:

> What is retrieval-augmented generation (RAG), how does it work, and what are its major limitations?

The reporter encountered an actual HTTP 429 rate-limit error. The retry mechanism classified the error, scheduled an eight-second retry delay, and successfully recovered.

#### Experiment 2 — Search Budget Exhaustion

Research question:

> Compare RAG, fine-tuning, and long-context LLMs in terms of architecture, cost, accuracy, scalability, and limitations.

The search budget was temporarily restricted to one API call.

The agent preserved collected evidence, retained unattempted tasks as pending, and generated an incomplete research report.

#### Experiment 3 — LLM Budget Exhaustion

Research question:

> What is vector search and how does it work?

The LLM budget was temporarily restricted to two calls, with the reporting LLM reserve and retries disabled.

The agent completed evidence evaluation and generated a fallback report without making an additional LLM request.

#### Observed Results

| Metric | Normal Execution | Search Exhaustion | LLM Exhaustion |
|---|---:|---:|---:|
| Execution duration | 15.61s | 7.50s | 7.67s |
| Research tasks | 3 | 5 | 4 |
| Completed tasks | 3 | 1 | 4 |
| Pending tasks | 0 | 4 | 0 |
| Evidence collected | 15 | 5 | 20 |
| Research iterations | 1 | 1 | 1 |
| Search calls | 3/15 | 1/1 | 4/15 |
| LLM calls | 4/20 | 3/20 | 2/2 |
| Estimated coverage | 90% | 60% | 90% |
| Unresolved errors | 0 | 0 | 0 |
| Report type | Structured | Structured | Fallback |
| Research status | Complete | Incomplete | Complete |
| Report saved | Yes | Yes | Yes |
| Termination reason | evidence_sufficient | search_budget_exhausted | evidence_sufficient |

All three experiments satisfied their planned execution reliability criteria.

Multiple research rounds have also been verified through mocked integration tests.

The reported coverage scores represent LLM estimates rather than independently measured research accuracy.

## Current Limitations

- Evidence coverage and credibility assessments depend on the LLM.
- Evaluator reasoning and structured missing-information fields may be inconsistent.
- Reports may not explicitly disclose every uncompleted research objective.
- Citation validation verifies source IDs rather than factual support for every claim.
- Source credibility is not independently verified.
- Evidence deduplication is URL-based rather than semantic.
- Search query deduplication uses basic text normalization.
- Context truncation may remove relevant information.
- Character-based context limits do not guarantee compliance with model token limits.
- Execution-time checks do not enforce a strict end-to-end deadline.
- Actual provider timeout enforcement requires further live validation.
- Execution recovery preserves available state snapshots rather than unfinished node operations.
- Persistent checkpointing and process-level crash recovery are not implemented.
- Execution counters may omit work performed inside an unexpectedly interrupted node.
- Structured report generation remains dependent on provider availability and token limits.
- Fallback reports may become lengthy because they preserve collected evidence.
- Live validation of multiple research iterations is pending.
- Independent research quality evaluation and benchmarking are pending.

## Development Progress

- [x] Day 1 — Project foundation
- [x] Day 2 — Configuration, models, state and research planner
- [x] Day 3 — Web search and researcher workflow
- [x] Day 4 — Evidence evaluation, critical gap identification and iterative research
- [x] Day 5 — Report generation and citation validation
- [x] Day 6 — Advanced reliability and execution controls
- [ ] Day 7 — System evaluation and benchmarking
- [ ] Day 8 — Streamlit user interface
- [ ] Day 9 — Documentation and packaging
- [ ] Day 10 — Final validation
- [ ] Day 11 — Deployment

## Current Status

Under active development.

The core agentic research workflow, structured report generation, resource management, retry mechanisms, execution recovery, and observability features have been implemented.

The automated test suite contains 467 passing tests with 98% statement coverage. Live experiments have verified normal execution, rate-limit recovery, search budget enforcement, and fallback report generation under LLM budget exhaustion.

Further development will focus on research quality, systematic evaluation, benchmarking, user experience, packaging, and deployment.