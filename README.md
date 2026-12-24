# Deep Research Agent

An autonomous, evidence-driven AI research agent that plans research tasks, searches the web, evaluates collected evidence, identifies information gaps, performs iterative research, and generates citation-backed research reports within configurable execution budgets.

Built using Python, LangGraph, LangChain, Groq, Tavily, and Streamlit.

![Python](https://img.shields.io/badge/Python-3.11-3776AB)
![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-6366F1)
![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B)
![Tests](https://img.shields.io/badge/Day%2010%20Tests-816%20Passed-brightgreen)
![Coverage](https://img.shields.io/badge/Day%2010%20Coverage-92.49%25-brightgreen)
![License](https://img.shields.io/badge/License-MIT-blue.svg)

## Table of Contents

- [Project Overview](#project-overview)
- [Key Features](#key-features)
- [Application Screenshots](#application-screenshots)
- [System Architecture](#system-architecture)
- [Research Quality and Reliability](#research-quality-and-reliability)
- [Technology Stack](#technology-stack)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Configuration](#configuration)
- [Running the Application](#running-the-application)
- [Report Storage](#report-storage)
- [Benchmarking](#benchmarking)
- [Testing and Validation](#testing-and-validation)
- [Current Limitations](#current-limitations)
- [Development Progress](#development-progress)
- [Technical Documentation](#technical-documentation)
- [License](#license)

## Project Overview

Traditional single-pass LLM applications can generate answers without systematically investigating missing information, assessing evidence quality, or controlling external resource consumption.

Deep Research Agent addresses these challenges through a stateful, iterative research workflow.

Given a research question, the agent:

1. Generates structured research objectives and search queries.
2. Collects evidence from external web sources.
3. Evaluates source relevance, credibility, and objective coverage.
4. Identifies missing, critical, and conflicting information.
5. Performs additional research when required.
6. Terminates according to evidence sufficiency or execution limits.
7. Generates and stores a citation-backed research report.

The project emphasizes agent orchestration, evidence grounding, bounded execution, failure recovery, observability, and reproducible evaluation.

## Key Features

### Autonomous Research

- Structured research planning with critical and non-critical objectives.
- Tavily-powered web search and evidence collection.
- Duplicate source detection.
- Iterative research driven by evidence evaluation.
- Follow-up query generation.
- Conditional workflow routing using LangGraph.

### Evidence Quality and Reporting

- Objective-based evidence coverage assessment.
- Critical information gap detection.
- Source relevance and credibility assessment.
- Conflicting information identification.
- Structured report generation using validated data models.
- Citation ID validation and consistent reference numbering.
- Finding-level groundedness assessment through the benchmark framework.
- Markdown report generation and export.

### Reliability and Resource Management

- Configurable search, LLM, iteration, and execution-time budgets.
- Request timeout configuration.
- Error classification and controlled retries, including recognized provider structured-output validation failures.
- Strict JSON schema output for evaluation, reporting, and groundedness assessment.
- Sanitized provider error diagnostics.
- Rate-limit recovery with exponential backoff and jitter.
- Evidence context optimization.
- Reserved reporting time and LLM capacity.
- Graceful execution recovery.
- Fallback report generation.
- Centralized logging and execution metrics.

### Interactive Application

- Streamlit-based research workspace.
- Predefined research examples.
- Research execution and status visualization.
- Structured report and evidence inspection.
- Execution metrics and configuration display.
- Browser-based research history.
- Research question restoration.
- Saved report switching, deletion, and Markdown download.
- Report restoration without additional research API calls.

## Application Screenshots

### Research Workspace

Submit research questions, explore example prompts, and initiate autonomous research.

![Research Workspace](docs/screenshots/research-workspace.png)

### Research Results and Execution Metrics

Inspect research completion, collected evidence, estimated coverage, resource consumption, and execution duration.

![Research Results](docs/screenshots/research-result.png)

### Persistent Report History

Access previously generated reports stored in the browser.

![Report History](docs/screenshots/report-history.png)

### Collected Evidence

Inspect the sources collected during research.

![Collected Evidence](docs/screenshots/collected-evidence.png)

### Application Settings

Inspect the configured language model, search provider, request timeouts, and execution budgets.

![Application Settings](docs/screenshots/settings.png)

The screenshots demonstrate the implemented local application. Displayed execution metrics represent individual research runs rather than guaranteed performance.

## System Architecture

### Application Architecture

```mermaid
flowchart TD
    U[User] --> UI[Streamlit Application]
    U --> CLI[Command-Line Interface]

    UI --> EX[Execution Controller]
    CLI --> EX

    EX --> LG[LangGraph Research Workflow]

    LG --> LLM[Groq LLM Integration]
    LG --> SEARCH[Tavily Search Integration]
    LG --> QUALITY[Evidence and Citation Utilities]
    LG --> BUDGET[Budget and Reliability Utilities]

    LG --> REPORT[Research Report]
    REPORT --> FILES[Markdown Report Storage]
    REPORT --> UI

    UI <--> STORAGE[Browser IndexedDB]
    UI <--> LOCAL[Browser localStorage]
```

The Streamlit application and CLI share the same research backend. A separate REST API server is not required.

### Internal Research Workflow

```mermaid
flowchart TD
    START([START]) --> P[Planner]

    P --> PD{Continue research?}
    PD -->|Yes| R[Researcher]
    PD -->|No| RP[Reporter]

    R --> E[Evaluator]
    E --> T[Termination Check]

    T -->|Continue| F[Follow-up]
    T -->|Terminate| RP

    F --> FD{Continue research?}
    FD -->|Yes| R
    FD -->|No| RP

    RP --> END([END])
```

### Node Responsibilities

| Node | Responsibility |
|---|---|
| Planner | Generates structured research objectives and search queries |
| Researcher | Executes web searches and collects evidence |
| Evaluator | Assesses objective coverage and identifies information gaps |
| Termination Check | Determines whether research should continue |
| Follow-up | Creates additional research tasks |
| Reporter | Generates structured or fallback research reports |

The workflow maintains shared research state containing tasks, evidence, evaluations, resource counters, errors, termination information, and generated reports.

Detailed architecture, state management, data models, and routing behaviour are documented in [Architecture.md](docs/Architecture.md).

## Research Quality and Reliability

### Objective-Based Evidence Evaluation

Initial research objectives are assessed using three coverage categories:

| Assessment | Coverage contribution |
|---|---:|
| Adequate | 1.0 |
| Partially adequate | 0.5 |
| Inadequate | 0.0 |

The overall coverage score is calculated from validated initial objective assessments.

Critical objectives must be adequately covered before the research can be considered sufficient.

Coverage represents estimated objective completion, not independently verified factual accuracy.

### Citation Validation and Groundedness

Research findings reference collected evidence using source identifiers.

Citation validation checks whether referenced identifiers correspond to available evidence.

The benchmark framework additionally evaluates finding-level groundedness by assessing whether cited evidence supports generated findings.

Valid citations do not necessarily establish factual correctness. Groundedness assessment is model-based and is not a substitute for independent verification.

### Bounded Execution and Failure Recovery

The agent checks available resources before continuing research or making additional requests.

When research cannot continue, the workflow attempts to preserve collected evidence and generate a report describing the available findings and limitations.

If structured report generation fails, a fallback report can be generated without an additional LLM request.

Execution recovery also preserves the latest available completed workflow state when unexpected failures occur.

Execution-time thresholds are checked at defined execution boundaries and should not be interpreted as guaranteed hard wall-clock deadlines.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.11 | Core programming language |
| uv | Dependency and environment management |
| LangChain | Language model integration |
| LangGraph | Stateful agent orchestration |
| Groq | Language model provider |
| GPT-OSS-20B | Research and report generation model |
| Tavily | Web search and evidence collection |
| Pydantic | Structured data validation |
| Pydantic Settings | Environment-based configuration |
| Streamlit | Interactive application frontend |
| Streamlit Components v2 | Python and JavaScript integration |
| JavaScript and CSS | Browser integration and application styling |
| IndexedDB | Persistent browser report storage |
| localStorage | Research question persistence |
| Python Logging | Execution observability |
| Pytest and pytest-cov | Automated testing and coverage measurement |
| Streamlit AppTest | Automated frontend testing |
| Markdown and JSON | Reports, benchmark results, and serialized data |
| Git and GitHub | Version control |

## Repository Structure

```text
AI-Research-Agent/
├── .streamlit/
│   └── config.toml
├── assets/
│   └── styles.css
├── benchmarks/
│   ├── dataset.json
│   └── runner.py
├── docs/
│   ├── screenshots/
│   ├── Architecture.md
│   ├── Project_Design.md
│   └── Validation.md
├── frontend/
│   ├── report_storage.js
│   ├── report_storage.py
│   ├── serialization.py
│   ├── storage.js
│   └── storage.py
├── research_agent/
│   ├── nodes/
│   │   ├── planner.py
│   │   ├── researcher.py
│   │   ├── evaluator.py
│   │   ├── follow_up.py
│   │   └── reporter.py
│   ├── tools/
│   │   ├── llm.py
│   │   └── search.py
│   ├── utils/
│   ├── config.py
│   ├── execution.py
│   ├── graph.py
│   ├── models.py
│   ├── routing.py
│   └── state.py
├── tests/
├── .env.example
├── .gitignore
├── .python-version
├── app.py
├── main.py
├── pyproject.toml
├── uv.lock
└── README.md
```

The repository structure above highlights the primary application components. Package initialization files and historical architecture images are omitted for readability.

## Installation

### Prerequisites

- Python 3.11
- Git
- uv package manager
- Groq API key
- Tavily API key
- Internet access for live research

Install uv by following the [official installation documentation](https://docs.astral.sh/uv/getting-started/installation/).

The following setup commands use Windows PowerShell.

### 1. Clone the Repository

```powershell
git clone https://github.com/AashishSingh20/AI-Research-Agent.git
cd AI-Research-Agent
```

### 2. Install Dependencies

```powershell
uv sync --locked
```

The committed `uv.lock` file provides locked dependency versions.

### 3. Configure Environment Variables

```powershell
Copy-Item .env.example .env
```

Open `.env` and configure the API credentials:

```env
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
```

API credentials can be obtained from:

- [Groq Console](https://console.groq.com/)
- [Tavily](https://www.tavily.com/)

Never commit actual API credentials to version control.

### 4. Verify the Installation

```powershell
uv run python -m pytest -q
```

## Configuration

Application settings are configured through environment variables.

See [.env.example](.env.example) for the complete configuration template.

### Default Execution Limits

| Environment variable | Default |
|---|---:|
| `GROQ_MODEL` | `openai/gpt-oss-20b` |
| `MAX_ITERATIONS` | 3 |
| `MAX_SEARCH_CALLS` | 15 |
| `MAX_LLM_CALLS` | 20 |
| `MAX_RESULTS_PER_SEARCH` | 5 |
| `MAX_EXECUTION_TIME` | 300 seconds |
| `SEARCH_TIMEOUT` | 30 seconds |
| `LLM_TIMEOUT` | 30 seconds |
| `MAX_EVIDENCE_CONTENT_LENGTH` | 800 characters |
| `MAX_EVIDENCE_CONTEXT_CHARS` | 12,000 characters |
| `MAX_RETRIES` | 2 |
| `RETRY_BASE_DELAY` | 1 second |
| `RETRY_MAX_DELAY` | 60 seconds |
| `RETRY_JITTER` | 1 second |
| `REPORT_TIME_RESERVE` | 30 seconds |
| `REPORT_LLM_RESERVE` | 1 call |
| `LOG_LEVEL` | INFO |

The LLM temperature is configured as `0.0`.

Reporter reasoning effort is configured as `low` in the reporter implementation.

## Running the Application

### Option 1 — Streamlit Web Application

```powershell
uv run streamlit run app.py
```

Open the local application in your browser:

```text
http://localhost:8501
```

The actual port may differ if the default port is occupied.

| Page | Purpose |
|---|---|
| Research | Submit research questions and inspect results |
| Reports | Restore, download, and delete saved reports |
| Examples | Explore predefined research questions |
| Settings | Inspect configuration and execution limits |
| About | View project capabilities and architecture |

Enter a research question or select an example, click **Start Research**, and inspect the generated report after execution.

### Option 2 — Command-Line Interface

```powershell
uv run python main.py
```

Enter a research question when prompted.

The CLI executes the research workflow and displays the generated report and execution summary.

### Example Research Questions

- What is vector search and how does it work?
- What is Edge AI and what are its main advantages over cloud AI?
- Compare RAG, fine-tuning, and long-context LLMs.
- What are the benefits, security risks, and limitations of Agentic AI?

Live research consumes external API resources.

## Report Storage

### Backend Storage

Generated Markdown reports are saved when possible in:

```text
reports/
```

### Browser Storage

The Streamlit application additionally stores serialized research results using IndexedDB.

Stored results include research questions, tasks, evidence, evaluations, generated reports, execution metrics, termination reasons, and recorded errors.

Research question drafts are stored separately using localStorage.

Saved reports can be restored without repeating research or making additional external API calls.

Browser storage is specific to the browser profile and application origin. Clearing browser site data can remove saved research history.

Deleting a browser-stored report does not delete its backend Markdown file or previously downloaded copies.

Generated reports and environment secrets are excluded from Git version control.

## Benchmarking

The benchmark framework evaluates research execution, resource consumption, research completeness, and finding-level groundedness.

The benchmark dataset is located at:

[benchmarks/dataset.json](benchmarks/dataset.json)

| Benchmark | Category | Research objective |
|---|---|---|
| BM-01 | Simple factual | Vector search explanation |
| BM-02 | Multi-part | RAG architecture and limitations |
| BM-03 | Comparative | RAG, fine-tuning, and long-context LLMs |
| BM-04 | Source-sensitive | Original Transformer architecture |
| BM-05 | Incomplete research | Restricted search budget |
| BM-06 | Conflicting evidence | Controlled contradictory evidence |

BM-06 uses synthetic conflicting evidence rather than live web search.

### Run All Benchmarks

```powershell
uv run python -m benchmarks.runner
```

### Run an Individual Benchmark

```powershell
uv run python -m benchmarks.runner --case BM-01
```

Benchmark results are stored in:

```text
benchmarks/results/
```

Live benchmarks require external API access and may consume provider quotas.

The runner automates research completeness and expected termination checks where applicable. Other quality requirements may require manual inspection.

## Testing and Validation

### Run All Tests

```powershell
uv run python -m pytest -q
```

### Run Frontend Tests

```powershell
uv run python -m pytest tests/test_app.py -q
```

### Measure Backend and Frontend Coverage

```powershell
uv run --locked python -m pytest --cov=research_agent --cov=frontend --cov=app --cov-report=term-missing -q
```

### Recorded Automated Testing Results

Day 10 validation results recorded on December 24, 2026:

| Metric | Observed result |
|---|---:|
| Automated tests | 816 |
| Passed | 816 |
| Failed | 0 |
| Python statement coverage | 92.49% |
| Total executable statements | 1,997 |
| Covered statements | 1,847 |
| Uncovered statements | 150 |
| Test execution duration | 26.27 seconds |

The coverage measurement includes the research backend, Python frontend modules, and Streamlit application. It excludes the CLI, benchmark runner, and browser JavaScript coverage.

### Recorded Benchmark Results

Day 10 evaluated all six benchmark cases: five live web research cases and one controlled synthetic evidence case.

| Case | Duration (s) | Evidence | Estimated coverage | Research status | Groundedness |
|---|---:|---:|---:|---|---:|
| BM-01 | 40.016 | 20 | 100% | Complete | Unavailable |
| BM-02 | 19.797 | 15 | 100% | Complete | Unavailable |
| BM-03 | 44.891 | 21 | 100% | Complete | Unavailable |
| BM-04 | 53.594 | 20 | 100% | Complete | 1.00 |
| BM-05 | 29.250 | 5 | 20% | Incomplete (expected) | Unavailable |
| BM-06 | 4.672 | 2 | 0% | Incomplete (expected) | 0.8333 |

All six latest executions matched their expected research completion status, generated structured reports, saved reports, and recorded zero agent errors. BM-05 terminated at the restricted search budget; BM-06 disclosed conflicting synthetic evidence and uncertainty.

These are the latest individual results, including selective reruns under different structured-output configurations. They are not a uniform final-configuration benchmark or a statistical reliability estimate. Earlier runs encountered evaluator and reporter failures. Groundedness succeeded in only two of the six latest runs; its separate API calls and duration are excluded from agent metrics. Estimated coverage measures planner-generated objectives, not independent benchmark objective coverage. Manual review identified source-quality and citation-formatting limitations.

### Reliability and Browser Validation

Recorded experiments and manual testing include:

- HTTP 429 rate-limit recovery.
- Bounded retries for recognized Groq HTTP 400 `json_validate_failed` errors.
- Manual Day 10 browser validation, including fallback report preservation after reporter failure.
- Search and LLM budget exhaustion.
- Structured and fallback report generation.
- Research question and report restoration.
- Multiple-report browser history.
- Report switching, deletion, and download.
- Restoration without additional research API calls.

Detailed experimental results, comparative observations, testing limitations, and outstanding validation requirements are available in [Validation.md](docs/Validation.md).

## Current Limitations

- Research quality depends on the configured language model, search provider, and available evidence.
- Estimated coverage and model-based groundedness do not establish independent factual accuracy.
- External provider rate limits and service failures can affect research execution.
- Execution-time thresholds are not guaranteed hard wall-clock deadlines.
- Fallback reports may contain incomplete research results.
- All six benchmark cases were evaluated, but a uniform final-configuration rerun and independent factual verification remain outstanding.
- Groq structured-output validation failures can persist despite strict schemas and bounded retries; the exact underlying cause is not established.
- Four of six latest groundedness assessments were unsuccessful.
- Live report review found occasional raw identifiers in free-text sections and weaknesses in authoritative source selection.
- Reference URLs were not independently verified.
- An intermittent Streamlit test timeout and a fragment warning remain unresolved.
- Streamlit AppTest does not execute browser JavaScript storage components.
- Browser storage is local to the browser profile and application origin.
- Browser report history is not synchronized across devices.
- Authentication, multi-user isolation, and centralized report storage are not implemented.
- Production deployment and production-level reliability have not yet been validated.

## Development Progress

| Phase | Focus | Status |
|---|---|---|
| Day 1 | Project design and environment setup | Completed |
| Day 2 | Research planning and state management | Completed |
| Day 3 | Web search and evidence collection | Completed |
| Day 4 | Evidence evaluation and iterative research | Completed |
| Day 5 | Report generation and citation management | Completed |
| Day 6 | Reliability and execution controls | Completed |
| Day 7 | Research quality and benchmarking | Completed |
| Day 8 | Streamlit frontend and browser persistence | Completed |
| Day 9 | Documentation and dependency packaging | Completed |
| Day 10 | Final system validation | Completed with documented limitations |
| Day 11 | Deployment | Planned |

## Technical Documentation

| Document | Description |
|---|---|
| [Architecture](docs/Architecture.md) | Current system architecture, workflow, state, models, and reliability mechanisms |
| [Validation](docs/Validation.md) | Testing strategy, benchmarks, historical experiments, and validation limitations |
| [Original Project Design](docs/Project_Design.md) | Historical design specification and early architectural decisions |

The original project design is retained for historical reference. The current architecture document describes the implemented system.

## License

This project is licensed under the MIT License.

See the [LICENSE](LICENSE) file for details.

Copyright (c) 2026 Aashish Singh.

---

Developed as an engineering portfolio project focused on autonomous research, agentic AI workflows, evidence-grounded reporting, and reliable AI application development.
