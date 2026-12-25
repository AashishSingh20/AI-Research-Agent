# Deep Research Agent

An autonomous, evidence-driven AI research agent that plans research tasks, searches the web, evaluates collected evidence, identifies information gaps, performs iterative research, and generates citation-backed research reports within configurable execution budgets.

Built using Python, LangGraph, LangChain, Groq, Tavily, and Streamlit.

![Python](https://img.shields.io/badge/Python-3.11-3776AB)
![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-6366F1)
![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B)
![Tests](https://img.shields.io/badge/Tests-844%20Passed-brightgreen)
![Coverage](https://img.shields.io/badge/Coverage-92.83%25-brightgreen)
![License](https://img.shields.io/badge/License-MIT-blue.svg)

## Live Application

[![Launch Application](https://img.shields.io/badge/Launch-Live%20Application-FF4B4B?logo=streamlit&logoColor=white)](https://aashish-ai-research-agent.streamlit.app/)

The application is publicly deployed on Streamlit Community Cloud and can be accessed without installing dependencies or configuring API credentials.

The hosted application uses shared API resources and enforces application-wide usage limits, concurrent execution protection, and a research cooldown to manage resource consumption.


## Table of Contents

- [Live Application](#live-application)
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
- [Cloud Deployment](#cloud-deployment)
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

### Deployment and Resource Protection

- Public deployment on Streamlit Community Cloud.
- Server-side API credential management through deployment secrets.
- Application-wide execution locking to prevent overlapping research runs.
- Configurable daily research execution limits.
- Configurable cooldown between research executions.
- Automatic release of execution locks after successful or failed research.
- Browser-based report persistence without server-side report file storage.
- Deployment-specific resource budgets to accommodate API provider limits.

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
│   ├── execution_guard.py
│   ├── report_storage.js
│   ├── report_storage.py
│   ├── serialization.py
│   ├── storage.js
│   ├── storage.py
│   └── usage_limiter.py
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
├── LICENSE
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
| `MAX_DAILY_RESEARCH_RUNS` | 10 |
| `RESEARCH_COOLDOWN_SECONDS` | 60 seconds |
| `LOG_LEVEL` | INFO |

The LLM temperature is configured as `0.0`.

Reporter reasoning effort is configured as `low` in the reporter implementation.

### Application-Wide Usage Controls

The Streamlit application implements additional resource protection through a shared execution lock, a daily research limit, and a cooldown between research executions.

- Only one research execution can run at a time within the application process.
- The daily execution limit is shared across user sessions and resets on the next UTC calendar day.
- The cooldown begins after an accepted research execution finishes, including failed executions.
- Rejected research requests do not consume the daily execution allowance.
- Usage controls apply to the Streamlit application and do not restrict CLI or benchmark executions.

### Cloud Deployment Configuration

The public deployment uses more conservative resource limits to accommodate the available API provider quotas.

| Environment variable | Local default | Cloud deployment |
|---|---:|---:|
| `MAX_LLM_CALLS` | 20 | 15 |
| `MAX_EVIDENCE_CONTENT_LENGTH` | 800 characters | 500 characters |
| `MAX_EVIDENCE_CONTEXT_CHARS` | 12,000 characters | 6,000 characters |
| `MAX_DAILY_RESEARCH_RUNS` | 10 | 5 |
| `RESEARCH_COOLDOWN_SECONDS` | 60 seconds | 60 seconds |

These overrides are configured through Streamlit Community Cloud secrets without modifying the application's default configuration.

Reducing the evidence context budget helps manage LLM token consumption but may reduce the amount of collected evidence available during evaluation and report generation.

All other execution settings retain their application defaults.

Application-wide usage controls are maintained in process memory. They are not persistent across application restarts and do not provide distributed rate limiting or guaranteed API quota enforcement.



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

## Cloud Deployment

Deep Research Agent is publicly deployed on Streamlit Community Cloud.

**Live application:** [Launch Deep Research Agent](https://aashish-ai-research-agent.streamlit.app/)

### Deployment Environment

| Component | Configuration |
|---|---|
| Hosting platform | Streamlit Community Cloud |
| Python version | 3.11 |
| Source repository | GitHub |
| Deployment branch | `main` |
| Application entry point | `app.py` |
| Dependency management | `uv` |
| Dependency lock file | `uv.lock` |
| Credential management | Streamlit deployment secrets |
| Report persistence | Browser-based IndexedDB |

### Deployment Architecture

```mermaid
flowchart TD
    A[User Browser] --> B[Streamlit Application]
    B --> C[Execution Guard]
    C --> D[Usage Limiter]
    D --> E[LangGraph Research Workflow]
    E --> F[Groq LLM API]
    E --> G[Tavily Search API]
    E --> H[Research Report]
    H --> B
    B --> I[Browser IndexedDB]
    B --> J[Markdown Report Download]
```

### Deployment Security and Resource Management

- API credentials are configured through deployment secrets and are not exposed through the application interface.
- Research executions are protected by a process-wide execution lock.
- The public application accepts up to five research executions per UTC calendar day within the running application process.
- A 60-second cooldown is enforced between accepted research executions.
- Per-execution search, LLM, iteration, and time budgets remain active.
- Server-side report file persistence is disabled for Streamlit research executions.
- Generated reports can be stored locally in the user's browser and downloaded as Markdown files.

### Deployment Scope

The public deployment is intended as an engineering portfolio demonstration rather than a production-scale research service.

Availability depends on hosting resources, application usage limits, and external API provider quotas. Application-wide usage controls are process-local and reset when the application restarts.

## Report Storage

Deep Research Agent supports different report persistence mechanisms depending on the execution environment.

### Backend Storage

CLI and benchmark executions save generated Markdown reports when possible in:

```text
reports/
```

Filesystem persistence is enabled by default for backend research executions.

Streamlit research executions explicitly disable filesystem persistence to prevent report accumulation on the application server.

Disabling filesystem persistence does not prevent report generation, browser storage, or report downloads.

### Browser Storage

The Streamlit application stores serialized research results using IndexedDB.

Stored results include research questions, tasks, evidence, evaluations, generated reports, execution metrics, termination reasons, and recorded errors.

Research question drafts are stored separately using localStorage.

Saved reports can be restored without repeating research or making additional external API calls.

Users can download generated research reports as Markdown files.

Browser storage is specific to the browser profile and application origin. Clearing browser site data can remove saved research history.

Deleting a browser-stored report does not delete previously downloaded copies.

### Persistence by Execution Environment

| Capability | CLI | Streamlit |
|---|---|---|
| Markdown report generation | Supported | Supported |
| Backend filesystem persistence | Enabled by default | Disabled |
| Browser IndexedDB persistence | Not applicable | Supported |
| Report export | Filesystem output | Browser download |
| Report restoration | Saved Markdown files | Serialized browser history |

Generated report files and environment secrets are excluded from Git version control.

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
uv run --locked python -m pytest --cov=research_agent --cov=frontend --cov=app --cov=main --cov-report=term-missing -q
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

Day 11 final regression results recorded on December 25, 2026:

| Metric | Observed result |
|---|---:|
| Automated tests | 844 |
| Passed | 844 |
| Failed | 0 |
| Python statement coverage | 92.83% |
| Total executable statements | 2,121 |
| Covered statements | 1,969 |
| Uncovered statements | 152 |
| Test execution duration | 28.74 seconds |

Day 11 introduced 28 additional automated tests covering deployment safeguards, application-wide usage controls, execution locking, and report persistence behavior.

The Day 11 coverage measurement includes the research backend, Python frontend modules, Streamlit application, and CLI. It excludes the benchmark runner and browser JavaScript coverage.

The Day 10 and Day 11 coverage percentages are not directly comparable because the Day 11 measurement additionally includes the CLI.

All 844 automated tests passed following public deployment, with no regressions detected by the test suite.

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

### Hosted Research Validation

The public deployment was validated on December 25, 2026, using the BM-01 research question:

> What is vector search and how does it work?

| Metric | Observed result |
|---|---:|
| Deployment platform | Streamlit Community Cloud |
| Research execution duration | 5.37 seconds |
| Research tasks completed | 4/4 |
| Evidence collected | 20 |
| Evidence included in report context | 7 |
| Evidence omitted from report context | 13 |
| Report references | 7 |
| Research iterations | 1 |
| Search calls | 4 |
| LLM calls | 3 |
| Estimated objective coverage | 100% |
| Recorded execution errors | 0 |
| Termination reason | `evidence_sufficient` |
| Research status | Complete |
| Structured report generation | Passed |
| Browser report persistence | Passed |
| Report restoration after refresh | Passed |
| Markdown report download | Passed |

Earlier hosted executions encountered API authentication failures, structured-output validation errors, and provider rate limits. Authentication issues were resolved through deployment secret corrections, and more conservative cloud-specific resource limits were subsequently configured.

The successful hosted execution demonstrated end-to-end research, evidence evaluation, structured report generation, browser persistence, and report export.

The reduced evidence context budget allowed seven of the twenty collected sources to be included in the report context. All collected evidence remained available through the application interface.

These results represent a single successful hosted execution rather than an average performance measurement or statistical reliability estimate. Estimated objective coverage does not independently establish factual accuracy or finding-level groundedness.

Hosted cooldown enforcement was manually verified. Daily-limit exhaustion and concurrent-request rejection were covered by automated tests but were not independently exercised under live multi-user conditions.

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

### Research Quality

- Research quality depends on the configured language model, search provider, and available evidence.
- Estimated coverage and model-based groundedness do not establish independent factual accuracy.
- Fallback reports may contain incomplete research results.
- All six benchmark cases were evaluated, but a uniform final-configuration rerun and independent factual verification remain outstanding.
- Four of six latest benchmark groundedness assessments were unsuccessful.
- Live report review identified occasional raw identifiers in free-text sections and weaknesses in authoritative source selection.
- Reference URLs were not independently verified.
- Evidence context limits can exclude potentially relevant sources from evaluation and report generation.
- The hosted deployment uses a reduced evidence context budget to accommodate API provider constraints.

### Execution Reliability

- External provider rate limits and service failures can affect research execution.
- Execution-time thresholds are not guaranteed hard wall-clock deadlines.
- Groq structured-output validation failures can persist despite strict schemas and bounded retries; the exact underlying cause is not established.
- Application-level resource budgets do not guarantee compliance with external provider token or request quotas.

### Deployment and Scalability

- The public application uses shared API credentials and resource quotas across user sessions.
- The hosted application accepts up to five research executions per UTC calendar day within the running application process.
- Execution locking and usage controls are process-local and reset when the application restarts.
- Distributed execution locking and persistent global rate limiting are not implemented.
- Authentication, server-enforced multi-user data isolation, and centralized report storage are not implemented.
- Application availability depends on hosting resources and external API provider availability.
- Public deployment has been validated, but production-scale reliability, load testing, and sustained multi-user operation have not been established.
- Hosted daily-limit exhaustion and concurrent-request rejection have automated test coverage but have not been independently validated under live multi-user conditions.

### Frontend and Testing

- Streamlit AppTest does not execute browser JavaScript storage components.
- Browser storage is local to the browser profile and application origin.
- Browser report history is not synchronized across devices.
- The Streamlit test timeout was increased from 3 to 15 seconds to mitigate intermittent test failures.
- A previously observed Streamlit fragment warning remains unresolved.
- Python statement coverage does not establish complete behavioral, integration, or browser JavaScript coverage.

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
| Day 11 | Public deployment, resource protection, and hosted validation | Completed with documented limitations |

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
