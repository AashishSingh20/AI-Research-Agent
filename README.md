# Deep Research Agent

An agentic AI research system with an interactive Streamlit interface that autonomously plans research tasks, searches the web, collects evidence, evaluates research completeness, performs iterative research, and generates structured reports with validated source references using LangGraph.

## Project Objective

Build a reliable AI research agent capable of conducting multi-step research and generating evidence-grounded reports with traceable citations, controlled resource consumption, systematic quality evaluation, graceful failure recovery, and an interactive user interface for research execution, evidence inspection, report management, and resource monitoring.

## Current Project Status

| Metric | Result |
|---|---:|
| Automated tests | 789 passing |
| Statement coverage (backend and frontend) | 92.39% |
| Streamlit application coverage | 80% |
| Benchmark dataset | 6 cases |
| Latest BM-01 estimated objective coverage | 100% |
| Latest BM-01 groundedness score | 100% |
| Latest BM-01 execution duration | 18.91 seconds |
| Latest BM-01 unresolved agent errors | 0 |
| Interactive Streamlit frontend | Implemented |
| Persistent browser report history | Implemented |
| Markdown report download | Implemented |

Benchmark results represent individual experimental runs. Estimated research coverage and LLM-based groundedness scores are not guarantees of factual accuracy.

Statement coverage measures Python code execution during automated testing and does not include JavaScript coverage or guarantee complete behavioural correctness.

Browser persistence has been manually validated for report saving, restoration, switching, and deletion.


## Implemented Features


### Interactive Streamlit Interface

- Interactive research question submission.
- Functional sidebar navigation with Research, Reports, Examples, Settings, and About pages.
- Predefined research examples for quick experimentation.
- Research execution status and duplicate submission prevention.
- Separate research completeness and report generation indicators.
- Structured and fallback report visualization.
- Expandable collected evidence with original source links.
- Evidence relevance, credibility, domain, and source type display.
- Evidence classification based on report context inclusion and finding citations.
- Dynamic execution metrics and resource budget visualization.
- API configuration status without exposing secret credentials.
- Read-only application configuration display.
- Markdown report download.

### Browser Persistence and Report Management

- Research question persistence using browser localStorage.
- Page navigation persistence using URL query parameters.
- Browser-based report storage using IndexedDB.
- Versioned research result serialization with Pydantic validation.
- Restoration of saved reports, collected evidence, and execution metrics.
- Multiple-report history with creation timestamps.
- Switching between previously generated reports without additional API calls.
- Report deletion with explicit user confirmation.
- Persistent deletion across browser refreshes.
- Browser storage error handling and request timeout monitoring.
- Preservation of original execution metrics across application reruns.


### Research Planning and Execution

- Automated research planning using an LLM.
- Structured research task generation.
- Critical and optional research task classification.
- Web search integration using Tavily.
- Evidence collection and validation using Pydantic.
- URL-based evidence deduplication.
- Research task status tracking.

### Evidence Evaluation and Iterative Research

- Evidence relevance and source credibility metadata.
- Heuristic source credibility assessment.
- Source domain and source type identification.
- Objective-level evidence assessment.
- Deterministic coverage score calculation from validated objective assessments.
- Missing and conflicting information identification.
- Critical information gating.
- Preservation of unresolved critical information.
- Evidence-backed critical gap resolution.
- Automatic follow-up research task generation.
- Duplicate search query prevention.
- Iterative research using conditional LangGraph routing.

### Report Generation

- Structured report generation using Pydantic schemas.
- Executive summary, research findings, limitations, and conclusion.
- Source ID validation and automatic citation numbering.
- Reference generation from collected evidence.
- Citation validation against evidence actually supplied to the reporter.
- Explicit disclosure of incomplete research.
- Disclosure of unavailable evidence evaluation.
- Preservation of previously identified critical gaps.
- Evidence context limitation disclosure.
- Separate research completion and report generation statuses.
- Fallback report generation without additional LLM calls.
- Automatic Markdown report storage with unique filenames.

### Research Quality Evaluation

- Objective-based research coverage measurement.
- Source credibility and diversity assessment utilities.
- Citation correctness validation.
- Finding-level evidence groundedness assessment.
- Detection of supported, partially supported, unsupported, and contradicted findings.
- Structured groundedness score calculation.
- Preservation of structured reports and their exact evidence context for evaluation.
- Benchmark dataset covering six research scenarios.
- Live and controlled benchmark execution.
- Expected versus actual research behaviour comparison.
- JSON benchmark result storage.

### Reliability and Resource Management

- Centralized application configuration and validation.
- Configurable application logging.
- External API error classification.
- Budget-aware retries for LLM and search requests.
- Structured output parsing error recovery.
- Exponential backoff with configurable jitter.
- Provider-specified retry delay handling.
- Retry delay parsing for seconds and milliseconds.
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


### Application Architecture

The application separates the Streamlit presentation layer, the agentic research backend, external API integrations, and browser-based persistence.

```mermaid
flowchart TD
    U[User] --> UI[Streamlit Interface]

    UI --> NAV[Navigation and Research Input]
    UI --> EXEC[Research Execution Wrapper]

    EXEC --> AGENT[LangGraph Research Workflow]

    AGENT --> LLM[Groq LLM API]
    AGENT --> SEARCH[Tavily Search API]

    AGENT --> RESULT[Research Result]
    RESULT --> METRICS[Execution Metrics]
    RESULT --> FILE[Markdown Report Storage]

    RESULT --> UI
    METRICS --> UI

    UI --> SERIAL[Versioned Result Serialization]
    SERIAL --> COMPONENT[Streamlit JavaScript Components]

    COMPONENT <-->|Research Question| LOCAL[Browser localStorage]
    COMPONENT <-->|Research Reports| DB[Browser IndexedDB]

    DB --> RESTORE[Validated Result Restoration]
    RESTORE --> UI

    UI --> DOWNLOAD[Markdown Report Download]
```

### Architectural Responsibilities

| Layer | Responsibility |
|---|---|
| Streamlit frontend | User interaction, navigation, report visualization, and execution monitoring |
| Execution wrapper | Research execution and graceful failure recovery |
| LangGraph workflow | Research planning, evidence collection, evaluation, iteration, and reporting |
| External integrations | LLM inference and web search |
| Serialization layer | Versioned research result conversion and validation |
| Browser persistence | Research question and report history storage |
| File storage | Local Markdown report storage |

The Streamlit interface invokes the existing Python research backend directly without introducing a separate REST API server.

Browser storage preserves completed research results rather than providing resumable graph execution checkpoints.

### Internal Research Workflow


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

Groundedness assessment is performed separately during benchmark evaluation rather than as a mandatory node in the normal research workflow.

## Research Workflow

1. Validate application configuration and initialize the research state.
2. Generate structured research tasks using the planner.
3. Search the web and collect validated evidence.
4. Prepare an optimized evidence context for evaluation.
5. Evaluate evidence against individual research objectives.
6. Calculate estimated objective coverage and identify unresolved information.
7. Check termination conditions and available execution budgets.
8. Generate follow-up research tasks when necessary.
9. Repeat research while sufficient resources remain.
10. Generate a structured report or a fallback report.
11. Validate citation IDs and format the structured report.
12. Save the report as a Markdown file.
13. Display execution metrics and resource utilization.

## Evidence Evaluation

### Objective-Based Coverage

The evaluator assesses each initial research objective using the supplied evidence.

| Assessment | Score |
|---|---:|
| Adequate | 1.0 |
| Partially adequate | 0.5 |
| Inadequate | 0.0 |

The application calculates the coverage score as the mean of validated initial objective assessment scores.

Missing, invalid, or unsupported positive objective assessments are treated conservatively.

This approach reduces reliance on an arbitrary overall coverage score generated directly by the LLM.

However, the underlying objective assessments remain LLM-dependent.

### Critical Information Gating

A high coverage score alone does not guarantee sufficient research.

If critical research objectives remain unresolved, the agent continues researching whenever execution budgets allow.

Previously identified additional critical gaps are preserved unless an explicit resolution with valid supporting source IDs is supplied.

Valid supporting source IDs establish traceability, not independent semantic verification of gap resolution.

### Source Quality

Collected evidence can contain:

- Source domain.
- Source type.
- Relevance score.
- Credibility score.

Source credibility is estimated using heuristic signals.

These signals assist evidence evaluation but do not independently establish source accuracy or trustworthiness.

Source quality utilities also support source diversity assessment.


## Citation Management

The LLM generates research findings using source IDs from the evidence supplied during report generation.

The citation management system:

- Validates source IDs cited by structured research findings.
- Rejects unknown source IDs in structured findings.
- Restricts finding citations to evidence supplied to the reporter.
- Assigns citation numbers in order of first appearance.
- Reuses citation numbers for repeated sources.
- Extends the citation map to include validated evaluator supporting sources.
- Maintains consistent citation numbering across research findings and evaluation sections.
- Converts recognized source IDs in evaluation text into numbered citations.
- Displays supporting citations for individual research objectives.
- Includes evaluator-only supporting sources in the reference list.
- Maintains numbered source references in fallback reports.
- Generates references using original source titles and URLs.

Citation validation ensures source traceability but does not independently verify factual support for every claim.

Evaluator supporting sources may include collected evidence that was not supplied to the reporter. Such sources are permitted in evaluation sections but cannot be cited by structured research findings unless they were included in the reporter's evidence context.

Unknown source IDs appearing in free-text evaluation reasoning are preserved rather than assigned fabricated references.

Previously generated reports are not automatically reformatted when citation formatting logic changes.


## Groundedness Assessment

Groundedness assessment evaluates whether research findings are supported by their cited evidence.

Each finding is assessed independently.

| Classification | Score |
|---|---:|
| Supported | 1.0 |
| Partially supported | 0.5 |
| Unsupported | 0.0 |
| Contradicted | 0.0 |

The overall groundedness score is calculated as the mean of individual finding scores.

The groundedness evaluator receives the structured findings and their cited evidence rather than the entire collected evidence pool.

Groundedness assessment is currently performed during benchmarking.

It uses a separate LLM request with bounded retry handling and is not included in normal research execution metrics.

The scoring scheme is heuristic and has not been independently calibrated against human annotations.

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

Structured output parsing failures are also recognized as retryable errors.

Ordinary validation errors are not automatically treated as retryable.

This prevents unnecessary retries and enables more predictable failure handling.

### Controlled Retries

LLM and search requests use budget-aware retry mechanisms.

The retry system:

- Supports configurable exponential backoff and jitter.
- Uses provider-specified retry delays when available.
- Supports retry delay messages expressed in seconds or milliseconds.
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
- Prioritizes follow-up evidence to improve representation of newly researched information.
- Attempts to represent remaining research queries.
- Uses available relevance scores to prioritize additional evidence.
- Shortens individual evidence content when necessary.
- Restricts the total serialized evidence context.
- Tracks included, omitted, and shortened evidence.

Original collected evidence remains unchanged in the research state.

Character-based limits are not equivalent to exact model token limits.

### Output Optimization

The reporter uses concise output instructions, explicit mandatory output fields, and low reasoning effort to reduce unnecessary token consumption and structured output ambiguity.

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

Research completion and report synthesis are treated separately.

Sufficient evidence may be available even when a complete synthesized report cannot be generated.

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
| Aggregate serialized evidence context | 12,000 characters |
| Maximum retries per request | 2 |
| Retry base delay | 1 second |
| Maximum exponential backoff delay | 60 seconds |
| Maximum retry jitter | 1 second |
| Report time reserve | 30 seconds |
| Report LLM call reserve | 1 |
| LLM temperature | 0.0 |
| Reporter reasoning effort | Low |
| Logging level | INFO |

Application configuration settings are configurable through environment variables. Reporter reasoning effort is configured in the reporter implementation.


| Technology | Purpose |
|---|---|
| Python 3.11 | Core programming language |
| uv | Package and environment management |
| LangChain | LLM integration |
| LangGraph | Stateful agent workflow orchestration |
| Groq | LLM provider |
| GPT-OSS-20B | Language model |
| Tavily | Web search and evidence collection |
| Streamlit | Interactive web application frontend |
| Streamlit Components v2 | Python and JavaScript communication |
| JavaScript | Browser storage integration |
| CSS | Application styling and layout customization |
| IndexedDB | Persistent browser research report storage |
| localStorage | Research question persistence |
| Pydantic | Data validation and result serialization |
| Pydantic Settings | Application configuration |
| Python Logging | Application observability |
| Pytest | Automated unit and integration testing |
| Streamlit AppTest | Automated frontend testing |
| pytest-cov | Python test coverage measurement |
| Markdown | Research report generation and export |
| JSON | Benchmark datasets, results, and serialized research records |
| Git and GitHub | Version control and repository management |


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

```env
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
```

The current research workflow uses Groq and Tavily.

Never commit actual API keys to version control.


## Running the Research Agent

The application supports two execution interfaces: an interactive Streamlit web application and a command-line interface.

### Option 1 — Streamlit Web Application

Launch the application from the project root:

```powershell
uv run streamlit run app.py
```

Open the local application in your browser:

```text
http://localhost:8501
```

The actual port may differ if the default port is already occupied.

The application provides five navigation pages:

| Page | Purpose |
|---|---|
| Research | Submit research questions and inspect generated results |
| Reports | View, restore, download, and delete saved research reports |
| Examples | Explore predefined research questions |
| Settings | Inspect application configuration and execution limits |
| About | View project architecture, capabilities, and technology stack |

To conduct research:

1. Navigate to the Research page.
2. Enter a research question or select a predefined example.
3. Click Start Research.
4. Wait for the research workflow to finish.
5. Inspect the report, collected evidence, and execution metrics.
6. Download the Markdown report if required.

Completed research results containing generated reports are automatically submitted for browser storage.

### Option 2 — Command-Line Interface

```powershell
uv run python main.py
```

Enter a research question when prompted.

The agent autonomously conducts research and displays the generated report along with an execution summary.

### Report Storage

The backend attempts to save generated Markdown reports in:

```text
reports/
```

Example filename:

```text
research_20261221_005909_eec8bcaa.md
```

The Streamlit frontend additionally stores serialized research results in browser IndexedDB.

Browser-stored results include:

- Research question.
- Research tasks.
- Collected evidence.
- Evaluation results.
- Generated report.
- Structured report data, when available.
- Execution metrics.
- Termination reason and recorded errors.

Saved browser reports can be restored without repeating research or making additional external API calls.

Research question drafts are stored separately using localStorage.

Browser storage is specific to the browser profile and application origin. Clearing browser site data can remove saved research history.

Deleting a report from browser history does not delete its backend Markdown file or previously downloaded copies.

Generated reports, environment secrets, and test coverage artifacts are excluded from Git version control.

## Benchmarking

The benchmark framework evaluates research execution, resource consumption, research completeness, and finding-level groundedness.

### Benchmark Dataset

The dataset is stored in:

```text
benchmarks/dataset.json
```

| Benchmark | Category | Purpose |
|---|---|---|
| BM-01 | Simple factual | Vector search explanation |
| BM-02 | Multi-part research | RAG architecture and limitations |
| BM-03 | Comparative research | RAG, fine-tuning, and long-context LLM comparison |
| BM-04 | Source-sensitive research | Original Transformer architecture |
| BM-05 | Incomplete research | Behaviour under a restricted search budget |
| BM-06 | Conflicting evidence | Handling contradictory controlled evidence |

The dataset includes expected research objectives, reference facts, expected behaviour, and reference URLs where applicable.

BM-06 uses synthetic conflicting evidence rather than live web search.

### Run All Benchmarks

```powershell
uv run python -m benchmarks.runner
```

### Run an Individual Benchmark

```powershell
uv run python -m benchmarks.runner --case BM-01
```

Live benchmarks require external API access and may consume provider quotas.

### Benchmark Results

Results are stored in:

```text
benchmarks/results/
```

Each result records:

- Benchmark identifier and category.
- Research question.
- Execution mode.
- Execution metrics.
- Groundedness assessment status and score.
- Expected research behaviour.
- Actual research behaviour.
- Implemented behaviour checks.
- Generated report path.

The benchmark runner currently automates research completeness checks and expected termination reason checks where applicable.

Other expected research quality requirements require additional inspection.

The controlled benchmark mode simulates evidence collection and does not exercise the complete live search workflow.


## Testing

The project uses Pytest for automated testing, pytest-cov for Python statement coverage measurement, and Streamlit AppTest for frontend testing.

### Run All Tests

```powershell
uv run python -m pytest -q
```

### Run Frontend Tests

```powershell
uv run python -m pytest tests/test_app.py -q
```

### Run Tests with Backend and Frontend Coverage

```powershell
uv run python -m pytest --cov=research_agent --cov=frontend --cov=app --cov-report=term-missing -q
```

### Test Coverage

Observed results on December 21, 2026:

| Metric | Result |
|---|---:|
| Automated test cases | 789 |
| Passed | 789 |
| Failed | 0 |
| Statement coverage | 92.39% |
| Total executable statements | 1,971 |
| Covered statements | 1,821 |
| Uncovered statements | 150 |

The coverage measurement includes the research backend, Python frontend modules, and Streamlit application. The CLI and benchmark runner are not included in this particular coverage measurement.

### Component Coverage

| Component | Statement Coverage |
|---|---:|
| Configuration | 100% |
| Execution recovery | 100% |
| Graph orchestration | 100% |
| Data models | 100% |
| State management | 100% |
| Follow-up research | 100% |
| Conditional routing | 100% |
| Budget management | 100% |
| Error classification | 100% |
| Evaluation utilities | 100% |
| Groundedness utilities | 100% |
| Source quality utilities | 100% |
| Logging utilities | 100% |
| Execution metrics | 100% |
| Research result serialization | 100% |
| Citation management | 98% |
| Context optimization | 98% |
| Reporter | 97% |
| Evaluator | 97% |
| Retry mechanism | 97% |
| Search integration | 96% |
| Planner | 95% |
| Researcher | 94% |
| Research question storage component | 85% |
| Streamlit application | 80% |
| LLM client | 71% |
| Browser report storage component | 50% |

### Automated Testing Scope

The automated test suite covers:

- Application configuration and data validation.
- Research state management and graph orchestration.
- Research planning, evidence collection, and evaluation.
- Iterative research and termination conditions.
- Citation validation and consistent citation numbering.
- Structured and fallback report generation.
- Context optimization and source quality assessment.
- Retry handling, resource budgets, and execution recovery.
- Execution metrics and groundedness assessment.
- Benchmark execution and CLI behaviour.
- Streamlit application initialization.
- Research question validation and example selection.
- Backend execution integration.
- Research and report status visualization.
- Evidence and execution metrics display.
- Sidebar navigation and configuration display.
- API credential protection.
- Research result serialization and restoration.
- Preservation of execution metrics across application reruns.
- Simulated browser report storage operations.

Frontend tests use simulated API configuration and browser report storage to reduce dependence on external services and browser execution.

### Manual Browser Testing

The following behaviours have been manually verified:

- Navigation persistence after browser refresh.
- Research question persistence.
- Research report and evidence restoration.
- Execution metrics restoration.
- Multiple-report history.
- Switching between saved reports.
- Report deletion cancellation.
- Confirmed report deletion.
- Persistent deletion after browser refresh.
- Markdown report download.

### Testing Limitations

Statement coverage measures executed Python code rather than complete behavioural correctness.

Streamlit AppTest does not execute the browser JavaScript storage components. Browser persistence therefore requires separate browser-level validation.

The current coverage measurement does not include JavaScript statement coverage.

The automated test suite does not establish factual accuracy, provider availability, or production reliability.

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

### Day 7 — Research Quality and Benchmark Evaluation

Benchmark: BM-01

Research question:

> What is vector search and how does it work?

#### Observed Problems

Initial benchmark experiments identified:

- Provider token-per-minute limits.
- HTTP 429 rate-limit errors.
- Oversized LLM requests.
- Structured output responses missing required fields.
- Insufficient representation of follow-up evidence.
- Groundedness assessment failures caused by rate limits.

#### Implemented Improvements

- Reduced the default serialized evidence context limit from 24,000 to 12,000 characters.
- Added retry handling for structured output parsing errors.
- Improved provider retry delay parsing.
- Prioritized evidence from critical, follow-up, and remaining research queries.
- Added bounded retries to groundedness assessment.
- Simplified the reporter prompt and explicitly listed required output fields.

#### Comparative Experimental Results

| Metric | Earlier Run | Intermediate Run | Final Run |
|---|---:|---:|---:|
| Agent execution duration | Approx. 117s | 32.27s | 18.91s |
| Estimated coverage | 62.5% | 100% | 100% |
| Research iterations | 3 | 1 | 1 |
| Search calls | 8 | 4 | 4 |
| Agent LLM calls | 10 | 5 | 4 |
| Evidence collected | 40 | 20 | 20 |
| Research complete | No | Yes | Yes |
| Structured report | Yes | No | Yes |
| Fallback report | No | Yes | No |
| Unresolved agent errors | 0 | 1 | 0 |
| Groundedness assessment | Failed | Skipped | Successful |
| Groundedness score | N/A | N/A | 1.0 |

#### Final Benchmark Results

| Metric | Observed Result |
|---|---:|
| Completed research tasks | 4/4 |
| Evidence collected | 20 |
| Estimated objective coverage | 100% |
| Research findings | 5 |
| Supported findings | 5 |
| Groundedness score | 1.0 |
| Agent execution duration | 18.906 seconds |
| Research iterations | 1/3 |
| Search calls | 4/15 |
| Agent LLM calls | 4/20 |
| Execution-time budget utilization | 6.30% |
| Search budget utilization | 26.67% |
| LLM budget utilization | 20% |
| Unresolved agent errors | 0 |
| Termination reason | evidence_sufficient |
| Structured report generation | Successful |
| Citation ID validation | Successful |
| Report storage | Successful |
| Research completeness check | Passed |

The final run successfully recovered from an HTTP 429 error during report generation and another HTTP 429 error during groundedness assessment.

All five findings were classified as supported by the groundedness evaluator.

Groundedness assessment was executed separately and took approximately 24 additional seconds. Its API calls and duration are excluded from the main agent execution metrics.

#### Experimental Interpretation

Compared with the earlier observed run, the final run used fewer research iterations, fewer search calls, fewer agent LLM calls, and less agent execution time.

These are descriptive comparisons between individual runs rather than controlled statistical measurements.

The results do not establish that the implemented changes alone caused the observed differences.

The full six-case benchmark dataset has not yet been successfully validated through complete experiments.

Independent factual verification and human-calibrated groundedness evaluation remain future work.


### Day 8 — Streamlit Frontend and Browser Persistence

The existing research backend was integrated into an interactive Streamlit application without introducing a separate REST API server.

#### Live Research Experiments

Live experiments were conducted through the Streamlit interface using Groq and Tavily.

| Metric | Edge AI Research | RAG Comparison Research |
|---|---:|---:|
| Research tasks | 4 | 5 |
| Completed tasks | 4 | 5 |
| Evidence collected | 20 | 25 |
| Research iterations | 1 | 1 |
| Search calls | 4 | 5 |
| LLM calls | 5 | 5 |
| Estimated objective coverage | 100% | N/A |
| Unresolved errors | 0 | 2 |
| Research status | Complete | Incomplete |
| Report type | Structured | Fallback |
| Report storage | Successful | Successful |

The Edge AI experiment successfully recovered from HTTP 429 rate-limit errors during report generation and produced a structured research report.

The RAG comparison experiment encountered an HTTP 400 error during evidence evaluation, followed by rate-limit and structured output parsing failures during report generation.

The application preserved the collected evidence and generated a fallback report rather than losing the available research results.

The exact cause of the HTTP 400 response requires further provider error diagnostics.

#### Browser Persistence Validation

The following behaviours were successfully verified through manual browser testing:

- Research question restoration after browser refresh.
- Research report, evidence, and execution metrics restoration.
- Multiple research reports stored in browser IndexedDB.
- Switching between previously generated reports.
- Preservation of existing reports when new research is performed.
- Report deletion cancellation.
- Confirmed deletion and persistence after browser refresh.
- Markdown report download.
- Restoration and management of saved reports without additional research API calls.

#### Citation Formatting Improvements

Automated tests verified consistent citation numbering across structured findings, evaluation reasoning, objective assessments, and fallback reports.

The updated implementation preserves strict finding citation validation while allowing validated evaluator supporting sources to appear in the reference list.

Successful live verification of the updated structured-report citation formatting remains pending.

#### Experimental Interpretation

The experiments demonstrate frontend integration, successful research execution, fallback reporting, and browser-based research history management.

They do not establish general research accuracy, consistent provider availability, or production-level reliability.

## Current Limitations

- Research objective assessments remain dependent on LLM judgement.
- Estimated objective coverage does not measure independently verified factual accuracy.
- Source credibility scores are heuristic and are not independently verified.
- Citation ID validation establishes traceability rather than semantic factual support.
- Groundedness assessment is LLM-based and may misclassify findings.
- Groundedness scoring has not been calibrated against human annotations.
- Groundedness assessment is currently limited to benchmark execution.
- Benchmark behaviour checks do not automatically validate every expected quality requirement.
- Controlled evidence benchmarks simulate parts of the research workflow.
- The full benchmark dataset requires further live and controlled validation.
- Evidence deduplication is URL-based rather than semantic.
- Search query deduplication uses basic text normalization.
- Critical gap resolution relies partly on LLM judgement and text matching.
- Context truncation and omission may remove relevant information.
- Character-based context limits do not guarantee compliance with model token limits.
- Execution-time checks do not enforce a strict end-to-end deadline.
- Actual provider timeout enforcement requires further live validation.
- Execution recovery preserves available state snapshots rather than unfinished node operations.
- Persistent checkpointing and process-level crash recovery are not implemented.
- Execution counters may omit work performed inside an unexpectedly interrupted node.
- Structured report generation remains dependent on provider availability, rate limits, and valid structured responses.
- Fallback reports may become lengthy because they preserve collected evidence.
- Separate benchmark assessment calls can extend total execution time beyond the normal research execution budget.
- Independent validation of benchmark reference facts remains pending.
- Experimental results are not yet statistically representative.


### Frontend and Browser Persistence Limitations

- Browser report history is specific to the browser profile and application origin.
- Clearing browser site data can remove saved research reports and question drafts.
- Browser-stored research results are not encrypted by the application.
- Cross-device synchronization and user account management are not implemented.
- Browser storage preserves research results rather than resumable execution checkpoints.
- Research question persistence depends on Streamlit widget synchronization rather than individual keystrokes.
- Browser storage availability and capacity depend on browser configuration and storage quotas.
- Report history does not currently implement pagination or automatic storage limits.
- Cross-tab report history synchronization is not implemented.
- Deleting browser-stored reports does not remove backend Markdown files or downloaded copies.
- Automated frontend tests simulate browser report storage rather than executing IndexedDB operations.
- Browser storage failure scenarios require additional validation.
- JavaScript test coverage has not been measured.
- Detailed provider diagnostics for HTTP 400 responses require further investigation.
- Updated structured-report citation formatting requires successful live verification.
- Public deployment, authentication, and multi-user production infrastructure are not implemented.



## Development Progress

- [x] Day 1 — Project foundation
- [x] Day 2 — Configuration, models, state and research planner
- [x] Day 3 — Web search and researcher workflow
- [x] Day 4 — Evidence evaluation, critical gap identification and iterative research
- [x] Day 5 — Report generation and citation validation
- [x] Day 6 — Advanced reliability and execution controls
- [x] Day 7 — System evaluation and benchmarking framework
- [x] Day 8 — Streamlit user interface and browser persistence
- [ ] Day 9 — Documentation and packaging
- [ ] Day 10 — Final validation
- [ ] Day 11 — Deployment

## Current Status

Under active development.

The core agentic research workflow, structured report generation, research quality evaluation, resource management, retry mechanisms, execution recovery, observability, and benchmark framework have been implemented.

An interactive Streamlit frontend provides research execution, report visualization, evidence inspection, execution metrics, resource monitoring, configuration inspection, and persistent browser-based report management.

The automated test suite contains 789 passing tests with 92.39% statement coverage across the measured backend and frontend Python modules.

Live experiments have verified normal execution, iterative research, rate-limit recovery, search budget enforcement, fallback reporting, structured report generation, frontend integration, and browser persistence.

The latest successful BM-01 benchmark experiment completed research and structured report generation in 18.91 seconds with 100% estimated objective coverage, a groundedness score of 1.0, and zero unresolved agent errors.

These results represent individual experiments rather than general accuracy or reliability guarantees.

Further development will focus on documentation, packaging, broader system validation, and public deployment.
