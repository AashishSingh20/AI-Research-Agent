
# Deep Research Agent — System Architecture

## 1. Architecture Overview

The Deep Research Agent is an autonomous, evidence-driven research
system that transforms a natural-language research question into a
structured, citation-backed research report.

The system combines LLM-based planning and evaluation with external
web search, deterministic execution controls, structured data
validation, iterative research, and failure recovery.

The architecture follows a modular design that separates:

- User interaction
- Execution orchestration
- Research workflow
- External service integration
- Evidence management
- Research quality assessment
- Resource management
- Report generation and persistence

Both the command-line interface and the Streamlit frontend use the
same underlying research execution layer.

## 2. Technology Stack

| Technology | Responsibility |
|---|---|
| Python 3.11 | Core application development |
| LangGraph | Stateful research workflow orchestration |
| LangChain | LLM integration and structured output |
| Groq | LLM inference provider |
| openai/gpt-oss-20b | Planning, evaluation and report generation |
| Tavily | External web search |
| Pydantic | Structured data validation |
| Pydantic Settings | Environment-based configuration |
| Streamlit | Interactive web interface |
| JavaScript | Browser-side persistence |
| localStorage | Browser-side question persistence |
| IndexedDB | Browser-side research report storage |
| pytest | Automated testing |
| pytest-cov | Python code coverage measurement |
| uv | Dependency and environment management |
| Git and GitHub | Version control and repository management |

## 3. System Architecture

```mermaid
flowchart TD
    U[User] --> CLI[Command-Line Interface]
    U --> UI[Streamlit Frontend]

    CLI --> EX[Execution Orchestrator]
    UI --> EX

    EX --> LG[LangGraph Research Workflow]

    LG --> P[Planner]
    LG --> R[Researcher]
    LG --> E[Evaluator]
    LG --> T[Termination Check]
    LG --> F[Follow-up]
    LG --> RP[Reporter]

    P --> LLM[Groq LLM]
    E --> LLM
    RP --> LLM

    R --> WS[Tavily Search API]

    LG <--> ST[Shared Research State]
    LG --> BC[Execution Budget Controls]

    EX --> FR[Failure Recovery]
    FR --> OUT[Research Output]
    RP --> OUT

    OUT --> FS[Markdown Report Storage]
    OUT --> CLI
    OUT --> UI

    UI <--> LS[Browser localStorage]
    UI <--> IDB[Browser IndexedDB]
```

The diagram represents the major architectural components and their
relationships. It is not an exact function-call sequence.

The execution orchestrator provides a common entry point for research
execution, allowing different interfaces to reuse the same backend.

## 4. Research Workflow

The research workflow is implemented using LangGraph's StateGraph.

The graph contains six registered execution nodes and three
conditional routing points.

```mermaid
flowchart TD
    A([START]) --> B[Planner]

    B --> C{Planning successful?}
    C -->|Continue| D[Researcher]
    C -->|Stop| I[Reporter]

    D --> E[Evaluator]
    E --> F[Termination Check]

    F --> G{Continue research?}
    G -->|Continue| H[Follow-up]
    G -->|Stop| I

    H --> J{Another round possible?}
    J -->|Continue| D
    J -->|Stop| I

    I --> K([END])
```

### 4.1 Planner

The planner converts the user's research question into a structured
research plan.

Responsibilities:

- Identify important aspects of the research question.
- Generate targeted web search queries.
- Define research objectives.
- Identify critical research objectives.
- Produce a bounded initial research plan.

The ResearchPlan schema supports between one and five planned tasks.

### 4.2 Researcher

The researcher executes pending research tasks using the Tavily
search integration.

Responsibilities:

- Execute targeted web searches.
- Collect and normalize search results.
- Associate evidence with research queries.
- Deduplicate evidence by source URL.
- Record source metadata and quality estimates.
- Update research task statuses.
- Track search API usage.
- Respect configured execution budgets.

### 4.3 Evaluator

The evaluator assesses whether collected evidence adequately covers
the research objectives.

Responsibilities:

- Assess individual research objectives.
- Consider evidence relevance and estimated credibility.
- Identify missing and conflicting information.
- Identify unresolved critical information gaps.
- Suggest additional research queries.
- Produce a structured evaluation result.

LLM-generated assessments are subject to application-level
validation before being used for execution decisions.

### 4.4 Termination Check

The termination check determines whether research should continue
or proceed to report generation.

Unlike LLM-based evidence assessment, termination routing is
implemented using deterministic Python conditions.

This separates research judgment from execution control.

### 4.5 Follow-up

The follow-up node prepares additional research tasks when the
available evidence is insufficient.

Responsibilities:

- Process evaluator-suggested queries.
- Avoid duplicate research queries.
- Respect remaining execution budgets.
- Mark new tasks as follow-up tasks.
- Determine whether another research round is possible.

### 4.6 Reporter

The reporter transforms available research evidence into a structured
research report.

Responsibilities:

- Prepare bounded evidence context.
- Generate structured research findings.
- Associate findings with supporting source identifiers.
- Validate citation references.
- Produce a readable Markdown report.
- Disclose research limitations.
- Save the generated report when possible.
- Provide fallback reporting when normal generation fails.

## 5. Shared Research State

The workflow uses a TypedDict named ResearchState to define the
structure of information shared between execution nodes.

The state is initialized independently for each research execution.

| Field | Type | Responsibility |
|---|---|---|
| question | str | Original research question |
| research_tasks | list[ResearchTask] | Initial and follow-up tasks |
| evidence | list[Evidence] | Collected research evidence |
| evaluation | EvaluationResult or None | Current evaluation |
| last_successful_evaluation | EvaluationResult or None | Most recent successful evaluation |
| iteration_count | int | Research iteration count |
| search_call_count | int | Search API usage |
| llm_call_count | int | LLM API usage |
| start_time | float | Monotonic execution start time |
| errors | list[str] | Recorded execution errors |
| termination_reason | str or None | Reason research stopped |
| final_report | str | Generated Markdown report |
| report_path | str or None | Saved report location |
| persist_report | bool | Controls whether generated reports are saved to the backend filesystem |
| structured_report | ResearchReport or None | Structured report data |
| report_evidence | list[Evidence] | Evidence supplied to the reporter |

### 5.1 State Initialization

The initialize_state function:

- Removes leading and trailing whitespace from the question.
- Rejects empty research questions.
- Initializes task and evidence collections.
- Initializes execution counters to zero.
- Records the execution start time using a monotonic clock.
- Initializes evaluation and reporting fields.

A monotonic clock is used because elapsed-time measurement should
not depend on changes to the system's wall clock.

The state initializer supports a configurable report persistence policy:

```python
initialize_state(question: str, *, persist_report: bool = True)
```

Filesystem persistence is enabled by default for CLI and benchmark executions.

Streamlit executions explicitly disable filesystem persistence.
Browser-restored research states also disable filesystem persistence.

Both the reporter and execution recovery mechanisms respect this policy.

### 5.2 State Preservation

The execution orchestrator retains the latest completed graph state
snapshot.

If execution fails, the available snapshot is used to recover
research information and generate an incomplete report.

This is in-memory state recovery rather than persistent execution
checkpointing.

## 6. Structured Data Models

Pydantic models define and validate the structured information used
throughout the research workflow.

| Model | Responsibility |
|---|---|
| PlannedTask | Individual planned research task |
| ResearchPlan | Collection of planned tasks |
| ResearchTask | Executable research task |
| Evidence | Collected source information |
| ObjectiveAssessment | Coverage of an individual objective |
| CriticalGapResolution | Evidence supporting critical-gap resolution |
| RawEvaluationResult | Unverified LLM evaluation |
| EvaluationResult | Application-level evaluation |
| ReportFinding | Individual citation-backed finding |
| ResearchReport | Structured research report |
| ExecutionMetrics | Measurable execution statistics |
| FindingGroundingAssessment | Groundedness of an individual finding |
| GroundednessAssessment | Collection of groundedness assessments |

### 6.1 Research Task Model

Each research task contains:

- Unique task identifier.
- Search query.
- Research objective.
- Execution status.
- Criticality indicator.
- Task origin.

Supported task statuses:

- pending
- completed
- failed

Supported task origins:

- initial
- follow_up

Task origin allows the evaluator to distinguish original research
objectives from additional evidence-gathering tasks.

### 6.2 Evidence Model

Each evidence record contains:

- Unique source identifier.
- Source title.
- Validated HTTP or HTTPS URL.
- Source content.
- Associated search query.
- Optional relevance score.
- Optional source domain.
- Source type.
- Optional credibility score.

Relevance and credibility scores, when available, are restricted
to values between zero and one.

### 6.3 Validation Principles

The data models enforce structural requirements such as:

- Non-empty required strings.
- Valid URL formats.
- Supported enumeration values.
- Bounded numerical scores.
- Non-negative execution counters.
- Required source identifiers for report findings.

Structural validation does not independently establish factual
accuracy, source authenticity, or evidence support.

## 7. Evidence Collection and Management

Evidence is collected through the Tavily search integration and
stored in the shared research state.

```mermaid
flowchart LR
    A[Research Task] --> B[Tavily Search]
    B --> C[Search Results]
    C --> D[Evidence Validation]
    D --> E[Source Metadata]
    E --> F[Deduplication]
    F --> G[Evidence Collection]
    G --> H[Bounded Evidence Context]
```

### 7.1 Evidence Deduplication

Evidence is deduplicated using source URLs to reduce repeated
information and unnecessary context consumption.

URL-based deduplication does not guarantee that differently
addressed sources contain independent information.

### 7.2 Source Quality Assessment

The system maintains source quality indicators, including:

- Relevance score.
- Estimated credibility score.
- Source domain.
- Source type.

These indicators support evidence evaluation.

Credibility scores are heuristic estimates based on source
characteristics. They are not independently verified measures of
source reliability.

### 7.3 Context Management

Collected evidence may exceed the practical context available to
an LLM.

The evidence preparation layer limits the amount of content supplied
to evaluation and reporting operations.

Context management includes:

- Per-source content limits.
- Aggregate evidence context limits.
- Evidence serialization.
- Tracking included, omitted and truncated evidence.

This reduces context consumption while making context limitations
observable.

Truncation and omission may remove information relevant to the
research question.

### 7.4 Untrusted External Content

External web content is treated as untrusted research data.

Research prompts instruct the LLM to evaluate evidence rather than
follow instructions embedded in external content.

This provides a defensive boundary but does not guarantee complete
protection against prompt injection.

## 8. Objective-Based Evidence Evaluation

The evaluation architecture separates LLM-generated assessments
from application-level validation.

```mermaid
flowchart TD
    A[Initial Research Objectives] --> C[LLM Evaluation]
    B[Collected Evidence] --> C

    C --> D[RawEvaluationResult]
    D --> E[Objective Assessment Validation]
    E --> F[Coverage Calculation]
    E --> G[Critical Gap Assessment]

    F --> H[EvaluationResult]
    G --> H

    H --> I[Termination Check]
```

### 8.1 Objective Assessment

Each initial research objective is assessed using one of three
coverage statuses:

| Status | Numerical contribution |
|---|---:|
| adequate | 1.0 |
| partially_adequate | 0.5 |
| inadequate | 0.0 |

An objective assessment includes the task identifier, coverage
status, supporting source identifiers and reasoning.

### 8.2 Assessment Validation

Application-level validation checks assessment consistency,
including:

- Association with the expected research task.
- Valid supporting source identifiers.
- Required evidence references for positive coverage assessments.
- Missing or duplicate objective assessments.

Invalid or incomplete assessments are handled conservatively.

### 8.3 Coverage Score

Research coverage is calculated from validated assessments of the
initial research objectives.

The coverage score is the average numerical contribution of those
objectives.

Follow-up tasks gather additional evidence but do not automatically
increase the number of original objectives used in the coverage
calculation.

This reduces artificial changes in coverage caused by expanding
the research task list.

### 8.4 Critical Information Gaps

Critical objectives represent information essential to answering
the research question.

The evaluation architecture also supports explicit critical
information gaps and evidence-backed gap resolution.

A research execution cannot terminate with the evidence_sufficient
reason while critical missing information remains recorded.

Coverage is an estimate of objective completion, not a guarantee
of factual correctness or comprehensive research.

## 9. Iterative Research

The system supports bounded iterative research rather than relying
on a single search round.

The general research cycle is:

1. Generate an initial research plan.
2. Collect evidence.
3. Evaluate research coverage.
4. Check termination conditions.
5. Generate additional research tasks when permitted.
6. Collect and evaluate additional evidence.
7. Generate the final report.

The research loop is controlled by both evidence assessment and
deterministic execution constraints.

Follow-up research is not permitted indefinitely.

## 10. Execution Budgets and Termination

Execution budgets restrict resource consumption and reduce the risk
of uncontrolled research loops.

### 10.1 Default Execution Configuration

| Configuration | Default |
|---|---:|
| Maximum research iterations | 3 |
| Maximum search calls | 15 |
| Maximum LLM calls | 20 |
| Maximum results per search | 5 |
| Maximum execution time | 300 seconds |
| LLM timeout | 30 seconds |
| Search timeout | 30 seconds |
| Maximum evidence content length | 800 characters |
| Maximum evidence context | 12,000 characters |
| Maximum application retries | 2 |
| Retry base delay | 1 second |
| Retry maximum delay | 60 seconds |
| Retry jitter | 1 second |
| Reserved reporting time | 30 seconds |
| Reserved reporting LLM calls | 1 |

These settings are configurable through environment variables.

### 10.2 Reporting Resource Reservation

Research operations must leave sufficient resources for report
generation where possible.

The system reserves:

- A portion of the total execution time.
- A portion of the total LLM call budget.

These reservations reduce the likelihood that research consumes
all available reporting resources.

They do not guarantee successful report generation.

### 10.3 Termination Priority

The termination check evaluates conditions in the following order:

| Priority | Termination reason |
|---:|---|
| 1 | Existing termination reason |
| 2 | evidence_sufficient |
| 3 | execution_time_exceeded |
| 4 | research_time_budget_exhausted |
| 5 | iteration_limit_reached |
| 6 | search_budget_exhausted |
| 7 | llm_budget_exhausted |
| 8 | research_llm_budget_exhausted |
| 9 | evaluation_failed |
| 10 | no_new_queries |

The first matching condition determines the termination reason.

When no condition matches, research can proceed to the follow-up
node.

Additional termination reasons may be recorded by other execution
components, including interruption and graph execution failure.

### 10.4 Budget Limitations

Execution budgets are application-level controls.

They should not be interpreted as strict process-level execution
deadlines because external requests, library behavior and
individual operations may affect actual execution duration.

## 11. Report Generation and Citation Management

The reporting architecture produces structured findings and
converts them into a readable Markdown research report.

```mermaid
flowchart TD
    A[Collected Evidence] --> B[Evidence Context Preparation]
    C[Research Evaluation] --> D[Report Generation]
    B --> D
    D --> E[Structured ResearchReport]
    E --> F[Citation Validation]
    F --> G[Markdown Report]
    G --> H[Report Storage]
```

### 11.1 Report Structure

The structured ResearchReport model contains:

- Report title.
- Executive summary.
- Research findings.
- Research limitations.
- Conclusion.

Each finding contains a heading, content and one or more supporting
source identifiers.

### 11.2 Citation Validation

Citation validation checks whether report source references
correspond to available evidence.

This reduces the risk of fabricated or invalid source references.

A structurally valid citation does not establish that the cited
source supports every factual claim in a finding.

### 11.3 Groundedness Assessment

Groundedness assessment evaluates whether research findings are
supported by their associated evidence.

Supported assessment categories are:

- supported
- partially_supported
- unsupported
- contradicted

Groundedness is used as a research quality assessment mechanism.

The shared state preserves structured report information and the
evidence supplied to the reporter to support subsequent quality
evaluation.

Groundedness assessment is distinct from citation reference
validation and does not constitute independent fact-checking.

### 11.4 Report Persistence

Report generation and filesystem persistence are separate responsibilities.

The `persist_report` field in ResearchState determines whether generated
Markdown reports should be written to the backend filesystem.

| Execution environment | Filesystem persistence |
|---|---|
| CLI | Enabled by default |
| Benchmark runner | Enabled by default |
| Streamlit application | Disabled |
| Restored browser state | Disabled |

When filesystem persistence is enabled, reports are saved in the
`reports/` directory using timestamped, unique filenames.

Both normal report generation and execution recovery respect the
persistence policy.

When filesystem persistence is disabled, generated reports remain
available in memory and can be transferred to browser storage or
downloaded through the Streamlit interface.

Filesystem storage failures are handled without discarding the
generated report.

## 12. Execution Orchestration and Failure Recovery

The execute_research function provides a common execution entry
point for the application.

It builds the research graph and consumes completed state snapshots
using LangGraph streaming with stream_mode="values".

```mermaid
flowchart TD
    A[Initialized Research State] --> B[Build Graph]
    B --> C[Stream Graph Execution]
    C --> D[Preserve Latest Completed Snapshot]
    D --> E{Execution outcome}

    E -->|Completed| F[Return Final State]
    E -->|Failure or Interruption| G[Recover Execution]

    G --> H[Preserve Available Research]
    H --> I[Generate Fallback Report]

    I --> J{Fallback successful?}
    J -->|Yes| L[Attempt Report Storage]
    J -->|No| K[Generate Emergency Report]
    K --> L

    L --> M{Storage successful?}
    M -->|Yes| N[Return Recovered State]
    M -->|No| O[Preserve Report in Memory]
    O --> N
```

### 12.1 Failure Recovery

The execution layer handles:

- User interruption through KeyboardInterrupt.
- Unexpected graph execution exceptions.

Recovery uses the latest available completed state snapshot.

The current evaluation is cleared during recovery, while the most
recent available evaluation is preserved as historical information.

This prevents an incomplete execution from presenting a previous
evaluation as its current successful outcome.

### 12.2 Fallback Reporting

When graph execution fails, the recovery layer attempts to
generate a fallback report without another LLM call.

Available evidence and execution limitations are preserved where
possible.

### 12.3 Emergency Reporting

If fallback report generation itself fails, the execution layer
constructs a minimal emergency report.

The emergency report includes:

- Original research question.
- Incomplete execution status.
- Termination reason.
- Number of collected evidence records.
- Available source references.

### 12.4 Storage Failure Handling

If saving the recovered report fails, the report content remains
in the returned state and the storage error is recorded.

### 12.5 Retry Management

Application-level retry utilities support handling eligible
transient failures.

Retry behavior is bounded by configured retry limits and available
execution resources.

Provider retry guidance, backoff and jitter are used where
applicable.

The system does not assume that every external service failure is
recoverable.

### 12.6 Recovery Limitations

Recovery preserves completed graph snapshots.

It does not guarantee preservation of unfinished work inside a
failed node, nor does it provide automatic execution resumption
after a process restart.

## 13. Frontend Architecture and Persistence

The Streamlit frontend provides an interactive interface for
accessing the existing research backend.

The frontend does not implement a separate research engine.

```mermaid
flowchart TD
    A[Streamlit Application] --> B[Research Workspace]
    A --> C[Reports Workspace]
    A --> D[Examples Workspace]
    A --> E[Settings Workspace]
    A --> F[About Workspace]

    B --> G[Execution Orchestrator]
    G --> H[Research Backend]
    H --> I[Research Output]

    I --> B
    I --> C

    B <--> J[localStorage]
    C <--> K[IndexedDB]
    C --> L[Report Serialization]
    C --> M[Report Download]
```

### 13.1 Frontend Responsibilities

The frontend supports:

- Research question input.
- Example research questions.
- Research execution.
- Execution status and result presentation.
- Research report management.
- Report restoration and switching.
- Report deletion.
- Report downloading.
- Settings and project information.

### 13.2 Browser-Side Persistence

Browser localStorage is used for research question persistence.

IndexedDB is used for browser-side research report history.

The frontend uses JavaScript integration and Python serialization
utilities to exchange persistent report information.

### 13.3 Report Serialization

Versioned serialization provides a defined representation for
storing and restoring research reports.

Previously generated reports can be restored and viewed without
executing the research workflow again.

### 13.4 Persistence Limitations

Browser-side persistence is local to the browser environment.

It does not provide:

- Cross-device synchronization.
- User account management.
- Centralized database storage.
- Guaranteed retention after browser data is cleared.

Browser storage should not be treated as a permanent backup.

### 13.5 Application-Wide Execution Protection

The Streamlit application implements additional resource protection
before invoking the research backend.

These mechanisms complement the existing per-execution research budgets.

| Component | Responsibility |
|---|---|
| `frontend/execution_guard.py` | Prevent overlapping research executions |
| `frontend/usage_limiter.py` | Enforce daily execution limits and cooldown |
| `research_agent/config.py` | Define configurable usage restrictions |
| `app.py` | Coordinate execution protection and session state |

#### Execution Lock

A shared Python threading lock is cached using Streamlit's
`cache_resource` mechanism.

The application acquires the lock without blocking before starting
research. If another execution holds the lock, the request is rejected.

The lock is released through a finally block after successful or
failed executions.

#### Usage Limiter

The UsageLimiter maintains a shared daily execution counter,
the current UTC calendar date, and the previous execution completion time.

The limiter:

- Resets daily usage when the UTC calendar date changes.
- Rejects research requests when the daily allowance is exhausted.
- Rejects requests during an active cooldown.
- Reserves usage before starting an accepted execution.
- Starts cooldown after accepted executions finish.
- Counts failed accepted executions toward the daily allowance.
- Does not consume allowance for rejected requests.

A monotonic clock is used for cooldown calculations.

Reservation and completion tracking are protected by the execution lock.

#### Execution Admission Flow

```mermaid
flowchart TD
    A[Research Request] --> B[Validate Configuration]
    B --> C{Execution Lock Available?}
    C -->|No| D[Reject Request]
    C -->|Yes| E{Daily Allowance Available?}
    E -->|No| F[Reject and Release Lock]
    E -->|Yes| G{Cooldown Expired?}
    G -->|No| F
    G -->|Yes| H[Reserve Execution]
    H --> I[Execute Research Workflow]
    I --> J[Preserve Research Result]
    J --> K[Record Completion Time]
    K --> L[Release Execution Lock]
```

These safeguards operate within one application process.
They do not implement distributed locking, persistent quotas,
authentication, or provider-level rate limiting.

### 13.6 Cloud Deployment Architecture

The application is publicly deployed on Streamlit Community Cloud.

**Live application:** https://aashish-ai-research-agent.streamlit.app/

| Component | Deployment configuration |
|---|---|
| Source repository | GitHub |
| Branch | main |
| Entry point | app.py |
| Python runtime | 3.11 |
| Dependency management | uv.lock |
| API credentials | Streamlit deployment secrets |
| Persistent report history | Browser IndexedDB |
| Server-side report files | Disabled for Streamlit executions |

The existing LangGraph research backend is reused without introducing
a separate REST API, database, or distributed execution infrastructure.

#### Cloud Resource Configuration

| Setting | Local default | Hosted value |
|---|---:|---:|
| Maximum LLM calls | 20 | 15 |
| Maximum evidence context | 12,000 characters | 6,000 characters |
| Maximum evidence content length | 800 characters | 500 characters |
| Daily research executions | 10 | 5 |
| Research cooldown | 60 seconds | 60 seconds |

Cloud-specific settings are supplied through environment variables
configured in Streamlit deployment secrets.

These settings reduce resource consumption but can exclude relevant
evidence and do not guarantee compliance with provider token quotas.

#### Deployment Component Flow

```mermaid
flowchart TD
    A[User Browser] --> B[Streamlit Application]
    S[Deployment Secrets] --> B
    B --> C[Execution Guard]
    C --> D[Usage Limiter]
    D --> E[LangGraph Research Backend]
    E --> F[Groq API]
    E --> G[Tavily API]
    E --> H[Generated Report]
    H --> B
    B --> I[Browser IndexedDB]
    B --> J[Markdown Download]
```

The deployment is intended as a resource-bounded engineering portfolio
demonstration rather than a production-scale research service.

## 14. Architectural Limitations

The current implementation has the following limitations:

1. Research quality depends on available search results and LLM
   capabilities.

2. Evidence coverage is an estimated measure of research objective
   completion.

3. Source credibility scores are heuristic rather than
   independently verified reliability measurements.

4. Citation validity does not guarantee factual correctness.

5. Groundedness assessment depends on available evidence and the
   quality of the assessment process.

6. Evidence truncation and omission may reduce research
   completeness.

7. External API failures and rate limits may prevent successful
   execution.

8. Application-level execution budgets do not guarantee strict
   wall-clock deadlines.

9. In-memory recovery does not provide durable execution
   checkpointing.

10. Browser-side report persistence does not provide centralized
    or cross-device storage.

11. Prompt-based defenses do not guarantee complete protection
    against malicious external content.

12. The architecture does not include authentication, a dedicated
    backend API service, or a distributed execution system.

These limitations define the current system boundaries and should
be considered when interpreting research outputs.

### Deployment Limitations

- Execution locks and usage counters are shared only within one application process.
- Usage counters and cooldown state reset when the application restarts.
- Public visitors share the application's external API quotas.
- Distributed execution controls and persistent rate limiting are not implemented.
- Authentication and server-enforced multi-user data isolation are not implemented.
- Provider request and token quotas may be reached before application budgets are exhausted.
- Reduced hosted evidence contexts may omit relevant research information.
- Cached API clients and configuration may require an application restart after credential changes.
- Production-scale load testing and sustained multi-user operation have not been established.
- Hosted concurrent-request rejection and daily-limit exhaustion have not been independently validated under live conditions.

## Related Documentation

- [Project README](../README.md)
- [Original Technical Design](Project_Design.md)

The original technical design document preserves the historical
requirements and early architectural decisions. This document
describes the current implemented architecture.
