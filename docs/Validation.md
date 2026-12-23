
# Deep Research Agent — Testing and Validation

## 1. Validation Overview

The Deep Research Agent uses a multi-layered validation strategy
to assess software correctness, execution reliability, research
quality, and resource consumption.

The validation strategy includes:

- Unit testing.
- Component integration testing.
- Workflow and routing testing.
- Failure recovery testing.
- Frontend testing.
- Python code coverage measurement.
- Research quality assessment.
- Live research benchmarking.

Software correctness and research quality are evaluated separately.

Passing automated tests does not independently establish that
generated research reports are factually correct.

## 2. Automated Testing

The project uses pytest as its automated testing framework.

### 2.1 Recorded Regression Results

| Development checkpoint | Passing tests |
|---|---:|
| Day 7 — Research quality improvements | 651 |
| Day 8 — Frontend and persistence | 789 |

The latest confirmed full regression during Day 9 also passed
following dependency and configuration cleanup.

Final regression testing after all Day 9 changes remains pending.

### 2.2 Test Coverage Areas

| Component | Validation scope |
|---|---|
| Configuration | Environment variables, defaults and validation |
| Data models | Required fields, types and numerical constraints |
| Research state | Initialization and state consistency |
| Planner | Structured task generation and failure handling |
| Search integration | Search requests, responses and error handling |
| Researcher | Evidence collection, deduplication and task status |
| Evaluator | Evidence assessment and evaluation validation |
| Follow-up | Query generation, deduplication and budget restrictions |
| Routing | Conditional execution and termination priority |
| Graph | Workflow construction and execution |
| Reporter | Structured reports, citations and fallback behavior |
| Citation utilities | Source identifier validation |
| Groundedness | Finding-level evidence support assessment |
| Source quality | Source metadata and credibility estimation |
| Context management | Evidence preparation and truncation |
| Budget management | Resource limits and reporting reservations |
| Retry utilities | Retry eligibility and delay handling |
| Error handling | External service failure classification |
| Execution | State preservation and failure recovery |
| Metrics | Execution statistics and budget consumption |
| Logging | Logging configuration and behavior |
| CLI | Command-line execution behavior |
| Benchmark runner | Benchmark execution and result processing |
| Streamlit frontend | Workspace behavior and application state |
| Serialization | Persistent report representation and restoration |

### 2.3 Testing Principles

Automated tests are designed to verify individual components and
their interactions under controlled conditions.

External dependencies are mocked where appropriate to:

- Avoid unnecessary API consumption.
- Improve test reproducibility.
- Simulate provider failures.
- Validate uncommon execution conditions.
- Test deterministic application behavior.

Mock-based tests do not replace live external service validation.

## 3. Python Code Coverage

Code coverage is measured using pytest-cov.

### 3.1 Recorded Day 8 Coverage

| Metric | Recorded result |
|---|---:|
| Measured Python statements | 1,971 |
| Covered statements | 1,821 |
| Uncovered statements | 150 |
| Overall statement coverage | 92.39% |
| Passing automated tests | 789 |

Selected component coverage:

| Component | Recorded coverage |
|---|---:|
| Streamlit application | 80% |
| Frontend serialization | 100% |

These measurements represent the Day 8 development checkpoint.

They should not be interpreted as a new measurement of the current
working tree following Day 9 changes.

### 3.2 Coverage Interpretation

Statement coverage measures which Python statements were executed
during testing.

High statement coverage does not guarantee:

- Correctness of every execution path.
- Complete branch coverage.
- Absence of software defects.
- Correctness of LLM-generated content.
- Reliable external service availability.
- Complete JavaScript or browser behavior validation.

Python statement coverage does not directly measure JavaScript
execution coverage.

## 4. Research Quality Metrics

Research quality is evaluated using multiple complementary metrics.

No individual metric is treated as a complete measure of research
correctness.

### 4.1 Objective Coverage

The evaluator assesses initial research objectives using three
coverage categories.

| Assessment | Score |
|---|---:|
| Adequate | 1.0 |
| Partially adequate | 0.5 |
| Inadequate | 0.0 |

The coverage score is calculated as the average contribution of
validated initial objective assessments.

Follow-up research tasks gather additional evidence without
automatically increasing the number of initial objectives.

This reduces artificial coverage changes caused by task expansion.

Coverage scores range from zero to one.

A coverage score of 1.0 indicates that all initial objectives were
assessed as adequately covered. It does not establish that every
relevant fact has been discovered or independently verified.

### 4.2 Critical Objective Coverage

Research objectives can be marked as critical when they represent
essential information required to answer the research question.

Critical information gaps are tracked separately from general
missing information.

Research cannot terminate with the evidence_sufficient reason
while unresolved critical missing information remains recorded.

This prevents a high average coverage score alone from being
treated as sufficient evidence.

### 4.3 Evidence Relevance

Evidence relevance represents the estimated relationship between
a source and its associated research query.

Relevance scores, when available, range from zero to one.

Relevance does not independently establish source reliability or
factual correctness.

### 4.4 Source Credibility

Source credibility represents an estimated assessment of source
characteristics.

The evidence model supports:

- Source domain.
- Source type.
- Estimated credibility score.
- Relevance score.

Credibility scores, when available, range from zero to one.

These scores are heuristic estimates rather than independently
verified measures of source reliability.

### 4.5 Citation Correctness

Citation validation checks whether report source identifiers
correspond to available evidence.

This helps detect invalid or fabricated source references.

Citation correctness is distinct from whether the cited evidence
actually supports the associated research claims.

### 4.6 Groundedness

Groundedness evaluates the relationship between report findings
and their associated evidence.

Supported assessment categories are:

| Category | Meaning |
|---|---|
| supported | Material factual claims are supported by cited evidence |
| partially_supported | Some claims lack sufficient evidence support |
| unsupported | Cited evidence does not adequately support the finding |
| contradicted | Cited evidence conflicts with the finding |

Groundedness is assessed separately from citation reference
validation.

The execution state preserves structured report information and
the evidence supplied to the reporter for quality evaluation.

Groundedness remains dependent on the available evidence and the
assessment process. It is not independent factual verification.

### 4.7 Execution Metrics

The ExecutionMetrics model supports measurable execution
statistics, including:

- Execution duration.
- Total research tasks.
- Completed research tasks.
- Failed research tasks.
- Pending research tasks.
- Collected evidence count.
- Research iteration count.
- Search API call count.
- LLM API call count.
- Execution time budget consumption.
- Iteration budget consumption.
- Search budget consumption.
- LLM budget consumption.
- Research coverage score.
- Termination reason.
- Recorded error count.
- Report generation status.
- Report storage status.

These metrics support performance analysis and comparison between
research executions.

## 5. Benchmarking Methodology

The project includes a dedicated research benchmark dataset and
benchmark execution runner.

### 5.1 Benchmark Components

| Component | Location |
|---|---|
| Benchmark dataset | benchmarks/dataset.json |
| Benchmark runner | benchmarks/runner.py |
| Benchmark runner tests | tests/test_benchmark_runner.py |
| Generated benchmark results | benchmarks/results/ |

Generated benchmark results are excluded from version control.

### 5.2 Benchmark Dataset

The benchmark dataset contains six research cases.

The dataset provides a repeatable collection of research questions
for evaluating research behavior.

A fixed dataset improves comparison between development
checkpoints, although live web search results and LLM responses
may change between executions.

### 5.3 Benchmark Evaluation

Benchmark evaluation considers:

- Research objective coverage.
- Critical information gaps.
- Citation correctness.
- Groundedness.
- Execution duration.
- Search and LLM resource consumption.
- Research iterations.
- Termination behavior.
- Report availability.
- Execution errors.

### 5.4 Benchmark Status

The complete six-case live benchmark remains pending.

Individual recorded research executions should not be interpreted
as aggregate benchmark performance.

No dataset-wide average coverage, groundedness, success rate or
execution duration is claimed before the complete benchmark has
been executed and evaluated.

## 6. Recorded Experimental Results

Detailed historical experiments from Days 4–8 are preserved
in the Live Research Validation section of this document.

These experiments cover iterative research, structured report
generation, rate-limit recovery, budget exhaustion, research
quality assessment, and frontend integration.

The final individual BM-01 benchmark was recorded during Day 7.

Historical experimental results represent individual executions
and should not be interpreted as aggregate system performance.

## 7. Reliability and Failure Validation

Reliability validation focuses on controlled execution,
predictable termination and preservation of available research
when failures occur.

### 7.1 Execution Budget Validation

The system includes automated validation of:

- Maximum research iterations.
- Maximum search API calls.
- Maximum LLM API calls.
- Execution time budgets.
- Reserved reporting time.
- Reserved reporting LLM calls.
- Budget exhaustion handling.

Application-level budgets reduce uncontrolled resource
consumption but do not guarantee strict process-level deadlines.

### 7.2 External Service Failure Handling

The application includes mechanisms for handling external
service failures.

Validation areas include:

- API error classification.
- Retry eligibility.
- Provider retry guidance.
- Retry delay calculation.
- Bounded retry behavior.
- Resource availability before retrying.

Not every provider error is retryable or recoverable.

### 7.3 Evaluation Reliability

Evaluation validation includes:

- Missing objective assessments.
- Duplicate objective assessments.
- Invalid task identifiers.
- Invalid supporting source identifiers.
- Missing evidence references.
- Critical information gaps.
- Conservative handling of invalid assessments.

The system separates raw LLM-generated evaluations from
application-level evaluation results.

### 7.4 Execution Recovery

The execution layer supports recovery from unexpected graph
failures and user interruption.

Recovery mechanisms include:

- Preservation of completed graph state snapshots.
- Preservation of available research evidence.
- Historical evaluation preservation.
- Fallback report generation without another LLM call.
- Emergency report generation.
- Report preservation when storage fails.

These mechanisms reduce information loss during incomplete
research executions.

Recovery does not provide durable checkpointing or guaranteed
preservation of unfinished work inside a failed node.

### 7.5 Frontend Validation

Frontend testing covers application behavior and report
serialization.

The frontend supports browser-side persistence through
localStorage and IndexedDB.

Automated Python frontend tests and serialization tests provide
partial validation of this behavior.

Additional real-browser validation is required to assess
JavaScript integration, browser persistence and complete
end-to-end user interactions.

## 8. Known Issues and Observations

### 8.1 Intermittent Streamlit Test Timeout

During Day 9 regression testing, the
test_workspace_page_routing test encountered a Streamlit
AppTest timeout.

The initial regression result contained 788 passing tests and
one failing test.

The affected test passed when executed independently.

A subsequent full regression also passed.

No timeout configuration was changed as part of this observation.

Status: Intermittent failure observed; permanent resolution has
not been established.

### 8.2 Groq HTTP 400 Response

A Groq HTTP 400 response has been identified as requiring
additional investigation during final system validation.

The root cause has not been conclusively established.

Status: Investigation pending.

### 8.3 Live Citation Formatting

Additional live research execution is required to verify citation
formatting in generated reports.

Automated citation validation tests do not independently confirm
every possible live LLM output format.

Status: Final live verification pending.

## 9. Reproducing Validation Results

Run the following commands from the project root.

### 9.1 Install Dependencies

```powershell
uv sync --locked
```

### 9.2 Verify Dependency Lock Consistency

```powershell
uv lock --check
```

### 9.3 Run Automated Tests

```powershell
uv run python -m pytest -q
```

### 9.4 Run Tests with Coverage

```powershell
uv run python -m pytest --cov=research_agent --cov=frontend --cov=app --cov=main --cov-report=term-missing
```

Coverage results depend on the selected modules, current source
code and executed tests.

### 9.5 Run an Individual Test File

```powershell
uv run python -m pytest tests/test_config.py -v
```

### 9.6 Investigate the Observed Frontend Timeout

```powershell
uv run python -m pytest tests/test_app.py::test_workspace_page_routing -v
```

### 9.7 Live Benchmark Requirements

Live benchmarking requires:

- Valid Groq API credentials.
- Valid Tavily API credentials.
- Network connectivity.
- Available provider capacity.
- Sufficient API usage allowance.
- A consistent execution configuration.

Live benchmark execution may consume external API resources.

Consult the benchmark runner implementation and project README
for supported benchmark execution options.

## 10. Pending Final System Validation

The following activities remain scheduled for final system
validation.

| Validation activity | Status |
|---|---|
| Final post-cleanup automated regression | Pending |
| Updated Python coverage measurement | Pending |
| Complete six-case live benchmark | Pending |
| Aggregate benchmark analysis | Pending |
| Groq HTTP 400 root-cause investigation | Pending |
| Live citation formatting verification | Pending |
| Remaining reliability scenarios | Pending |
| Additional real-browser validation | Pending |

Results should be recorded only after the corresponding
validation activity has been completed.

## 11. Validation Limitations

The current validation strategy has the following limitations:

1. Automated tests cannot cover every possible execution scenario.

2. Statement coverage does not establish complete software
   correctness.

3. Mocked API responses do not reproduce every live provider
   behavior.

4. Search results may change between benchmark executions.

5. LLM-generated assessments may vary across executions.

6. Estimated objective coverage is not equivalent to independent
   research completeness.

7. Source credibility scores are heuristic estimates.

8. Citation validity does not guarantee factual correctness.

9. Groundedness does not constitute independent fact-checking.

10. Python coverage does not directly measure browser-side
    JavaScript execution.

11. Individual benchmark executions do not establish aggregate
    system performance.

12. Application-level execution controls do not guarantee strict
    wall-clock deadlines.

## 12. Validation Summary

The Deep Research Agent includes automated testing, structured
data validation, deterministic execution controls, research
quality assessment, and benchmarking infrastructure.

Recorded development checkpoints demonstrate substantial
automated test coverage and successful individual research
executions.

The complete live benchmark and remaining end-to-end validation
activities must be completed before making broader claims about
system-wide research quality and reliability.

## Related Documentation

- [Project README](../README.md)
- [System Architecture](Architecture.md)
- [Original Technical Design](Project_Design.md)

---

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


---

## Day 9 — Dependency Packaging and Final Regression

Validation date: December 23, 2026.

### Reproducible Installation

- Dependency lockfile consistency verified.
- Fresh isolated virtual environment created.
- Successfully installed 76 locked dependency packages.
- External dependency and internal module imports passed.
- Automated tests passed in the fresh environment.
- Temporary environment removed successfully.
- Original development environment restored.

### Final Regression Results

| Metric | Observed result |
|---|---:|
| Automated tests passed | 789 |
| Failed tests | 0 |
| Total executable statements | 1,970 |
| Covered statements | 1,820 |
| Uncovered statements | 150 |
| Python statement coverage | 92.39% |
| Test execution duration | 34.42 seconds |

The coverage measurement includes the research backend,
Python frontend modules, and Streamlit application.

The CLI, benchmark runner, and browser JavaScript coverage
are excluded from this measurement.

No regression was detected following dependency removal,
configuration cleanup, and unused asset removal.

The full live benchmark suite, remaining provider diagnostics,
and production deployment require separate validation.
