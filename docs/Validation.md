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
| Day 9 — Dependency packaging | 789 |
| Day 10 — Final system validation | 816 |

The Day 10 full regression passed with zero failures in 26.27 seconds before formatting-only cleanup.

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

### 3.1 Recorded Coverage by Checkpoint

| Metric | Day 8 | Day 9 | Day 10 |
|---|---:|---:|---:|
| Measured Python statements | 1,971 | 1,970 | 1,997 |
| Covered statements | 1,821 | 1,820 | 1,847 |
| Uncovered statements | 150 | 150 | 150 |
| Overall statement coverage | 92.39% | 92.39% | 92.49% |
| Passing automated tests | 789 | 789 | 816 |

Day 10 selected component coverage: application 80%, serialization 100%,
error classification 100%, groundedness 100%, execution and routing 100%,
retry utilities 97%, evaluator 97%, reporter 97%, researcher 94%,
and citation utilities 98%. The application accounts for 120 uncovered statements.
The measured scope excludes the CLI, benchmark runner and browser JavaScript.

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

The runner records agent execution metrics, estimated planner-objective coverage,
report availability, termination and errors. It separately attempts LLM-based
finding groundedness assessment. Automated behavior checks compare research
completion and, where specified, expected termination reason.

Fixed benchmark objectives, citation presentation, source authority, disclosure
and conflict handling are reviewed manually. The runner does not automatically
verify every expected behavior flag, reference fact or reference URL. Planner
objectives may differ from fixed benchmark objectives. Groundedness calls and
elapsed time are excluded from main agent metrics.

### 5.4 Benchmark Status

All six cases were executed on Day 10: five live-search cases and one controlled
synthetic-evidence case (BM-06). Latest executions matched expected completion
behavior in six of six cases. All six saved structured reports with zero recorded
agent errors. Only two latest groundedness assessments succeeded. The latest
results span different implementation checkpoints and are not a controlled
measurement of the final configuration. Detailed results appear in the Day 10 section.

## 6. Recorded Experimental Results

Detailed historical experiments from Days 4–10 are preserved
in the Live Research Validation section of this document.

These experiments cover iterative research, structured report
generation, rate-limit recovery, budget exhaustion, research
quality assessment, and frontend integration.

The Day 7 BM-01 experiment is retained as a historical checkpoint; Day 10 includes a new BM-01 execution.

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

Manual browser checks were performed on Days 8 and 10. These cover exercised interactions only; comprehensive JavaScript and cross-browser validation remain future work.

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

Day 10 diagnostics identified `json_validate_failed` in live Groq HTTP 400
responses. Safe logging now records HTTP status and provider code without
logging raw provider bodies or generated content. This specific Groq error is
classified as retryable output parsing; other HTTP 400 errors remain non-retryable.
Strict JSON schema mode was enabled for evaluator, reporter and groundedness.

Observed evaluator success was 2/6 in original benchmark executions and 4/4
in selected reruns after improvements. These small, non-controlled samples do
not establish causation or a production success rate. JSON validation failures
still occurred in groundedness and live frontend report generation after strict
mode was enabled. The precise provider-side cause remains unresolved.

Status: failure category identified and mitigated; not eliminated.

### 8.3 Live Citation Formatting

Day 10 structured reports were manually inspected for sequential numbering,
reference mapping and disclosure. Finding citation IDs passed application
validation. Some reports still exposed internal source or task identifiers in
free text. Source URLs and all factual claims were not independently verified.

Status: live verification completed with limitations.

### 8.4 Streamlit Fragment Lifecycle Warning

A fragment-not-found warning appeared after a Day 10 fallback report was saved.
Subsequent manual history, rendering, refresh, download and deletion checks
passed. The warning was not independently reproduced or resolved.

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
uv run --locked python -m pytest --cov=research_agent --cov=frontend --cov=app --cov-report=term-missing -q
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

## 10. Final System Validation Status

| Validation activity | Status |
|---|---|
| Full automated regression | Passed: 816 tests |
| Updated Python coverage | Measured: 92.49% |
| Six-case benchmark execution | Completed with quality limitations |
| Benchmark comparison | Descriptive analysis completed |
| Groq HTTP 400 investigation | Failure category identified; provider cause unresolved |
| Live citation formatting | Verified with limitations |
| Targeted reliability regression | Passed |
| Manual browser validation | Completed for exercised flows |
| Dependency lock and targeted credential checks | Passed |
| Hosted deployment validation | Pending (Day 11) |

No comprehensive security audit, independent fact-checking, load testing or
production reliability certification is claimed.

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

13. Latest benchmark results span different implementation checkpoints;
    groundedness was unavailable in four of six latest results.

14. Planner criticality can differ from fixed benchmark requirements.
    Academic source prioritization, internal identifier formatting and
    duplicate gap descriptions remain improvement areas.

15. Targeted credential checks do not cover all secret formats or Git history.

## 12. Validation Summary

Day 10 completed the planned local validation cycle with 816 passing tests,
92.49% Python statement coverage, six benchmark cases executed and manual
browser checks. All six latest benchmark executions matched expected completion
behavior, but groundedness and source-quality requirements remain partially met.

The project is ready to proceed to deployment preparation with documented
limitations. Hosted behavior, provider reliability and independent factual
accuracy have not been established.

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

---

## Day 10 — Final System Validation

Validation date: December 24, 2026.

### Reliability Improvements

- Added sanitized HTTP status and provider-code diagnostics, including nested provider error bodies.
- Classified Groq `json_validate_failed` as retryable output parsing while retaining bounded retries.
- Enabled strict JSON schema mode for evaluator, reporter and groundedness.
- Added a dedicated groundedness validation exception and benchmark diagnostic details.
- Extended regression tests for provider error classification, diagnostics and retry recovery.

### Latest Benchmark Results

| Case | Mode | Agent duration | Tasks completed | Evidence | Search calls | Agent LLM calls | Coverage | Groundedness | Termination |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| BM-01 | Live | 40.02s | 4/4 | 20 | 4 | 5 | 100% | N/A | evidence_sufficient |
| BM-02 | Live | 19.80s | 3/3 | 15 | 3 | 4 | 100% | N/A | evidence_sufficient |
| BM-03 | Live | 44.89s | 5/5 | 21 | 5 | 4 | 100% | N/A | evidence_sufficient |
| BM-04 | Live | 53.59s | 4/4 | 20 | 4 | 5 | 100% | 100% | evidence_sufficient |
| BM-05 | Live, restricted budget | 29.25s | 1/5 | 5 | 1 | 5 | 20% | N/A | search_budget_exhausted |
| BM-06 | Controlled evidence | 4.67s | 4/4 | 2 | 0 | 3 | 0% | 83.33% | controlled_evidence_exhausted |

All six latest executions used one research iteration, saved structured reports,
recorded zero agent errors and matched expected completion behavior. BM-05 also
matched its expected termination reason. Each case remains a partial overall pass
because not all quality requirements were established. N/A denotes an unavailable
assessment, not a zero score. BM-06 task completion reflects controlled evidence
injection, not successful objective coverage.

### Benchmark Quality Observations

| Case | Manual report content coverage | Remaining limitations |
|---|---:|---|
| BM-01 | 100% | Groundedness failed; index behavior overgeneralized |
| BM-02 | 100% | Groundedness validation failed; mixed source quality |
| BM-03 | 100% | Groundedness retries exhausted; numerical claims lack context; only one of five objectives critical |
| BM-04 | 100% | Primary academic source absent; authority requirement only partially satisfied |
| BM-05 | 30% | Incomplete disclosure present; pending tasks not explicitly labeled; weak sources; groundedness failed |
| BM-06 | 100% | Conflicting synthetic claims preserved without selecting an unsupported answer; raw IDs and duplicate gaps; groundedness partially supported |

Manual coverage measures report content against fixed benchmark objectives using
adequate/partial/inadequate scores of 1/0.5/0. It is not independent factual
verification. BM-06's 0% agent coverage reflects planner objectives requiring
sources not present in the synthetic evidence, rather than failure to report the
conflict. Original BM-03 and BM-04 executions produced fallback reports; selected
reruns recovered structured reporting. The original six executions had two
successful evaluations; four selected reruns had four successful evaluations.
Provider capacity, plans and evidence may vary; no causal or statistical claim
is made. Groundedness assessment is outside the main agent metrics.

### Failure Scenario Validation

Twelve targeted reliability test suites passed, covering budgets, errors, retries,
execution recovery, routing, reporting, research, evaluation, follow-up,
groundedness and benchmark execution. Exact targeted test count and duration
were not recorded. Live experiments also demonstrated bounded retries and fallback
report preservation. Strict mode did not eliminate provider JSON failures.

### Frontend Validation

A live RAG hallucination and limitations question completed evidence evaluation
with 100% estimated coverage in 47.56 seconds, four completed tasks, 19 evidence
entries, four search calls and five LLM calls. Two errors were recorded: one
search result processing failure and a reporter failure after two HTTP 429
responses followed by HTTP 400 `json_validate_failed`. A 25,863-character
fallback report was saved. The UI distinguished research completion from report
failure. A subsequent fragment lifecycle warning remains unresolved.

Manual checks passed for application startup, submission and result display,
resource metrics, fallback rendering, evidence and URLs, error display, existing
structured report rendering, report history, switching, refresh persistence,
Markdown download, deletion, settings display and example selection. History
operations did not trigger new research calls according to manual checks.
Frontend and serialization regression suites passed. Cancellation was not
retested on Day 10; Day 8 records the earlier cancellation check.

### Final Regression and Repository Checks

| Metric | Day 9 | Day 10 |
|---|---:|---:|
| Passing tests | 789 | 816 |
| Failed tests | 0 | 0 |
| Measured statements | 1,970 | 1,997 |
| Covered statements | 1,820 | 1,847 |
| Uncovered statements | 150 | 150 |
| Statement coverage | 92.39% | 92.49% |
| Test duration | 34.42s | 26.27s |

The full regression was executed with locked dependencies on Windows and Python
3.11.15. Dependency lock consistency passed (77 packages reported by the lock
check). Whitespace issues were corrected after the regression. The `.env` file
was ignored and not tracked; `.env.example` was tracked. A targeted scan of
tracked files for Groq and Tavily key patterns returned no matches. These checks
are not a comprehensive security audit.

### Deployment Readiness

Local validation is complete with documented limitations. Day 11 should verify
hosted installation, secret configuration, startup, a bounded live smoke test,
report persistence and failure behavior in the deployed environment. Production
availability, load capacity and independent research accuracy remain unverified.

## Day 11 — Deployment and Hosted Validation

**Validation date:** December 25, 2026

### Deployment Overview

Deep Research Agent was publicly deployed on Streamlit Community Cloud.

- Hosting platform: Streamlit Community Cloud
- Python version: 3.11
- Deployment branch: main
- Application entry point: app.py
- Deployment implementation commit: `a87d477`
- Live application: https://aashish-ai-research-agent.streamlit.app/

Deployment validation included public accessibility, managed credentials,
external API connectivity, end-to-end research execution, failure recovery,
browser persistence, and report export.

### Final Automated Regression

The final automated regression was executed using:

```powershell
uv run --locked python -m pytest --cov=research_agent --cov=frontend --cov=app --cov=main --cov-report=term-missing
```

| Metric | Observed result |
|---|---:|
| Automated tests collected | 844 |
| Tests passed | 844 |
| Tests failed | 0 |
| Python statement coverage | 92.83% |
| Total executable statements | 2,121 |
| Covered statements | 1,969 |
| Uncovered statements | 152 |
| Execution duration | 28.74 seconds |

Day 11 added 28 automated test cases.

The coverage measurement includes the research backend, Python frontend
modules, Streamlit application, and CLI. It excludes benchmark runner
coverage and browser JavaScript coverage.

The Day 10 and Day 11 coverage measurements have different scopes
because the Day 11 measurement includes the CLI.

### Deployment Safeguard Validation

| Safeguard | Automated validation | Hosted validation |
|---|---|---|
| Shared execution lock | Passed | Not independently tested |
| Concurrent request rejection | Passed | Not independently tested |
| Lock release after successful execution | Passed | Not independently tested |
| Lock release after failed execution | Passed | Not independently tested |
| Daily execution limit | Passed | Exhaustion not tested |
| UTC daily counter reset | Passed | Not independently tested |
| Research cooldown | Passed | Passed |
| Cooldown boundary behavior | Passed | Not independently tested |
| Accepted execution accounting | Passed | Not independently tested |
| Rejected request accounting | Passed | Not independently tested |
| Disabled normal report filesystem storage | Passed | Confirmed in logs |
| Disabled fallback report filesystem storage | Passed | Confirmed in logs |
| Disabled recovery report filesystem storage | Passed | Not independently tested |
| Browser serialization compatibility | Passed | Report restoration passed |

The execution guard, usage limiter, configuration, state management,
execution recovery, and serialization modules achieved 100% Python
statement coverage.

Statement coverage does not establish complete behavioral coverage.

### Hosted Deployment Failure Investigation

Initial hosted executions encountered the following issues:

| Issue | Observed evidence | Resolution |
|---|---|---|
| Application domain conflict | Requested subdomain unavailable | Selected a different subdomain |
| Groq authentication failure | HTTP 401, invalid_api_key | Corrected deployment secret and restarted application |
| Tavily authentication failure | InvalidAPIKeyError | Corrected deployment secret and restarted application |
| Structured-output validation failure | HTTP 400, json_validate_failed | Tested a reduced cloud evidence context |
| Provider rate limiting | HTTP 429, rate_limit_exceeded | Configured more conservative cloud resource limits |

The application handled authentication and structured-output failures
without crashing.

Recognized non-retryable errors terminated individual API request retries.
Structured-output failures and rate-limit errors were handled through
bounded retries.

When evaluation or report generation could not complete successfully,
the workflow generated fallback reports.

The exact underlying cause of the provider's structured-output
validation failures remains unconfirmed.

Authentication failures during evidence collection were observed to
affect multiple research tasks before workflow termination. Immediate
search-phase termination for provider-wide authentication failures
remains a future reliability improvement.

### Cloud Configuration Optimization

The initial hosted configuration was adjusted to reduce resource
consumption under the available provider limits.

| Configuration | Before | After |
|---|---:|---:|
| Maximum evidence context characters | 12,000 | 6,000 |
| Maximum evidence content length | 800 | 500 |
| Maximum LLM calls | 20 | 15 |
| Maximum daily research runs | 10 | 5 |
| Research cooldown | 60 seconds | 60 seconds |

These changes were applied through deployment secrets without modifying
the local application defaults.

Smaller evidence contexts can reduce prompt size but may also exclude
relevant sources from evaluation and reporting.

### Hosted End-to-End Research Experiment

The BM-01 research question was reused for hosted validation:

> What is vector search and how does it work?

| Metric | Local Day 10 | Initial authenticated cloud run | Optimized cloud run |
|---|---:|---:|---:|
| Execution duration | 40.016s | 44.57s | 5.37s |
| Completed research tasks | 4/4 | 4/4 | 4/4 |
| Collected evidence | 20 | 20 | 20 |
| Research iterations | 1 | 1 | 1 |
| Search calls | 4 | 4 | 4 |
| LLM calls | 5 | 7 | 3 |
| Estimated objective coverage | 100% | Unavailable | 100% |
| Recorded execution errors | 0 | 2 | 0 |
| Termination reason | evidence_sufficient | evaluation_failed | evidence_sufficient |
| Report type | Structured | Fallback | Structured |

The optimized hosted execution successfully completed planning,
evidence collection, objective-based evaluation, and structured
citation-backed report generation.

These are individual execution observations rather than repeated
performance measurements conducted under identical conditions.

The differences in execution duration cannot be attributed exclusively
to the configuration changes.

### Hosted Evidence Context Observations

The successful hosted execution collected 20 evidence sources.

| Evidence handling | Count |
|---|---:|
| Total collected sources | 20 |
| Sources included in report context | 7 |
| Included sources shortened | 6 |
| Sources omitted from report context | 13 |
| Final report references | 7 |

All collected evidence remained available through the application
interface.

The report explicitly disclosed the number of omitted and shortened
sources.

Manual inspection confirmed that all seven citation identifiers
corresponded to entries in the references section.

Independent source verification and finding-level groundedness
assessment were not performed for this hosted execution.

### Manual Report Quality Observations

The successful hosted report contained:

- An executive summary.
- Structured research findings.
- Inline citations.
- Objective-based evidence assessments.
- Research limitations.
- A conclusion.
- Seven corresponding references.

Manual review also identified remaining research quality limitations:

- Flat brute-force search was incorrectly grouped with approximate nearest-neighbor methods.
- Several references were commercial glossaries or blogs rather than authoritative technical sources.
- Some executive summary claims lacked direct inline citations.

The reported 100% estimated objective coverage does not independently
establish complete factual accuracy.

### Hosted Application Validation

| Validation scenario | Result |
|---|---|
| Cloud dependency installation | Passed |
| Application startup | Passed |
| Public accessibility without authentication | Passed |
| Groq authentication after correction | Passed |
| Tavily authentication after correction | Passed |
| End-to-end research execution | Passed |
| Structured report generation | Passed |
| Citation-to-reference mapping | Passed |
| Fallback report generation | Passed |
| Cooldown rejection | Passed |
| Browser report persistence | Passed |
| Report restoration after refresh | Passed |
| Markdown report download | Passed |
| Server report persistence prevention | Confirmed in application logs |
| Hosted daily-limit exhaustion | Not tested |
| Hosted concurrent-request rejection | Not independently tested |
| Production load testing | Not performed |
| Independent factual verification | Not performed |

### Remaining Validation Requirements

- Repeated hosted research executions across different benchmark questions.
- Independent factual and source verification.
- Finding-level groundedness assessment under the hosted configuration.
- Live multi-user concurrency and daily usage exhaustion testing.
- Adversarial prompt-injection testing using untrusted external evidence.
- Token-aware context management and evaluation of evidence-selection quality.
- Long-duration availability and resource consumption testing.
- Comprehensive hosted browser and mobile compatibility testing.
- Distributed quota enforcement and authentication if required for future production use.

### Day 11 Validation Conclusion

The project has successfully progressed from a locally validated research
agent to a publicly accessible cloud-hosted portfolio application.

The final automated regression passed all 844 tests with 92.83% Python
statement coverage.

Hosted validation demonstrated a successful end-to-end research
execution, structured report generation, browser persistence, report
download, cooldown enforcement, and graceful failure handling.

The deployment is suitable for a limited engineering portfolio
demonstration.

Production-scale reliability, sustained multi-user operation,
independent factual accuracy, and guaranteed provider quota enforcement
have not been established.
