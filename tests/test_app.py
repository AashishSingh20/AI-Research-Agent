from pathlib import Path
import pytest
from threading import Lock

from streamlit.testing.v1 import AppTest
from unittest.mock import Mock

from research_agent.config import Settings
from research_agent.state import initialize_state

from research_agent.models import (
    Evidence,
    EvaluationResult,
    ReportFinding,
    ResearchReport,
)

from frontend.usage_limiter import UsageLimiter

# Locate the Streamlit application.
APP_PATH = Path(__file__).resolve().parents[1] / "app.py"

APP_TEST_TIMEOUT = 15

@pytest.fixture(autouse=True)
def mock_frontend_settings(monkeypatch):
    """Use isolated API configuration during frontend tests."""

    settings = Settings(
        _env_file=None,
        groq_api_key="test-groq-key",
        tavily_api_key="test-tavily-key",
    )

    monkeypatch.setattr(
        "research_agent.config.get_settings",
        lambda: settings,
    )

    monkeypatch.setattr(
        "research_agent.utils.metrics.get_settings",
        lambda: settings,
    )

@pytest.fixture(autouse=True)
def mock_frontend_usage_limiter(monkeypatch):
    """Provide an isolated usage limiter for each frontend test."""

    limiter = UsageLimiter()

    monkeypatch.setattr(
        "frontend.usage_limiter.get_usage_limiter",
        lambda: limiter,
    )

    return limiter

@pytest.fixture(autouse=True)
def mock_browser_report_storage(monkeypatch):
    """Simulate browser report storage during frontend tests."""

    records = {}

    def mock_render_report_storage(request):
        if request is None:
            return None

        action = request["action"]

        if action == "load":
            result = list(records.values())[::-1]

        elif action == "save":
            record = request["record"]
            report_id = record["report_id"]

            records[report_id] = record
            result = report_id

        elif action == "delete":
            report_id = request["report_id"]

            records.pop(report_id, None)
            result = report_id

        else:
            raise ValueError(f"Unexpected storage action: {action}")

        return {
            "request_id": request["request_id"],
            "action": action,
            "success": True,
            "result": result,
        }

    monkeypatch.setattr(
        "frontend.report_storage.render_report_storage",
        mock_render_report_storage,
    )

def test_app_loads_without_exceptions():
    """Verify that the Streamlit application loads successfully."""

    app = AppTest.from_file(
        str(APP_PATH),
        default_timeout=APP_TEST_TIMEOUT,
    )

    app.run()

    assert len(app.exception) == 0



def test_empty_research_question_is_rejected():
    """Verify that an empty question does not trigger research."""

    app = AppTest.from_file(str(APP_PATH), default_timeout=APP_TEST_TIMEOUT)
    app.run()

    # Locate the research submission button.
    submit_button = next(
        button
        for button in app.button
        if button.label == "Start Research"
    )

    # Submit the form without entering a question.
    submit_button.click().run()

    # Verify that the validation warning is displayed.
    assert any(
        warning.value == "Please enter a research question."
        for warning in app.warning
    )

    # Verify that research was not scheduled.
    assert app.session_state["pending_research_question"] is None

    # Verify that research is not running.
    assert app.session_state["is_research_running"] is False

    # Verify that no research result was produced.
    assert app.session_state["research_result"] is None

    assert len(app.exception) == 0


def test_example_prompt_populates_research_question():
    """Verify that an example button populates the research input."""

    app = AppTest.from_file(str(APP_PATH), default_timeout=APP_TEST_TIMEOUT)
    app.run()

    # Locate the Edge AI example button.
    example_button = next(
        button
        for button in app.button
        if button.label == "Edge AI"
    )

    # Simulate clicking the example button.
    example_button.click().run()

    expected_question = (
        "What are the latest advances in edge AI "
        "for IoT and their real-world applications?"
    )

    # Verify the visible input value.
    assert app.text_area(key="research_question").value == expected_question

    # Verify the stored session value.
    assert app.session_state["research_question"] == expected_question

    # Verify that research was not automatically started.
    assert app.session_state["pending_research_question"] is None
    assert app.session_state["is_research_running"] is False
    assert app.session_state["research_result"] is None

    assert len(app.exception) == 0


def test_research_executes_once_across_reruns(
    monkeypatch,
    mock_frontend_usage_limiter,
):
    """Verify that a submitted question executes research only once."""

    question = "What is Edge AI?"

    # Simulate a fixed monotonic clock.
    mock_clock = Mock(return_value=100.0)

    monkeypatch.setattr(
        "frontend.usage_limiter.monotonic",
        mock_clock,
    )

    limiter = mock_frontend_usage_limiter

    # Create an isolated execution lock.
    execution_lock = Lock()

    monkeypatch.setattr(
        "frontend.execution_guard.get_execution_lock",
        lambda: execution_lock,
    )

    # Create test configuration without real API credentials.
    settings = Settings(
        _env_file=None,
        groq_api_key="test-groq-key",
        tavily_api_key="test-tavily-key",
        max_daily_research_runs=2,
        research_cooldown_seconds=60,
    )

    # Create a simulated backend result.
    result = initialize_state(
        question,
        persist_report=False,
    )
    result["final_report"] = "# Test Research Report"
    result["termination_reason"] = "search_budget_exhausted"

    # Replace the real backend with a mock.
    mock_execute = Mock(return_value=result)

    monkeypatch.setattr(
        "research_agent.config.get_settings",
        lambda: settings,
    )

    monkeypatch.setattr(
        "research_agent.execution.execute_research",
        mock_execute,
    )

    # Start the test application.
    app = AppTest.from_file(str(APP_PATH), default_timeout=APP_TEST_TIMEOUT)
    app.run()

    # Enter a valid research question.
    app.text_area(key="research_question").set_value(question)

    submit_button = next(
        button
        for button in app.button
        if button.label == "Start Research"
    )

    submit_button.click().run()

    # Verify that the backend executed exactly once.
    mock_execute.assert_called_once()

    # Verify that Streamlit disables filesystem persistence.
    submitted_state = mock_execute.call_args.args[0]

    assert submitted_state["persist_report"] is False

    # Verify that successful research releases the execution lock.
    assert execution_lock.locked() is False

    # Verify that the result was preserved.
    assert app.session_state["research_result"] == result
    assert app.session_state["research_metrics"] is not None

    # Verify that execution state was reset.
    assert app.session_state["is_research_running"] is False
    assert app.session_state["pending_research_question"] is None

    # Simulate another application rerun.
    app.run()

    # Verify that research was not executed again.
    mock_execute.assert_called_once()

    assert len(app.exception) == 0


def test_research_error_persists_after_rerun(
    monkeypatch,
    mock_frontend_usage_limiter,
):
    """Verify that execution errors survive application reruns."""

    # Simulate a fixed monotonic clock.
    mock_clock = Mock(return_value=100.0)

    monkeypatch.setattr(
        "frontend.usage_limiter.monotonic",
        mock_clock,
    )

    limiter = mock_frontend_usage_limiter

    # Create an isolated execution lock.
    execution_lock = Lock()

    monkeypatch.setattr(
        "frontend.execution_guard.get_execution_lock",
        lambda: execution_lock,
    )

    settings = Settings(
        _env_file=None,
        groq_api_key="test-groq-key",
        tavily_api_key="test-tavily-key",
        max_daily_research_runs=2,
        research_cooldown_seconds=60,
    )

    # Simulate an unexpected backend failure.
    mock_execute = Mock(
        side_effect=RuntimeError("Sensitive internal error details")
    )

    monkeypatch.setattr(
        "research_agent.config.get_settings",
        lambda: settings,
    )

    monkeypatch.setattr(
        "research_agent.execution.execute_research",
        mock_execute,
    )

    app = AppTest.from_file(str(APP_PATH), default_timeout=APP_TEST_TIMEOUT)
    app.run()

    app.text_area(key="research_question").set_value(
        "What is Edge AI?"
    )

    submit_button = next(
        button
        for button in app.button
        if button.label == "Start Research"
    )

    submit_button.click().run()

    # Verify that failed research releases the execution lock.
    assert execution_lock.locked() is False

    expected_error = (
        "An unexpected error occurred during research. "
        "Please check the application logs and try again."
    )

    # Verify that the safe error message was preserved.
    assert app.session_state["research_error"] == expected_error

    assert any(
        error.value == expected_error
        for error in app.error
    )

    # Verify that sensitive details are not exposed.
    assert all(
        "Sensitive internal error details" not in error.value
        for error in app.error
    )

    # Verify that execution state was reset.
    assert app.session_state["is_research_running"] is False
    assert app.session_state["pending_research_question"] is None
    assert app.session_state["research_result"] is None

    # Verify that the submission button is enabled again.
    submit_button = next(
        button
        for button in app.button
        if button.label == "Start Research"
    )

    assert submit_button.disabled is False

    # Verify that another rerun preserves the error.
    app.run()

    assert any(
        error.value == expected_error
        for error in app.error
    )

    mock_execute.assert_called_once()

    # Verify that failed research activated cooldown.
    assert limiter.try_reserve(2, 60) == (
        "The application is in a research cooldown period. "
        "Please try again in 60 seconds."
    )

    # Simulate cooldown expiry.
    mock_clock.return_value = 160.0

    # Verify that failed research consumed one daily execution.
    assert limiter.try_reserve(2, 60) is None

    # Verify that the daily allowance is now exhausted.
    assert limiter.try_reserve(2, 60) == (
        "The daily research limit has been reached. "
        "Please try again after 00:00 UTC."
    )

    assert len(app.exception) == 0


def test_submit_button_disabled_while_research_running():
    """Verify that research cannot be submitted while running."""

    app = AppTest.from_file(str(APP_PATH), default_timeout=APP_TEST_TIMEOUT)
    app.run()

    # Simulate an active research execution.
    app.session_state["is_research_running"] = True

    app.run()

    # Locate the submission button.
    submit_button = next(
        button
        for button in app.button
        if button.label == "Start Research"
    )

    # Verify that the button is disabled.
    assert submit_button.disabled is True

    # Simulate research completion.
    app.session_state["is_research_running"] = False

    app.run()

    # Retrieve the updated submission button.
    submit_button = next(
        button
        for button in app.button
        if button.label == "Start Research"
    )

    # Verify that the button is enabled again.
    assert submit_button.disabled is False

    assert len(app.exception) == 0


def test_incomplete_research_displays_fallback_status():
    """Verify that incomplete research and fallback status are displayed."""

    question = "What is Edge AI?"

    # Create a simulated incomplete research result.
    result = initialize_state(question)

    result["termination_reason"] = "search_budget_exhausted"
    result["final_report"] = "# Partial Research Report"
    result["structured_report"] = None

    app = AppTest.from_file(str(APP_PATH), default_timeout=APP_TEST_TIMEOUT)
    app.run()

    # Store the simulated research result.
    app.session_state["research_result"] = result

    app.run()

    # Verify the incomplete research warning.
    assert any(
        "Research incomplete" in warning.value
        for warning in app.warning
    )

    # Verify the fallback report warning.
    assert any(
        "Fallback report" in warning.value
        for warning in app.warning
    )

    # Verify the termination reason.
    assert any(
        caption.value == "Termination reason: Search budget exhausted"
        for caption in app.caption
    )

    # Verify that the partial report remains visible.
    assert any(
        "# Partial Research Report" in markdown.value
        for markdown in app.markdown
    )

    assert len(app.exception) == 0


def test_complete_research_displays_success_status():
    """Verify that complete research and structured report statuses appear."""

    question = "What is Edge AI?"

    # Create valid simulated evidence.
    evidence = Evidence(
        source_id="source-1",
        title="Edge AI Overview",
        url="https://example.com/edge-ai",
        content="Edge AI processes data close to its source.",
        search_query=question,
    )

    # Create a successful evaluation.
    evaluation = EvaluationResult(
        is_sufficient=True,
        coverage_score=1.0,
        missing_information=[],
        critical_missing_information=[],
        conflicting_information=[],
        suggested_queries=[],
        reasoning="The supplied evidence answers the research question.",
    )

    # Create a valid structured report.
    report = ResearchReport(
        title="Understanding Edge AI",
        executive_summary="Edge AI enables local data processing.",
        findings=[
            ReportFinding(
                heading="Local Processing",
                content="Edge AI processes data close to its source.",
                source_ids=["source-1"],
            )
        ],
        limitations=[],
        conclusion="Edge AI supports local data processing.",
    )

    # Create a simulated completed research result.
    result = initialize_state(question)

    result["evidence"] = [evidence]
    result["evaluation"] = evaluation
    result["structured_report"] = report
    result["report_evidence"] = [evidence]
    result["termination_reason"] = "evidence_sufficient"
    result["final_report"] = "# Understanding Edge AI"

    # Start the test application.
    app = AppTest.from_file(str(APP_PATH), default_timeout=APP_TEST_TIMEOUT)
    app.run()

    # Store the completed research result.
    app.session_state["research_result"] = result

    app.run()

    # Verify research completion status.
    assert any(
        "Research complete" in message.value
        for message in app.success
    )

    # Verify structured report status.
    assert any(
        "Structured research report generated" in message.value
        for message in app.success
    )

    # Verify the termination reason.
    assert any(
        caption.value == "Termination reason: Evidence sufficient"
        for caption in app.caption
    )

    # Verify that no incomplete or fallback warning appears.
    assert not any(
        "Research incomplete" in warning.value
        or "Fallback report" in warning.value
        for warning in app.warning
    )

    # Verify report visibility.
    assert any(
        "# Understanding Edge AI" in markdown.value
        for markdown in app.markdown
    )

    assert len(app.exception) == 0


def test_research_result_displays_report_and_evidence_tabs():
    """Verify that research results contain report and evidence tabs."""

    question = "What is Edge AI?"

    evidence = Evidence(
        source_id="source-1",
        title="Edge AI Overview",
        url="https://example.com/edge-ai",
        content="Edge AI processes data close to its source.",
        search_query=question,
    )

    # Create a simulated research result.
    result = initialize_state(question)
    result["evidence"] = [evidence]
    result["final_report"] = "# Edge AI Research Report"

    app = AppTest.from_file(str(APP_PATH), default_timeout=APP_TEST_TIMEOUT)
    app.run()

    # Store the research result.
    app.session_state["research_result"] = result

    app.run()

    # Verify that both tabs exist.
    tab_labels = [tab.label for tab in app.tabs]

    assert "Research Report" in tab_labels
    assert "Collected Evidence (1)" in tab_labels

    # Verify that the report is displayed.
    assert any(
        "# Edge AI Research Report" in markdown.value
        for markdown in app.markdown
    )

    # Verify that the evidence card exists.
    assert any(
        expander.label == "1. Edge AI Overview"
        for expander in app.expander
    )

    assert len(app.exception) == 0


def test_evidence_quality_scores_are_displayed_correctly():
    """Verify percentage formatting and missing evidence scores."""

    question = "What is Edge AI?"

    evidence_items = [
        Evidence(
            source_id="source-1",
            title="Scored Source",
            url="https://example.com/scored",
            content="Sample research evidence.",
            search_query=question,
            relevance_score=0.95,
            credibility_score=0.80,
        ),
        Evidence(
            source_id="source-2",
            title="Unscored Source",
            url="https://example.com/unscored",
            content="Sample research evidence.",
            search_query=question,
        ),
        Evidence(
            source_id="source-3",
            title="Zero Score Source",
            url="https://example.com/zero",
            content="Sample research evidence.",
            search_query=question,
            relevance_score=0.0,
            credibility_score=0.0,
        ),
    ]

    result = initialize_state(question)
    result["evidence"] = evidence_items
    result["final_report"] = "# Test Research Report"

    app = AppTest.from_file(str(APP_PATH), default_timeout=APP_TEST_TIMEOUT)
    app.run()

    app.session_state["research_result"] = result

    app.run()

    # Collect displayed relevance scores.
    relevance_values = [
        metric.value
        for metric in app.metric
        if metric.label == "Estimated relevance"
    ]

    # Collect displayed credibility scores.
    credibility_values = [
        metric.value
        for metric in app.metric
        if metric.label == "Estimated credibility"
    ]

    # Verify normal, missing, and zero scores.
    assert relevance_values == ["95%", "N/A", "0%"]
    assert credibility_values == ["80%", "N/A", "0%"]

    assert len(app.exception) == 0


def test_evidence_citation_classification():
    """Verify that evidence is classified by its report usage."""

    from research_agent.models import ResearchReport, ReportFinding

    question = "What is Edge AI?"

    evidence_items = [
        Evidence(
            source_id=f"source-{index}",
            title=f"Source {index}",
            url=f"https://example.com/source-{index}",
            content="Sample research evidence.",
            search_query=question,
        )
        for index in range(1, 4)
    ]

    result = initialize_state(question)

    result["evidence"] = evidence_items

    # Only the first two sources were supplied to the reporter.
    result["report_evidence"] = evidence_items[:2]

    result["final_report"] = "# Edge AI Research Report"

    # Only the first source was explicitly cited.
    result["structured_report"] = ResearchReport(
        title="Edge AI Research Report",
        executive_summary="An overview of Edge AI.",
        findings=[
            ReportFinding(
                heading="Local Processing",
                content="Edge AI processes data locally.",
                source_ids=["source-1"],
            )
        ],
        limitations=[],
        conclusion="Edge AI supports local intelligence.",
    )

    app = AppTest.from_file(str(APP_PATH), default_timeout=APP_TEST_TIMEOUT)
    app.run()

    app.session_state["research_result"] = result

    app.run()

    expected_classifications = [
        "Cited in final report findings",
        "Included in report context but not cited",
        "Not included in report generation context",
    ]

    # Verify the classification inside each evidence card.
    for index, expected in enumerate(expected_classifications):

        expander = app.expander[index]

        captions = [
            caption.value
            for caption in expander.caption
        ]

        assert expected in captions

    assert len(app.exception) == 0


def test_empty_evidence_displays_information_message():
    """Verify that the frontend handles missing evidence safely."""

    question = "What is Edge AI?"

    result = initialize_state(question)

    result["final_report"] = "# Incomplete Research Report"
    result["termination_reason"] = "search_budget_exhausted"

    app = AppTest.from_file(str(APP_PATH), default_timeout=APP_TEST_TIMEOUT)
    app.run()

    app.session_state["research_result"] = result

    app.run()

    # Verify the evidence tab shows zero sources.
    assert any(
        tab.label == "Collected Evidence (0)"
        for tab in app.tabs
    )

    # Verify that the user receives an informative message.
    assert any(
        message.value == "No research evidence was collected."
        for message in app.info
    )

    # Verify that no evidence cards are created.
    assert len(app.expander) == 0

    # Verify that the application does not crash.
    assert len(app.exception) == 0


def test_report_download_button_visibility():
    """Verify that downloads are available only when a report exists."""

    question = "What is Edge AI?"

    result = initialize_state(question)

    app = AppTest.from_file(str(APP_PATH), default_timeout=APP_TEST_TIMEOUT)
    app.run()

    # Store a result without a report.
    app.session_state["research_result"] = result
    app.run()

    # No report means no download button.
    assert len(app.get("download_button")) == 0

    # Add a generated report.
    result["final_report"] = "# Edge AI Research Report"

    app.session_state["research_result"] = result
    app.run()

    # Verify that the download button now exists.
    download_buttons = app.get("download_button")

    assert len(download_buttons) == 1

    assert download_buttons[0].proto.label == "Download Report"

    assert len(app.exception) == 0


def test_execution_metrics_display_correct_values():
    """Verify that stored execution metrics are displayed correctly."""

    from research_agent.models import ExecutionMetrics

    result = initialize_state("What is Edge AI?")
    result["final_report"] = "# Edge AI Research Report"

    metrics = ExecutionMetrics(
        duration_seconds=24.37,
        total_tasks=4,
        completed_tasks=3,
        failed_tasks=1,
        pending_tasks=0,
        evidence_count=20,
        iteration_count=2,
        llm_call_count=5,
        search_call_count=4,
        time_budget_used_percent=8.12,
        iteration_budget_used_percent=66.67,
        llm_budget_used_percent=25.0,
        search_budget_used_percent=26.67,
        coverage_score=0.95,
        termination_reason="evidence_sufficient",
        error_count=1,
        report_generated=True,
        report_saved=False,
    )

    app = AppTest.from_file(str(APP_PATH), default_timeout=APP_TEST_TIMEOUT)
    app.run()

    app.session_state["research_result"] = result
    app.session_state["research_metrics"] = metrics

    app.run()

    # Map metric labels to their displayed values.
    displayed_metrics = {
        metric.label: metric.value
        for metric in app.metric
    }

    expected_metrics = {
        "Execution time": "24.37s",
        "Evidence collected": "20",
        "Estimated coverage": "95%",
        "Research iterations": "2",
        "Search calls": "4",
        "LLM calls": "5",
        "Completed tasks": "3/4",
        "Recorded errors": "1",
    }

    for label, expected_value in expected_metrics.items():
        assert displayed_metrics[label] == expected_value

    assert len(app.exception) == 0


def test_execution_metrics_handles_missing_and_zero_coverage():
    """Verify that missing coverage is distinguished from zero coverage."""

    from research_agent.utils.metrics import calculate_execution_metrics

    result = initialize_state("What is Edge AI?")
    result["final_report"] = "# Research Report"

    metrics = calculate_execution_metrics(result)

    app = AppTest.from_file(str(APP_PATH), default_timeout=APP_TEST_TIMEOUT)
    app.run()

    app.session_state["research_result"] = result
    app.session_state["research_metrics"] = metrics

    app.run()

    # Verify unavailable coverage.
    displayed_metrics = {
        metric.label: metric.value
        for metric in app.metric
    }

    assert displayed_metrics["Estimated coverage"] == "N/A"

    # Simulate a valid evaluation with zero coverage.
    metrics = metrics.model_copy(
        update={"coverage_score": 0.0}
    )

    app.session_state["research_metrics"] = metrics

    app.run()

    # Verify that zero coverage is displayed correctly.
    displayed_metrics = {
        metric.label: metric.value
        for metric in app.metric
    }

    assert displayed_metrics["Estimated coverage"] == "0%"

    assert len(app.exception) == 0


def test_resource_budget_progress_handles_overruns():
    """Verify that budget overruns do not crash the frontend."""

    from research_agent.utils.metrics import calculate_execution_metrics

    result = initialize_state("What is Edge AI?")
    result["final_report"] = "# Research Report"

    metrics = calculate_execution_metrics(result)

    # Simulate different resource consumption scenarios.
    metrics = metrics.model_copy(
        update={
            "search_budget_used_percent": 50.0,
            "llm_budget_used_percent": 100.0,
            "iteration_budget_used_percent": 0.0,
            "time_budget_used_percent": 110.0,
        }
    )

    app = AppTest.from_file(str(APP_PATH), default_timeout=APP_TEST_TIMEOUT)
    app.run()

    app.session_state["research_result"] = result
    app.session_state["research_metrics"] = metrics

    app.run()

    progress_bars = app.get("progress")

    # Four progress bars in the sidebar and four in the dashboard.
    assert len(progress_bars) == 8

    # Streamlit stores progress values as integers from 0 to 100.
    progress_values = [
        progress.proto.value
        for progress in progress_bars
    ]

    # Verify normal, empty, full, and clamped progress values.
    assert progress_values.count(50) == 2
    assert progress_values.count(0) == 2
    assert progress_values.count(100) == 4

    # Verify that the actual overrun remains visible.
    assert any(
        "110.0%" in progress.proto.text
        for progress in progress_bars
    )

    # Verify that an overrun warning is displayed.
    assert any(
        "exceeded its configured budget" in warning.value
        for warning in app.warning
    )

    assert len(app.exception) == 0


def test_execution_metrics_remain_stable_across_reruns():
    """Verify that stored execution metrics are not recalculated."""

    from unittest.mock import patch
    from research_agent.utils.metrics import calculate_execution_metrics

    result = initialize_state("What is Edge AI?")
    result["final_report"] = "# Research Report"

    metrics = calculate_execution_metrics(result)

    metrics = metrics.model_copy(
        update={"duration_seconds": 18.91}
    )

    app = AppTest.from_file(str(APP_PATH), default_timeout=APP_TEST_TIMEOUT)
    app.run()

    app.session_state["research_result"] = result
    app.session_state["research_metrics"] = metrics

    with patch(
        "research_agent.utils.metrics.calculate_execution_metrics"
    ) as mock_calculate:

        # Simulate multiple Streamlit reruns.
        for _ in range(3):
            app.run()

            displayed_metrics = {
                metric.label: metric.value
                for metric in app.metric
            }

            assert displayed_metrics["Execution time"] == "18.91s"

            assert len(app.exception) == 0

        # Rendering must not recalculate execution metrics.
        mock_calculate.assert_not_called()


def test_sidebar_execution_status_transitions():
    """Verify idle, running, and failed execution states."""

    app = AppTest.from_file(str(APP_PATH), default_timeout=APP_TEST_TIMEOUT)
    app.run()

    # Verify the initial idle state.
    assert any(
        caption.value == "Research engine idle"
        for caption in app.sidebar.caption
    )

    # Simulate a running research execution.
    app.session_state["is_research_running"] = True

    app.run()

    assert any(
        message.value == "Research running"
        for message in app.sidebar.info
    )

    assert not any(
        caption.value == "Research engine idle"
        for caption in app.sidebar.caption
    )

    # Simulate a failed research execution.
    app.session_state["is_research_running"] = False
    app.session_state["research_error"] = "Simulated execution failure."

    app.run()

    assert any(
        message.value == "Last research attempt failed"
        for message in app.sidebar.error
    )

    assert not any(
        message.value == "Research running"
        for message in app.sidebar.info
    )

    assert len(app.exception) == 0


def test_sidebar_handles_missing_tavily_configuration():
    """Verify that missing Tavily configuration is reported safely."""

    from unittest.mock import patch
    from research_agent.config import Settings

    settings = Settings(
        _env_file=None,
        groq_api_key="test-groq-key",
        tavily_api_key=None,
    )

    with patch(
        "research_agent.config.get_settings",
        return_value=settings,
    ):
        app = AppTest.from_file(str(APP_PATH), default_timeout=APP_TEST_TIMEOUT)
        app.run()

        # Verify that the configuration warning is displayed.
        assert any(
            warning.value == "Tavily configuration required"
            for warning in app.sidebar.warning
        )

        # Verify that configuration is not incorrectly marked available.
        assert not any(
            message.value == "API configuration available"
            for message in app.sidebar.success
        )

        assert len(app.exception) == 0


def test_sidebar_navigation_options():
    """Verify that all workspace navigation options are available."""

    app = AppTest.from_file(str(APP_PATH), default_timeout=APP_TEST_TIMEOUT)
    app.run()

    navigation = app.radio(key="active_page")

    expected_pages = [
        "Research",
        "Reports",
        "Examples",
        "Settings",
        "About",
    ]

    assert len(navigation.options) == 5

    for option, page in zip(
        navigation.options,
        expected_pages,
    ):
        assert option.endswith(page)

    assert navigation.value == "Research"

    assert len(app.exception) == 0


def test_workspace_page_routing(monkeypatch):
    """Verify that selecting a page displays its content."""

    settings = Settings(
        _env_file=None,
        groq_api_key="test-groq-key",
        tavily_api_key="test-tavily-key",
    )

    monkeypatch.setattr(
        "research_agent.config.get_settings",
        lambda: settings,
    )

    app = AppTest.from_file(str(APP_PATH), default_timeout=APP_TEST_TIMEOUT)
    app.run()

    expected_titles = {
        "Reports": "Research Reports",
        "Examples": "Research Examples",
        "Settings": "Settings",
        "About": "About",
    }

    for page, expected_title in expected_titles.items():

        app.radio(key="active_page").set_value(page).run()

        assert app.session_state["active_page"] == page

        assert any(
            title.value.endswith(expected_title)
            for title in app.title
        )

        assert len(app.exception) == 0

    # Verify navigation back to the Research page.
    app.radio(key="active_page").set_value("Research").run()

    assert app.session_state["active_page"] == "Research"

    assert app.text_area(key="research_question") is not None

    assert len(app.exception) == 0


def test_reports_page_empty_state():
    """Verify the Reports page before any research execution."""

    app = AppTest.from_file(str(APP_PATH), default_timeout=APP_TEST_TIMEOUT)
    app.run()

    app.radio(key="active_page").set_value("Reports").run()

    assert any(
        "No research reports yet" in item.value
        for item in app.markdown
    )

    assert app.button(key="reports_start_research") is not None

    assert app.session_state["research_result"] is None

    assert len(app.get("download_button")) == 0

    assert len(app.exception) == 0


def test_reports_page_start_research_navigation(monkeypatch):
    """Verify that the Reports button opens Research safely."""

    mock_execute = Mock()

    monkeypatch.setattr(
        "research_agent.execution.execute_research",
        mock_execute,
    )

    app = AppTest.from_file(str(APP_PATH), default_timeout=APP_TEST_TIMEOUT)
    app.run()

    app.radio(key="active_page").set_value("Reports").run()

    app.button(key="reports_start_research").click().run()

    assert app.session_state["active_page"] == "Research"

    assert app.text_area(key="research_question") is not None

    assert app.session_state["pending_research_question"] is None

    assert app.session_state["is_research_running"] is False

    assert app.session_state["research_result"] is None

    mock_execute.assert_not_called()

    assert len(app.exception) == 0


def test_examples_page_selects_question(monkeypatch):
    """Verify that selecting an example opens Research."""

    mock_execute = Mock()

    monkeypatch.setattr(
        "research_agent.execution.execute_research",
        mock_execute,
    )

    app = AppTest.from_file(str(APP_PATH), default_timeout=APP_TEST_TIMEOUT)
    app.run()

    app.radio(key="active_page").set_value("Examples").run()

    app.button(key="examples_page_0").click().run()

    expected_question = (
        "What are the latest advances in edge AI "
        "for IoT and their real-world applications?"
    )

    assert app.session_state["active_page"] == "Research"

    assert (
        app.text_area(key="research_question").value
        == expected_question
    )

    assert (
        app.session_state["research_question"]
        == expected_question
    )

    assert app.session_state["pending_research_question"] is None

    mock_execute.assert_not_called()

    assert len(app.exception) == 0


def test_research_question_persists_across_navigation():
    """Verify that a stored research question survives navigation."""

    question = "How does AI improve cybersecurity?"

    app = AppTest.from_file(str(APP_PATH), default_timeout=APP_TEST_TIMEOUT)
    app.run()

    app.text_area(
        key="research_question"
    ).set_value(question).run()

    for page in ["Reports", "Examples", "Settings", "About"]:

        app.radio(key="active_page").set_value(page).run()

        assert app.session_state["research_question"] == question

        assert len(app.exception) == 0

    app.radio(key="active_page").set_value("Research").run()

    assert app.text_area(key="research_question").value == question

    assert app.session_state["research_question"] == question

    assert app.session_state["research_result"] is None

    assert len(app.exception) == 0


def test_research_report_persists_across_navigation(monkeypatch):
    """Verify that research results survive page navigation."""

    question = "What is Edge AI?"

    settings = Settings(
        _env_file=None,
        groq_api_key="test-groq-key",
        tavily_api_key="test-tavily-key",
    )

    # Create a simulated research result.
    result = initialize_state(question)

    result["final_report"] = "# Test Research Report"
    result["termination_reason"] = "search_budget_exhausted"

    mock_execute = Mock(return_value=result)

    monkeypatch.setattr(
        "research_agent.config.get_settings",
        lambda: settings,
    )

    monkeypatch.setattr(
        "research_agent.execution.execute_research",
        mock_execute,
    )

    app = AppTest.from_file(str(APP_PATH), default_timeout=APP_TEST_TIMEOUT)
    app.run()

    # Submit a research question.
    app.text_area(
        key="research_question"
    ).set_value(question)

    app.button(key="start_research").click().run()

    mock_execute.assert_called_once()

    stored_metrics = app.session_state["research_metrics"]

    assert stored_metrics is not None

    # Navigate to other workspace pages.
    for page in ["Examples", "Settings", "About", "Reports"]:

        app.radio(key="active_page").set_value(page).run()

        assert app.session_state["research_result"] == result

        assert (
            app.session_state["research_metrics"]
            == stored_metrics
        )

        assert len(app.exception) == 0

    # Verify that the report is visible.
    assert any(
        item.value == "# Test Research Report"
        for item in app.markdown
    )

    assert len(app.get("download_button")) == 1

    # Return to Research.
    app.radio(key="active_page").set_value("Research").run()

    assert app.session_state["research_result"] == result

    assert app.session_state["research_metrics"] == stored_metrics

    # Navigation must not execute research again.
    mock_execute.assert_called_once()

    assert len(app.exception) == 0


def test_settings_page_displays_configuration(monkeypatch):
    """Verify that Settings displays actual configuration values."""

    settings = Settings(
        _env_file=None,
        groq_api_key="test-groq-key",
        tavily_api_key="test-tavily-key",
        groq_model="test-research-model",
        max_search_calls=12,
        max_llm_calls=25,
    )

    monkeypatch.setattr(
        "research_agent.config.get_settings",
        lambda: settings,
    )

    app = AppTest.from_file(str(APP_PATH), default_timeout=APP_TEST_TIMEOUT)
    app.run()

    app.radio(key="active_page").set_value("Settings").run()

    assert len(app.table) == 3

    engine_table = app.table[0].value
    limits_table = app.table[1].value

    engine_values = dict(
        zip(
            engine_table["Configuration"],
            engine_table["Value"],
        )
    )

    limit_values = dict(
        zip(
            limits_table["Configuration"],
            limits_table["Value"],
        )
    )

    assert engine_values["LLM model"] == "test-research-model"

    assert str(limit_values["Maximum search calls"]) == "12"

    assert str(limit_values["Maximum LLM calls"]) == "25"

    assert len(app.exception) == 0


def test_settings_page_does_not_display_api_keys(monkeypatch):
    """Verify that API credentials are not displayed."""

    groq_key = "private-test-groq-secret"
    tavily_key = "private-test-tavily-secret"

    settings = Settings(
        _env_file=None,
        groq_api_key=groq_key,
        tavily_api_key=tavily_key,
    )

    monkeypatch.setattr(
        "research_agent.config.get_settings",
        lambda: settings,
    )

    app = AppTest.from_file(str(APP_PATH), default_timeout=APP_TEST_TIMEOUT)
    app.run()

    app.radio(key="active_page").set_value("Settings").run()

    visible_content = "\n".join(
        str(element.value)
        for elements in [
            app.markdown,
            app.caption,
            app.title,
            app.success,
            app.warning,
            app.error,
            app.info,
            app.table,
        ]
        for element in elements
    )

    assert groq_key not in visible_content
    assert tavily_key not in visible_content

    assert any(
        item.value == "Groq API key configured"
        for item in app.success
    )

    assert any(
        item.value == "Tavily API key configured"
        for item in app.success
    )

    assert len(app.exception) == 0


def test_navigation_does_not_trigger_research(monkeypatch):
    """Verify that workspace navigation never starts research."""

    settings = Settings(
        _env_file=None,
        groq_api_key="test-groq-key",
        tavily_api_key="test-tavily-key",
    )

    mock_execute = Mock()

    monkeypatch.setattr(
        "research_agent.config.get_settings",
        lambda: settings,
    )

    monkeypatch.setattr(
        "research_agent.execution.execute_research",
        mock_execute,
    )

    app = AppTest.from_file(str(APP_PATH), default_timeout=APP_TEST_TIMEOUT)
    app.run()

    pages = [
        "Reports",
        "Examples",
        "Settings",
        "About",
        "Research",
    ]

    # Simulate repeated navigation.
    for _ in range(2):

        for page in pages:

            app.radio(key="active_page").set_value(page).run()

            assert app.session_state["active_page"] == page

            assert (
                app.session_state["pending_research_question"]
                is None
            )

            assert app.session_state["is_research_running"] is False

            assert app.session_state["research_result"] is None

            assert len(app.exception) == 0

    mock_execute.assert_not_called()

def test_concurrent_research_request_is_rejected(
    monkeypatch,
    mock_frontend_usage_limiter,
):
    """Verify that research is rejected when the shared lock is occupied."""

    # Create an isolated execution lock.
    execution_lock = Lock()

    monkeypatch.setattr(
        "frontend.execution_guard.get_execution_lock",
        lambda: execution_lock,
    )

    # Replace the backend to prevent real API calls.
    mock_execute = Mock()

    monkeypatch.setattr(
        "research_agent.execution.execute_research",
        mock_execute,
    )

    # Simulate another active research execution.
    assert execution_lock.acquire(blocking=False)

    try:
        app = AppTest.from_file(
            str(APP_PATH),
            default_timeout=APP_TEST_TIMEOUT,
        )
        app.run()

        app.text_area(key="research_question").set_value(
            "What is Edge AI?"
        )

        submit_button = next(
            button
            for button in app.button
            if button.label == "Start Research"
        )

        submit_button.click().run()

        expected_error = (
            "Another research execution is currently running. "
            "Please try again later."
        )

        # Verify that the backend was never executed.
        mock_execute.assert_not_called()

        # Verify that the busy message is displayed.
        assert app.session_state["research_error"] == expected_error

        assert any(
            error.value == expected_error
            for error in app.error
        )

        # Verify that session execution state was reset.
        assert app.session_state["is_research_running"] is False
        assert app.session_state["pending_research_question"] is None
        assert app.session_state["research_result"] is None

        # Verify that the rejected request did not release
        # the lock belonging to another execution.
        assert execution_lock.locked()

        # Verify that the rejected request did not consume
        # daily allowance or activate cooldown.
        limiter = mock_frontend_usage_limiter

        assert limiter.try_reserve(1, 60) is None

        # Verify that the single available allowance
        # has now been consumed by the manual reservation.
        assert limiter.try_reserve(1, 60) == (
            "The daily research limit has been reached. "
            "Please try again after 00:00 UTC."
        )

        assert len(app.exception) == 0

    finally:
        if execution_lock.locked():
            execution_lock.release()

def test_daily_research_limit_rejects_request(
    monkeypatch,
    mock_frontend_usage_limiter,
):
    """Verify that exhausted daily usage prevents research execution."""

    # Create an isolated execution lock.
    execution_lock = Lock()

    monkeypatch.setattr(
        "frontend.execution_guard.get_execution_lock",
        lambda: execution_lock,
    )

    # Replace the backend to prevent real API calls.
    mock_execute = Mock()

    monkeypatch.setattr(
        "research_agent.execution.execute_research",
        mock_execute,
    )

    # Exhaust the configured daily research allowance.
    from research_agent.config import get_settings

    settings = get_settings()

    limiter = mock_frontend_usage_limiter

    for _ in range(settings.max_daily_research_runs):
        assert limiter.try_reserve(
            max_daily_runs=settings.max_daily_research_runs,
            cooldown_seconds=0,
        ) is None

    # Initialize the application.
    app = AppTest.from_file(
        str(APP_PATH),
        default_timeout=APP_TEST_TIMEOUT,
    )

    app.run()

    # Submit a valid research question.
    app.text_area(key="research_question").set_value(
        "What is Edge AI?"
    )

    submit_button = next(
        button
        for button in app.button
        if button.label == "Start Research"
    )

    submit_button.click().run()

    expected_error = (
        "The daily research limit has been reached. "
        "Please try again after 00:00 UTC."
    )

    # Verify that the backend was never executed.
    mock_execute.assert_not_called()

    # Verify that the daily limit error is displayed.
    assert app.session_state["research_error"] == expected_error

    assert any(
        error.value == expected_error
        for error in app.error
    )

    # Verify that session execution state was reset.
    assert app.session_state["is_research_running"] is False
    assert app.session_state["pending_research_question"] is None
    assert app.session_state["research_result"] is None

    # Verify that the acquired execution lock was released.
    assert not execution_lock.locked()

    assert len(app.exception) == 0

def test_research_cooldown_rejects_request(
    monkeypatch,
    mock_frontend_usage_limiter,
):
    """Verify that an active cooldown prevents research execution."""

    # Create an isolated execution lock.
    execution_lock = Lock()

    monkeypatch.setattr(
        "frontend.execution_guard.get_execution_lock",
        lambda: execution_lock,
    )

    # Replace the backend to prevent real API calls.
    mock_execute = Mock()

    monkeypatch.setattr(
        "research_agent.execution.execute_research",
        mock_execute,
    )

    # Simulate a fixed monotonic clock.
    mock_clock = Mock(return_value=100.0)

    monkeypatch.setattr(
        "frontend.usage_limiter.monotonic",
        mock_clock,
    )

    # Configure deterministic usage limits for this test.
    from research_agent.config import get_settings

    settings = get_settings()
    settings.max_daily_research_runs = 10
    settings.research_cooldown_seconds = 60

    limiter = mock_frontend_usage_limiter

    # Simulate a completed research execution.
    assert limiter.try_reserve(10, 60) is None

    limiter.mark_completed()

    # Simulate 20 seconds after completion.
    mock_clock.return_value = 120.0

    # Initialize the application.
    app = AppTest.from_file(
        str(APP_PATH),
        default_timeout=APP_TEST_TIMEOUT,
    )

    app.run()

    # Submit a valid research question.
    app.text_area(key="research_question").set_value(
        "What is Edge AI?"
    )

    submit_button = next(
        button
        for button in app.button
        if button.label == "Start Research"
    )

    submit_button.click().run()

    expected_error = (
        "The application is in a research cooldown period. "
        "Please try again in 40 seconds."
    )

    # Verify that the backend was never executed.
    mock_execute.assert_not_called()

    # Verify that the cooldown error is displayed.
    assert app.session_state["research_error"] == expected_error

    assert any(
        error.value == expected_error
        for error in app.error
    )

    # Verify that session execution state was reset.
    assert app.session_state["is_research_running"] is False
    assert app.session_state["pending_research_question"] is None
    assert app.session_state["research_result"] is None

    # Verify that the execution lock was released.
    assert not execution_lock.locked()

    # Verify that the rejected request did not restart cooldown.
    mock_clock.return_value = 160.0

    assert limiter.try_reserve(10, 60) is None

    assert len(app.exception) == 0