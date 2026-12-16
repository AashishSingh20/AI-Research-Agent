import pytest

from research_agent.utils.metrics import calculate_budget_usage
from unittest.mock import patch

from research_agent.models import (
    Evidence,
    EvaluationResult,
    ExecutionMetrics,
    ResearchTask,
    TaskStatus,
)
from research_agent.state import initialize_state
from research_agent.utils.metrics import calculate_execution_metrics

@pytest.mark.parametrize(
    "used, limit, expected",
    [
        (0, 20, 0.0),
        (5, 20, 25.0),
        (10, 20, 50.0),
        (20, 20, 100.0),
        (25, 20, 125.0),
        (45.5, 300, 15.166666666666666),
    ],
)
def test_calculate_budget_usage(used, limit, expected):
    """Verify budget utilization under different conditions."""

    result = calculate_budget_usage(used, limit)

    assert result == pytest.approx(expected)


@pytest.mark.parametrize("limit", [0, -1, -20])
def test_invalid_budget_limit(limit):
    """Verify that invalid budget limits are rejected."""

    with pytest.raises(
        ValueError,
        match="Budget limit must be greater than zero.",
    ):
        calculate_budget_usage(5, limit)


def test_calculate_execution_metrics():
    """Verify metrics calculated from a completed research execution."""

    state = initialize_state("What is RAG?")

    # Create tasks with different execution statuses.
    state["research_tasks"] = [
        ResearchTask(
            query="RAG architecture",
            objective="Understand RAG architecture",
            status=TaskStatus.COMPLETED,
        ),
        ResearchTask(
            query="RAG applications",
            objective="Identify applications",
            status=TaskStatus.COMPLETED,
        ),
        ResearchTask(
            query="RAG limitations",
            objective="Identify limitations",
            status=TaskStatus.FAILED,
        ),
        ResearchTask(
            query="RAG performance",
            objective="Understand performance",
            status=TaskStatus.PENDING,
        ),
    ]

    # Simulate collected evidence.
    state["evidence"] = [
        Evidence(
            title="RAG Architecture",
            url="https://example.com/rag",
            content="RAG combines retrieval and generation.",
            search_query="RAG architecture",
            relevance_score=0.9,
        )
    ]

    # Simulate evaluation results.
    state["evaluation"] = EvaluationResult(
        is_sufficient=False,
        coverage_score=0.75,
        missing_information=["RAG limitations"],
        conflicting_information=[],
        suggested_queries=["RAG limitations"],
        reasoning="Additional evidence is required.",
    )

    # Simulate execution counters and final outcome.
    state["start_time"] = 1000.0
    state["iteration_count"] = 3
    state["llm_call_count"] = 5
    state["search_call_count"] = 6
    state["errors"] = ["Search request failed."]
    state["termination_reason"] = "iteration_limit_reached"
    state["final_report"] = "# Research Report"
    state["report_path"] = "reports/research_report.md"

    with (
        patch(
            "research_agent.utils.metrics.monotonic",
            return_value=1060.0,
        ),
        patch(
            "research_agent.utils.metrics.get_settings"
        ) as mock_settings,
    ):

        # Use fixed budget limits for predictable testing.
        settings = mock_settings.return_value

        settings.max_execution_time = 300
        settings.max_iterations = 3
        settings.max_llm_calls = 20
        settings.max_search_calls = 15

        metrics = calculate_execution_metrics(state)

    # Verify the returned model.
    assert isinstance(metrics, ExecutionMetrics)

    # Verify execution duration.
    assert metrics.duration_seconds == 60.0

    # Verify task statistics.
    assert metrics.total_tasks == 4
    assert metrics.completed_tasks == 2
    assert metrics.failed_tasks == 1
    assert metrics.pending_tasks == 1

    # Verify resource usage.
    assert metrics.evidence_count == 1
    assert metrics.iteration_count == 3
    assert metrics.llm_call_count == 5
    assert metrics.search_call_count == 6

    # Verify budget utilization.
    assert metrics.time_budget_used_percent == pytest.approx(20.0)
    assert metrics.iteration_budget_used_percent == pytest.approx(100.0)
    assert metrics.llm_budget_used_percent == pytest.approx(25.0)
    assert metrics.search_budget_used_percent == pytest.approx(40.0)

    # Verify evaluation and termination information.
    assert metrics.coverage_score == pytest.approx(0.75)
    assert metrics.termination_reason == "iteration_limit_reached"
    assert metrics.error_count == 1

    # Verify report status.
    assert metrics.report_generated is True
    assert metrics.report_saved is True


def test_metrics_for_failed_execution():
    """Verify metrics when research fails before collecting evidence."""

    state = initialize_state("What is RAG?")

    # Simulate an early execution failure.
    state["start_time"] = 1000.0
    state["termination_reason"] = "graph_execution_failed"
    state["errors"] = ["Graph execution failed: RuntimeError"]

    with (
        patch(
            "research_agent.utils.metrics.monotonic",
            return_value=1002.0,
        ),
        patch(
            "research_agent.utils.metrics.get_settings"
        ) as mock_settings,
    ):

        # Configure predictable budget limits.
        settings = mock_settings.return_value

        settings.max_execution_time = 300
        settings.max_iterations = 3
        settings.max_llm_calls = 20
        settings.max_search_calls = 15

        metrics = calculate_execution_metrics(state)

    # Verify execution duration.
    assert metrics.duration_seconds == 2.0

    # No research tasks were created.
    assert metrics.total_tasks == 0
    assert metrics.completed_tasks == 0
    assert metrics.failed_tasks == 0
    assert metrics.pending_tasks == 0

    # No evidence or API usage was recorded.
    assert metrics.evidence_count == 0
    assert metrics.iteration_count == 0
    assert metrics.llm_call_count == 0
    assert metrics.search_call_count == 0

    # Verify budget utilization.
    assert metrics.time_budget_used_percent == pytest.approx(
        (2 / 300) * 100
    )

    assert metrics.iteration_budget_used_percent == 0.0
    assert metrics.llm_budget_used_percent == 0.0
    assert metrics.search_budget_used_percent == 0.0

    # No evaluation was performed.
    assert metrics.coverage_score is None

    # Verify failure information.
    assert metrics.termination_reason == "graph_execution_failed"
    assert metrics.error_count == 1

    # No report was generated or saved.
    assert metrics.report_generated is False
    assert metrics.report_saved is False


def test_metrics_for_budget_overrun_and_storage_failure():
    """Verify metrics for exceeded budgets and report storage failure."""

    state = initialize_state("What is RAG?")

    # Simulate an execution that exceeded its time budget.
    state["start_time"] = 1000.0
    state["iteration_count"] = 3
    state["llm_call_count"] = 20
    state["search_call_count"] = 15

    state["termination_reason"] = "execution_time_exceeded"

    # Simulate successful report generation but failed storage.
    state["final_report"] = "# Partial Research Report"
    state["report_path"] = None

    state["errors"] = [
        "Report storage failed: PermissionError"
    ]

    with (
        patch(
            "research_agent.utils.metrics.monotonic",
            return_value=1315.0,
        ),
        patch(
            "research_agent.utils.metrics.get_settings"
        ) as mock_settings,
    ):

        settings = mock_settings.return_value

        settings.max_execution_time = 300
        settings.max_iterations = 3
        settings.max_llm_calls = 20
        settings.max_search_calls = 15

        metrics = calculate_execution_metrics(state)

    # Verify that the actual duration is preserved.
    assert metrics.duration_seconds == 315.0

    # Budget utilization must not be capped at 100%.
    assert metrics.time_budget_used_percent == pytest.approx(105.0)

    # Verify fully consumed resource budgets.
    assert metrics.iteration_budget_used_percent == 100.0
    assert metrics.llm_budget_used_percent == 100.0
    assert metrics.search_budget_used_percent == 100.0

    # Verify that report generation and storage are independent.
    assert metrics.report_generated is True
    assert metrics.report_saved is False

    # Verify termination and error information.
    assert metrics.termination_reason == "execution_time_exceeded"
    assert metrics.error_count == 1
    assert metrics.coverage_score is None
