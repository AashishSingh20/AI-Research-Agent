
from time import monotonic

from research_agent.config import get_settings
from research_agent.models import ExecutionMetrics, TaskStatus
from research_agent.state import ResearchState


def calculate_budget_usage(
    used: int | float,
    limit: int | float,
) -> float:
    """Calculate the percentage of a resource budget consumed."""

    if limit <= 0:
        raise ValueError("Budget limit must be greater than zero.")

    return (used / limit) * 100


def calculate_execution_metrics(
    state: ResearchState,
) -> ExecutionMetrics:
    """Calculate execution metrics from the available research state."""

    settings = get_settings()

    # Calculate the total elapsed execution time.
    duration_seconds = monotonic() - state["start_time"]

    tasks = state["research_tasks"]

    # Count tasks based on their execution status.
    completed_tasks = sum(
        1 for task in tasks
        if task.status == TaskStatus.COMPLETED
    )

    failed_tasks = sum(
        1 for task in tasks
        if task.status == TaskStatus.FAILED
    )

    pending_tasks = sum(
        1 for task in tasks
        if task.status == TaskStatus.PENDING
    )

    # Coverage may be unavailable if evaluation failed.
    evaluation = state["evaluation"]

    coverage_score = (
        evaluation.coverage_score
        if evaluation is not None
        else None
    )

    # Build and return the validated metrics object.
    return ExecutionMetrics(
        duration_seconds=duration_seconds,

        total_tasks=len(tasks),
        completed_tasks=completed_tasks,
        failed_tasks=failed_tasks,
        pending_tasks=pending_tasks,

        evidence_count=len(state["evidence"]),
        iteration_count=state["iteration_count"],
        llm_call_count=state["llm_call_count"],
        search_call_count=state["search_call_count"],

        time_budget_used_percent=calculate_budget_usage(
            duration_seconds,
            settings.max_execution_time,
        ),

        iteration_budget_used_percent=calculate_budget_usage(
            state["iteration_count"],
            settings.max_iterations,
        ),

        llm_budget_used_percent=calculate_budget_usage(
            state["llm_call_count"],
            settings.max_llm_calls,
        ),

        search_budget_used_percent=calculate_budget_usage(
            state["search_call_count"],
            settings.max_search_calls,
        ),

        coverage_score=coverage_score,
        termination_reason=state["termination_reason"],
        error_count=len(state["errors"]),

        report_generated=bool(state["final_report"].strip()),
        report_saved=bool(state["report_path"]),
    )
