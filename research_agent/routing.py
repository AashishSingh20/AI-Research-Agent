from time import monotonic

from research_agent.config import get_settings
from research_agent.state import ResearchState
from research_agent.utils.logger import get_logger

from research_agent.utils.budget import (
    get_remaining_time,
    get_remaining_llm_calls,
    get_remaining_search_calls,
)

logger = get_logger(__name__)


def get_termination_reason(state: ResearchState) -> str | None:
    """Determine whether research should stop."""

    settings = get_settings()
    evaluation = state["evaluation"]

    # Preserve an existing termination reason.
    if state["termination_reason"] is not None:
        return state["termination_reason"]

    # Stop if sufficient evidence has been collected.
    if (
        evaluation is not None
        and evaluation.is_sufficient
        and not evaluation.critical_missing_information
    ):
        return "evidence_sufficient"

    # Check the total execution time budget.
    if get_remaining_time(state["start_time"]) <= 0:
        return "execution_time_exceeded"

    # Protect the time reserved for reporting.
    if get_remaining_time(
        state["start_time"],
        reserve_for_report=True,
    ) <= 0:
        return "research_time_budget_exhausted"

    # Check the iteration limit.
    if state["iteration_count"] >= settings.max_iterations:
        return "iteration_limit_reached"

    # Check the remaining search budget.
    if get_remaining_search_calls(
        state["search_call_count"]
    ) <= 0:
        return "search_budget_exhausted"

    # Check the total LLM budget.
    if get_remaining_llm_calls(
        state["llm_call_count"]
    ) <= 0:
        return "llm_budget_exhausted"

    # Protect LLM calls reserved for reporting.
    if get_remaining_llm_calls(
        state["llm_call_count"],
        reserve_for_report=True,
    ) <= 0:
        return "research_llm_budget_exhausted"

    # Stop if evaluation is unavailable.
    if evaluation is None:
        return "evaluation_failed"

    # Stop if no additional queries are suggested.
    if not evaluation.suggested_queries:
        return "no_new_queries"

    return None


def termination_check_node(state: ResearchState) -> dict:
    """Check and record the research termination reason."""

    logger.info("Checking research termination conditions")

    elapsed_time = monotonic() - state["start_time"]

    logger.info(
        "Current execution usage. Iterations: %d, "
        "Search calls: %d, LLM calls: %d, "
        "Elapsed time: %.2f seconds",
        state["iteration_count"],
        state["search_call_count"],
        state["llm_call_count"],
        elapsed_time,
    )

    reason = get_termination_reason(state)

    if reason is None:

        logger.info(
            "Research can continue. No termination condition reached"
        )

    elif reason == "evidence_sufficient":

        logger.info(
            "Research completed. Reason: %s",
            reason,
        )

    else:

        logger.warning(
            "Research stopping. Reason: %s",
            reason,
        )

    return {
        "termination_reason": reason,
    }


def route_after_termination_check(state: ResearchState) -> str:
    """Decide whether to continue or stop research."""

    if state["termination_reason"] is not None:

        logger.info("Routing to reporter")

        return "stop"

    logger.info("Routing to follow-up node")

    return "continue"


def route_after_follow_up(state: ResearchState) -> str:
    """Decide whether to execute another research round."""

    if state["termination_reason"] is not None:

        logger.info(
            "Routing to reporter after follow-up. Reason: %s",
            state["termination_reason"],
        )

        return "stop"

    logger.info("Routing to researcher for another research round")

    return "continue"

def route_after_planner(state: ResearchState) -> str:
    """Decide whether research should begin after planning."""

    # Stop if a termination reason has already been recorded.
    if state["termination_reason"] is not None:
        logger.warning(
            "Planning terminated. Routing to reporter."
        )
        return "stop"

    # Stop if the planner generated no research tasks.
    if not state["research_tasks"]:
        logger.warning(
            "No research tasks available. Routing to reporter."
        )
        return "stop"

    logger.info(
        "Planning successful. Routing to researcher."
    )

    return "continue"