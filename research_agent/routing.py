from time import monotonic

from research_agent.config import get_settings
from research_agent.state import ResearchState


def get_termination_reason(state: ResearchState) -> str | None:
    """Determine whether research should stop."""

    settings = get_settings()
    evaluation = state["evaluation"]

    # Preserve an existing termination reason.
    if state["termination_reason"] is not None:
        return state["termination_reason"]

    # Declare research sufficient only when the evaluator approves
    # the evidence and no critical research requirements are missing.
    if (
        evaluation is not None
        and evaluation.is_sufficient
        and not evaluation.critical_missing_information
    ):
        return "evidence_sufficient"

    # Stop if the execution time limit is reached.
    elapsed_time = monotonic() - state["start_time"]

    if elapsed_time >= settings.max_execution_time:
        return "execution_time_exceeded"

    # Stop if the iteration limit is reached.
    if state["iteration_count"] >= settings.max_iterations:
        return "iteration_limit_reached"

    # Stop if the search budget is exhausted.
    if state["search_call_count"] >= settings.max_search_calls:
        return "search_budget_exhausted"

    # Stop if the LLM budget is exhausted.
    if state["llm_call_count"] >= settings.max_llm_calls:
        return "llm_budget_exhausted"

    # Stop if evaluation is unavailable.
    if evaluation is None:
        return "evaluation_failed"

    # Stop if no additional queries are suggested.
    if not evaluation.suggested_queries:
        return "no_new_queries"

    # Research can continue.
    return None

def termination_check_node(state: ResearchState) -> dict:
    """Check and record the research termination reason."""

    reason = get_termination_reason(state)

    return {
        "termination_reason": reason,
    }

def route_after_termination_check(state: ResearchState) -> str:
    """Decide whether to continue or stop research."""

    if state["termination_reason"] is not None:
        return "stop"

    return "continue"

def route_after_follow_up(state: ResearchState) -> str:
    """Decide whether to execute another research round."""

    if state["termination_reason"] is not None:
        return "stop"

    return "continue"