from time import monotonic

from research_agent.config import get_settings

class BudgetExceededError(RuntimeError):
    """Raised when an operation cannot continue within its budget."""

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)
        
def get_remaining_time(
    start_time: float,
    reserve_for_report: bool = False,
) -> float:
    """Calculate the remaining execution time in seconds."""

    settings = get_settings()

    # Calculate the absolute execution deadline.
    deadline = start_time + settings.max_execution_time

    # Preserve time for report generation when required.
    if reserve_for_report:
        deadline -= settings.report_time_reserve

    # Calculate the time remaining until the deadline.
    remaining_time = deadline - monotonic()

    # Prevent negative remaining time.
    return max(0.0, remaining_time)


def get_remaining_llm_calls(
    llm_call_count: int,
    reserve_for_report: bool = False,
) -> int:
    """Calculate the remaining LLM call budget."""

    settings = get_settings()

    remaining_calls = settings.max_llm_calls - llm_call_count

    # Preserve LLM calls for report generation.
    if reserve_for_report:
        remaining_calls -= settings.report_llm_reserve

    return max(0, remaining_calls)


def get_remaining_search_calls(search_call_count: int) -> int:
    """Calculate the remaining search call budget."""

    settings = get_settings()

    return max(0, settings.max_search_calls - search_call_count)


def get_effective_timeout(
    configured_timeout: float,
    start_time: float,
    reserve_for_report: bool = False,
) -> float:
    """Calculate a request timeout within the remaining budget."""

    remaining_time = get_remaining_time(
        start_time=start_time,
        reserve_for_report=reserve_for_report,
    )

    return min(configured_timeout, remaining_time)

def get_research_time_blocking_reason(
    start_time: float,
) -> str | None:
    """Determine whether research time is exhausted."""

    # Check the total execution time.
    if get_remaining_time(start_time) <= 0:
        return "execution_time_exceeded"

    # Protect the time reserved for report generation.
    if get_remaining_time(
        start_time,
        reserve_for_report=True,
    ) <= 0:
        return "research_time_budget_exhausted"

    return None


def get_research_llm_blocking_reason(
    start_time: float,
    llm_call_count: int,
) -> str | None:
    """Determine whether another research LLM call is allowed."""

    # Check whether sufficient research time remains.
    time_reason = get_research_time_blocking_reason(
        start_time
    )

    if time_reason is not None:
        return time_reason

    # Check the total LLM call budget.
    if get_remaining_llm_calls(llm_call_count) <= 0:
        return "llm_budget_exhausted"

    # Protect LLM calls reserved for report generation.
    if get_remaining_llm_calls(
        llm_call_count,
        reserve_for_report=True,
    ) <= 0:
        return "research_llm_budget_exhausted"

    return None