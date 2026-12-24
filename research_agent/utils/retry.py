import math
import re

from random import uniform
from time import monotonic, sleep
from research_agent.utils.logger import get_logger
from collections.abc import Callable
from research_agent.config import get_settings

from research_agent.utils.budget import (
    BudgetExceededError,
    get_remaining_time,
    get_effective_timeout,
    get_research_time_blocking_reason,
    get_research_llm_blocking_reason,
)

from research_agent.utils.errors import (
    classify_error,
    is_retryable_category,
)

logger = get_logger(__name__)

def calculate_backoff(retry_count: int) -> float:
    """Calculate exponential backoff with random jitter."""

    settings = get_settings()

    # Increase the delay after each consecutive failure.
    delay = settings.retry_base_delay * (2 ** retry_count)

    # Generate a small random additional delay.
    jitter = uniform(0, settings.retry_jitter)

    # Keep the final delay within the maximum limit.
    return min(delay + jitter, settings.retry_max_delay)


def get_retry_delay(
    error: Exception,
    retry_count: int = 0,
) -> float:
    """Determine the waiting time before retrying an API request."""

    response = getattr(error, "response", None)

    # Priority 1: Use the waiting time provided in the API header.
    if response is not None:
        retry_after = response.headers.get("retry-after")

        if retry_after is not None:
            try:
                delay = float(retry_after)

                if math.isfinite(delay) and delay >= 0:
                    return delay + 1.0

            except (ValueError, TypeError):
                pass


    # Priority 2: Extract the waiting time from the error message.
    match = re.search(
        r"try again in\s+(\d+(?:\.\d+)?)(ms|s)\b",
        str(error),
        re.IGNORECASE,
    )

    if match:
        delay = float(match.group(1))
        unit = match.group(2).lower()

        # Convert milliseconds into seconds.
        if unit == "ms":
            delay /= 1000

        if math.isfinite(delay):
            return delay + 1.0


    # Priority 3: Use a conservative delay for rate-limit errors.
    if classify_error(error).value == "rate_limit":
        return get_settings().retry_max_delay

    # Priority 4: Use exponential backoff with jitter.
    return calculate_backoff(retry_count)

def is_retryable_error(error: Exception) -> bool:
    """Check whether an API error is eligible for retry."""

    category = classify_error(error)

    return is_retryable_category(category)

def has_retry_budget(
    call_count: int,
    max_calls: int,
    start_time: float,
    delay: float,
    reserve_for_report: bool = False,
) -> bool:
    """Check whether call and time budgets allow another attempt."""

    # Check the maximum number of allowed calls.
    if call_count >= max_calls:
        return False

    # Calculate available time using centralized budget utilities.
    remaining_time = get_remaining_time(
        start_time=start_time,
        reserve_for_report=reserve_for_report,
    )

    # Ensure time remains after waiting.
    if delay >= remaining_time:
        return False

    return True

def can_retry(
    llm_call_count: int,
    start_time: float,
    delay: float,
    reserve_for_report: bool = False,
) -> bool:
    """Check whether execution budgets allow another LLM attempt."""

    settings = get_settings()

    max_calls = settings.max_llm_calls

    # Preserve LLM calls for reporting when required.
    if reserve_for_report:
        max_calls -= settings.report_llm_reserve

    return has_retry_budget(
        call_count=llm_call_count,
        max_calls=max_calls,
        start_time=start_time,
        delay=delay,
        reserve_for_report=reserve_for_report,
    )

def can_retry_search(
    search_call_count: int,
    start_time: float,
    delay: float,
    reserve_for_report: bool = False,
) -> bool:
    """Check whether execution budgets allow another search attempt."""

    settings = get_settings()

    return has_retry_budget(
        call_count=search_call_count,
        max_calls=settings.max_search_calls,
        start_time=start_time,
        delay=delay,
        reserve_for_report=reserve_for_report,
    )

def get_retry_blocking_reason(
    call_count: int,
    start_time: float,
    operation_name: str,
    reserve_for_report: bool = False,
) -> str | None:
    """Identify why another API attempt cannot be made."""

    settings = get_settings()

    # Check the total execution time.
    if get_remaining_time(start_time) <= 0:
        return "execution_time_exceeded"

    # Protect resources reserved for report generation.
    if reserve_for_report:

        if operation_name == "LLM":
            reason = get_research_llm_blocking_reason(
                start_time=start_time,
                llm_call_count=call_count,
            )
        else:
            reason = get_research_time_blocking_reason(
                start_time
            )

        if reason is not None:
            return reason

    # Check the total LLM call budget.
    if operation_name == "LLM":
        if call_count >= settings.max_llm_calls:
            return "llm_budget_exhausted"

    # Check the total search call budget.
    elif operation_name == "Search":
        if call_count >= settings.max_search_calls:
            return "search_budget_exhausted"

    return None

def execute_with_retry(
    operation: Callable,
    call_count: int,
    start_time: float,
    budget_checker: Callable,
    operation_name: str,
    max_retries: int | None = None,
    reserve_for_report: bool = False,
) -> tuple:
    """Execute an API operation with controlled retries."""

    if max_retries is None:
        max_retries = get_settings().max_retries

    retry_count = 0

    while True:

        # Check budgets before executing the operation.
        if not budget_checker(call_count, start_time, 0):
            logger.warning(
                "%s request blocked: execution budget exhausted.",
                operation_name,
            )

            reason = get_retry_blocking_reason(
                call_count=call_count,
                start_time=start_time,
                operation_name=operation_name,
                reserve_for_report=reserve_for_report,
            )

            return None, call_count, BudgetExceededError(
                reason or "execution_budget_exhausted"
            )

        # Count every attempt, including failed attempts.
        call_count += 1

        logger.debug(
            "Executing %s attempt. Total %s calls: %d",
            operation_name,
            operation_name,
            call_count,
        )

        try:
            result = operation()

            if retry_count > 0:
                logger.info(
                    "%s request recovered after %d retries.",
                    operation_name,
                    retry_count,
                )

            return result, call_count, None

        except BudgetExceededError as exc:

            logger.warning(
                "Operation blocked. Reason: %s",
                exc.reason,
            )

            # No API request was attempted.
            return None, call_count - 1, exc

        except Exception as exc:

            category = classify_error(exc)

            # Extract safe HTTP diagnostic information.
            status_code = getattr(exc, "status_code", None)

            if status_code is None:
                response = getattr(exc, "response", None)
                status_code = getattr(response, "status_code", None)

            if type(status_code) is not int or not 100 <= status_code <= 599:
                status_code = None

            # Extract the provider error code without logging the response body.
            provider_code = getattr(exc, "code", None)

            # Some providers, including Groq, store error codes
            # inside the decoded response body.
            if provider_code is None:
                body = getattr(exc, "body", None)

                if isinstance(body, dict):
                    error_details = body.get("error")

                    if isinstance(error_details, dict):
                        provider_code = error_details.get("code")

                    if provider_code is None:
                        provider_code = body.get("code")

            # Reject malformed provider error codes.
            if (
                not isinstance(provider_code, str)
                or re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", provider_code) is None
            ):
                provider_code = None

            logger.warning(
                "%s request failed. Error type: %s, Category: %s, "
                "HTTP status: %s, Provider code: %s",
                operation_name,
                type(exc).__name__,
                category.value,
                status_code,
                provider_code,
            )

            # Stop if the error cannot be retried.
            if not is_retryable_error(exc):
                logger.error(
                    "Non-retryable error. Stopping %s request.",
                    operation_name,
                )

                return None, call_count, exc

            # Stop when the retry limit is reached.
            if retry_count >= max_retries:
                logger.error(
                    "Maximum retry limit reached: %d",
                    max_retries,
                )

                return None, call_count, exc

            delay = get_retry_delay(exc, retry_count)

            # Check whether the budget allows another retry.
            if not budget_checker(
                call_count,
                start_time,
                delay,
            ):
                logger.warning(
                    "Retry blocked due to insufficient execution budget."
                )

                return None, call_count, exc

            logger.info(
                "Retry %d/%d scheduled after %.2f seconds.",
                retry_count + 1,
                max_retries,
                delay,
            )

            sleep(delay)

            retry_count += 1


def invoke_with_retry(
    generator,
    prompt: str,
    llm_call_count: int,
    start_time: float,
    max_retries: int | None = None,
    reserve_for_report: bool = False,
) -> tuple:
    """Invoke the LLM with controlled retries and dynamic timeouts."""

    def invoke_llm():
        # Recalculate the timeout before every attempt.
        timeout = get_effective_timeout(
            configured_timeout=get_settings().llm_timeout,
            start_time=start_time,
            reserve_for_report=reserve_for_report,
        )

        if timeout <= 0:
            reason = (
                get_research_time_blocking_reason(start_time)
                if reserve_for_report
                else "execution_time_exceeded"
            )

            raise BudgetExceededError(
                reason or "execution_time_exceeded"
            )

        logger.debug("Effective LLM timeout: %.2f seconds", timeout)

        return generator.invoke(prompt, timeout=timeout)

    return execute_with_retry(
        operation=invoke_llm,
        call_count=llm_call_count,
        start_time=start_time,
        budget_checker=lambda count, start, delay: can_retry(
            count,
            start,
            delay,
            reserve_for_report=reserve_for_report,

        ),
        operation_name="LLM",
        max_retries=max_retries,
        reserve_for_report=reserve_for_report,
    )

def search_with_retry(
    search_function: Callable,
    query: str,
    search_call_count: int,
    start_time: float,
    max_retries: int | None = None,
    reserve_for_report: bool = False,
) -> tuple:
    """Execute web searches with controlled retries and dynamic timeouts."""

    def invoke_search():
        # Recalculate the timeout before every search attempt.
        timeout = get_effective_timeout(
            configured_timeout=get_settings().search_timeout,
            start_time=start_time,
            reserve_for_report=reserve_for_report,
        )

        if timeout <= 0:
            reason = (
                get_research_time_blocking_reason(start_time)
                if reserve_for_report
                else "execution_time_exceeded"
            )

            raise BudgetExceededError(
                reason or "execution_time_exceeded"
            )

        logger.debug(
            "Effective search timeout: %.2f seconds",
            timeout,
        )

        return search_function(query, timeout=timeout)

    return execute_with_retry(
        operation=invoke_search,
        call_count=search_call_count,
        start_time=start_time,
        budget_checker=lambda count, start, delay: can_retry_search(
            count,
            start,
            delay,
            reserve_for_report=reserve_for_report,
        ),
        operation_name="Search",
        max_retries=max_retries,
        reserve_for_report=reserve_for_report,
    )
