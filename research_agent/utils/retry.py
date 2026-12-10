import math
import re

from time import monotonic, sleep
from research_agent.config import get_settings

def get_retry_delay(error: Exception) -> float:
    """Determine the waiting time before retrying an API request."""

    response = getattr(error, "response", None)

    if response is not None:
        retry_after = response.headers.get("retry-after")

        if retry_after is not None:
            try:
                delay = float(retry_after)

                if math.isfinite(delay) and delay >= 0:
                    return delay + 1.0

            except (ValueError, TypeError):
                pass

    match = re.search(
        r"try again in\s+(\d+(?:\.\d+)?)s",
        str(error),
        re.IGNORECASE,
    )

    if match:
        return float(match.group(1)) + 1.0

    return 60.0

def is_retryable_error(error: Exception) -> bool:
    """Check whether an API error is eligible for retry."""

    status_code = getattr(error, "status_code", None)

    return status_code == 429

def can_retry(
    llm_call_count: int,
    start_time: float,
    delay: float,
) -> bool:
    """Check whether execution budgets allow another LLM attempt."""

    settings = get_settings()

    if llm_call_count >= settings.max_llm_calls:
        return False

    elapsed_time = monotonic() - start_time
    remaining_time = settings.max_execution_time - elapsed_time

    if delay >= remaining_time:
        return False

    return True

def invoke_with_retry(
    generator,
    prompt: str,
    llm_call_count: int,
    start_time: float,
    max_retries: int = 2,
) -> tuple:

    """Invoke an LLM with controlled retries."""

    retry_count = 0

    while True:

        if not can_retry(llm_call_count, start_time, 0):
            return None, llm_call_count, RuntimeError(
                "Execution budget exhausted."
            )

        llm_call_count += 1

        try:
            result = generator.invoke(prompt)

            return result, llm_call_count, None

        except Exception as exc:

            if not is_retryable_error(exc):
                return None, llm_call_count, exc

            if retry_count >= max_retries:
                return None, llm_call_count, exc

            delay = get_retry_delay(exc)

            if not can_retry(
                llm_call_count,
                start_time,
                delay,
            ):
                return None, llm_call_count, exc

            sleep(delay)

            retry_count += 1