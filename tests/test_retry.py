from unittest.mock import Mock, patch
from types import SimpleNamespace

import pytest
from langchain_core.exceptions import OutputParserException
from time import monotonic
from research_agent.config import Settings
from research_agent.utils.budget import BudgetExceededError

import groq
import httpx

from research_agent.utils.retry import (
    calculate_backoff,
    get_retry_delay,
    is_retryable_error,
    can_retry,
    invoke_with_retry,
    can_retry_search,
    search_with_retry,
)

@pytest.fixture(autouse=True)
def mock_settings():
    """Provide consistent, validated settings for retry and budget tests."""

    test_settings = Settings(
        _env_file=None,
        groq_api_key="test-groq-key",
        tavily_api_key="test-tavily-key",
        max_llm_calls=20,
        max_search_calls=15,
        max_execution_time=300,
        max_retries=2,
        retry_base_delay=1.0,
        retry_max_delay=60.0,
        retry_jitter=1.0,
        report_time_reserve=30,
        report_llm_reserve=1,
        llm_timeout=30.0,
    )

    with patch(
        "research_agent.utils.retry.get_settings",
        return_value=test_settings,
    ) as settings, patch(
        "research_agent.utils.budget.get_settings",
        return_value=test_settings,
    ):
        yield settings

@pytest.fixture
def rate_limit_error():
    error = Exception("Please try again in 2s")
    error.status_code = 429
    return error


# ==========================================
# Exponential backoff and jitter tests
# ==========================================

@pytest.mark.parametrize(
    "retry_count, expected",
    [
        (0, 1.0),
        (1, 2.0),
        (2, 4.0),
        (3, 8.0),
        (6, 60.0),
    ],
)
@patch("research_agent.utils.retry.uniform", return_value=0.0)
def test_exponential_backoff(mock_uniform, retry_count, expected):
    assert calculate_backoff(retry_count) == expected


@patch("research_agent.utils.retry.uniform", return_value=0.5)
def test_backoff_with_jitter(mock_uniform):
    assert calculate_backoff(0) == 1.5
    mock_uniform.assert_called_once_with(0, 1.0)


@patch("research_agent.utils.retry.uniform", return_value=0.8)
def test_backoff_maximum_delay(mock_uniform):
    assert calculate_backoff(6) == 60.0


# ==========================================
# Retry delay tests
# ==========================================

def test_retry_delay_from_header(rate_limit_error):
    rate_limit_error.response = Mock()
    rate_limit_error.response.headers = {
        "retry-after": "10"
    }

    assert get_retry_delay(rate_limit_error) == 11.0


def test_retry_delay_from_message(rate_limit_error):
    assert get_retry_delay(rate_limit_error) == 3.0


def test_default_retry_delay():
    error = Exception("Rate limit exceeded")

    # Identify this exception as a rate-limit error.
    error.status_code = 429

    assert get_retry_delay(error) == 60.0

# Verify backoff for temporary connection failures.
@pytest.mark.parametrize(
    "retry_count, expected_delay",
    [
        (0, 1.5),
        (1, 2.5),
        (2, 4.5),
    ],
)
@patch("research_agent.utils.retry.uniform", return_value=0.5)
def test_retry_delay_with_backoff(
    mock_uniform,
    retry_count,
    expected_delay,
):
    error = ConnectionError("Connection failed")

    assert get_retry_delay(error, retry_count) == expected_delay


# Verify that provider instructions override the backoff cap.
def test_provider_delay_exceeds_backoff_limit(rate_limit_error):
    rate_limit_error.response = Mock()
    rate_limit_error.response.headers = {
        "retry-after": "120"
    }

    assert get_retry_delay(rate_limit_error) == 121.0

# ==========================================
# Retryable error tests
# ==========================================

def test_rate_limit_is_retryable(rate_limit_error):
    assert is_retryable_error(rate_limit_error) is True


@pytest.mark.parametrize("status_code", [400, 401, 403, 413])
def test_non_retryable_errors(status_code):
    error = Exception("API error")
    error.status_code = status_code

    assert is_retryable_error(error) is False


def test_error_without_status_code():
    assert is_retryable_error(Exception()) is False


@pytest.mark.parametrize("status_code", [408, 500, 502, 503, 504])
def test_retryable_http_errors(status_code):
    error = Exception("Temporary API error")
    error.status_code = status_code

    assert is_retryable_error(error) is True


@pytest.mark.parametrize(
    "error",
    [TimeoutError(), ConnectionError()],
)
def test_retryable_network_errors(error):
    assert is_retryable_error(error) is True


# ==========================================
# Budget enforcement tests
# ==========================================

@patch("research_agent.utils.budget.monotonic", return_value=100)
def test_retry_allowed(mock_time):
    assert can_retry(3, 0, 20) is True


@patch("research_agent.utils.budget.monotonic", return_value=100)
def test_llm_budget_exhausted(mock_time):
    assert can_retry(20, 0, 20) is False


@patch("research_agent.utils.budget.monotonic", return_value=290)
def test_insufficient_remaining_time(mock_time):
    assert can_retry(3, 0, 20) is False


@patch("research_agent.utils.budget.monotonic", return_value=300)
def test_execution_time_exhausted(mock_time):
    assert can_retry(3, 0, 0) is False


# ==========================================
# Retry execution tests
# ==========================================

@patch("research_agent.utils.budget.monotonic", return_value=100)
@patch("research_agent.utils.retry.sleep")
def test_success_without_retry(mock_sleep, mock_time):
    generator = Mock()
    generator.invoke.return_value = "Success"

    result, count, error = invoke_with_retry(
        generator, "Test prompt", 0, 0
    )

    assert result == "Success"
    assert count == 1
    assert error is None
    assert generator.invoke.call_count == 1
    mock_sleep.assert_not_called()


@patch("research_agent.utils.budget.monotonic", return_value=100)
@patch("research_agent.utils.retry.sleep")
def test_successful_retry(
    mock_sleep, mock_time, rate_limit_error
):
    generator = Mock()
    generator.invoke.side_effect = [
        rate_limit_error,
        "Success",
    ]

    result, count, error = invoke_with_retry(
        generator, "Test prompt", 0, 0
    )

    assert result == "Success"
    assert count == 2
    assert error is None
    assert generator.invoke.call_count == 2
    mock_sleep.assert_called_once_with(3.0)


@patch("research_agent.utils.budget.monotonic", return_value=100)
@patch("research_agent.utils.retry.sleep")
def test_maximum_retries(
    mock_sleep, mock_time, rate_limit_error
):
    generator = Mock()
    generator.invoke.side_effect = rate_limit_error

    result, count, error = invoke_with_retry(
        generator, "Test prompt", 0, 0,
        max_retries=2,
    )

    assert result is None
    assert count == 3
    assert error is rate_limit_error
    assert generator.invoke.call_count == 3
    assert mock_sleep.call_count == 2


@patch("research_agent.utils.budget.monotonic", return_value=100)
@patch("research_agent.utils.retry.sleep")
def test_non_retryable_failure(mock_sleep, mock_time):
    generator = Mock()
    failure = ValueError("Invalid response")
    generator.invoke.side_effect = failure

    result, count, error = invoke_with_retry(
        generator, "Test prompt", 0, 0
    )

    assert result is None
    assert count == 1
    assert error is failure
    mock_sleep.assert_not_called()


@patch("research_agent.utils.budget.monotonic", return_value=100)
@patch("research_agent.utils.retry.sleep")
def test_retry_blocked_by_llm_budget(
    mock_sleep, mock_time, rate_limit_error
):
    generator = Mock()
    generator.invoke.side_effect = rate_limit_error

    result, count, error = invoke_with_retry(
        generator, "Test prompt", 19, 0
    )

    assert result is None
    assert count == 20
    assert error is rate_limit_error
    assert generator.invoke.call_count == 1
    mock_sleep.assert_not_called()


@patch("research_agent.utils.budget.monotonic", return_value=298)
@patch("research_agent.utils.retry.sleep")
def test_retry_blocked_by_time(
    mock_sleep, mock_time, rate_limit_error
):
    generator = Mock()
    generator.invoke.side_effect = rate_limit_error

    result, count, error = invoke_with_retry(
        generator, "Test prompt", 0, 0
    )

    assert result is None
    assert count == 1
    assert error is rate_limit_error
    mock_sleep.assert_not_called()


@patch("research_agent.utils.budget.monotonic", return_value=100)
def test_initial_request_blocked(mock_time):
    generator = Mock()

    result, count, error = invoke_with_retry(
        generator, "Test prompt", 20, 0
    )

    assert result is None
    assert count == 20
    assert isinstance(error, BudgetExceededError)
    assert error.reason == "llm_budget_exhausted"
    generator.invoke.assert_not_called()

@patch("research_agent.utils.budget.monotonic", return_value=100)
@patch("research_agent.utils.retry.sleep")
@patch("research_agent.utils.retry.uniform", return_value=0.5)
def test_retry_loop_with_exponential_backoff(
    mock_uniform,
    mock_sleep,
    mock_time,
):
    generator = Mock()

    # Simulate two temporary failures followed by success.
    generator.invoke.side_effect = [
        ConnectionError("Connection failed"),
        TimeoutError("Request timed out"),
        "Success",
    ]

    result, count, error = invoke_with_retry(
        generator, "Test prompt", 0, 0
    )

    # Verify the final result.
    assert result == "Success"
    assert count == 3
    assert error is None

    # Verify the number of API attempts.
    assert generator.invoke.call_count == 3

    # Verify that the retry delays increased correctly.
    assert mock_sleep.call_count == 2
    assert mock_sleep.call_args_list[0].args == (1.5,)
    assert mock_sleep.call_args_list[1].args == (2.5,)

@patch("research_agent.utils.budget.monotonic", return_value=100)
@patch("research_agent.utils.retry.sleep")
def test_configurable_retry_limit(
    mock_sleep,
    mock_time,
    mock_settings,
    rate_limit_error,
):
    # Change the configured maximum retries to one.
    mock_settings.return_value.max_retries = 1

    generator = Mock()

    # Simulate a failure on every API attempt.
    generator.invoke.side_effect = rate_limit_error

    result, count, error = invoke_with_retry(
        generator, "Test prompt", 0, 0
    )

    # Verify that the request failed.
    assert result is None
    assert error is rate_limit_error

    # One initial attempt and one retry.
    assert count == 2
    assert generator.invoke.call_count == 2
    assert mock_sleep.call_count == 1

@patch("research_agent.utils.budget.monotonic", return_value=100)
@patch("research_agent.utils.retry.sleep")
def test_retries_disabled(
    mock_sleep,
    mock_time,
    rate_limit_error,
):
    generator = Mock()
    generator.invoke.side_effect = rate_limit_error

    # Explicitly disable retries.
    result, count, error = invoke_with_retry(
        generator,
        "Test prompt",
        0,
        0,
        max_retries=0,
    )

    assert result is None
    assert count == 1
    assert error is rate_limit_error

    # Verify that only one API attempt was made.
    generator.invoke.assert_called_once_with(
        "Test prompt",
        timeout=30.0,
    )

    # Verify that no waiting occurred.
    mock_sleep.assert_not_called()

@patch("research_agent.utils.budget.monotonic", return_value=100)
@patch("research_agent.utils.retry.sleep")
def test_retry_logging(
    mock_sleep,
    mock_time,
    rate_limit_error,
    caplog,
):
    generator = Mock()

    # Simulate a temporary failure followed by success.
    generator.invoke.side_effect = [
        rate_limit_error,
        "Success",
    ]

    # Capture INFO and higher-level log messages.
    with caplog.at_level("INFO"):
        result, count, error = invoke_with_retry(
            generator, "Test prompt", 0, 0
        )

    # Verify successful recovery.
    assert result == "Success"
    assert count == 2
    assert error is None

    # Verify the generated log messages.
    assert "Category: rate_limit" in caplog.text
    assert "Retry 1/2 scheduled after 3.00 seconds" in caplog.text
    assert "LLM request recovered after 1 retries" in caplog.text

@pytest.mark.parametrize(
    "call_count, elapsed_time, delay, expected",
    [
        (0, 100, 0, True),
        (14, 100, 0, True),
        (15, 100, 0, False),
        (16, 100, 0, False),
        (5, 300, 0, False),
        (5, 290, 10, False),
        (5, 290, 5, True),
    ],
)
def test_can_retry_search(
    call_count, elapsed_time, delay, expected
):
    """Verify search call and execution time budgets."""

    with patch(
        "research_agent.utils.retry.get_settings"
    ) as mock_settings, patch(
        "research_agent.utils.budget.monotonic"
    ) as mock_time:

        mock_settings.return_value.max_search_calls = 15
        mock_settings.return_value.search_timeout = 30
        mock_settings.return_value.max_execution_time = 300

        mock_time.return_value = elapsed_time

        result = can_retry_search(
            search_call_count=call_count,
            start_time=0,
            delay=delay,
        )

        assert result is expected

def test_search_with_retry_recovers():
    """Verify that a temporary search failure can recover."""

    # Create a simulated search function.
    search_function = Mock()

    expected_result = {
        "results": [{"title": "Example research source"}]
    }

    # First attempt fails, second attempt succeeds.
    search_function.side_effect = [
        ConnectionError("Temporary connection failure"),
        expected_result,
    ]

    with patch(
        "research_agent.utils.retry.get_settings"
    ) as mock_settings, patch(
        "research_agent.utils.retry.sleep"
    ) as mock_sleep:

        mock_settings.return_value.max_search_calls = 15
        mock_settings.return_value.search_timeout = 30
        mock_settings.return_value.max_execution_time = 300
        mock_settings.return_value.max_retries = 2
        mock_settings.return_value.retry_base_delay = 1.0
        mock_settings.return_value.retry_max_delay = 60.0
        mock_settings.return_value.retry_jitter = 0.0

        result, call_count, error = search_with_retry(
            search_function=search_function,
            query="What is Agentic AI?",
            search_call_count=0,
            start_time=monotonic(),
        )

    assert result == expected_result
    assert call_count == 2
    assert error is None
    assert search_function.call_count == 2
    assert mock_sleep.call_count == 1

@pytest.mark.parametrize(
    "status_code",
    [400, 401, 403],
)
def test_search_permanent_failure(status_code):
    """Verify that permanent errors are not retried."""

    search_function = Mock()

    error = Exception("Permanent API failure")
    error.status_code = status_code

    search_function.side_effect = error

    with patch(
        "research_agent.utils.retry.get_settings"
    ) as settings, patch(
        "research_agent.utils.retry.sleep"
    ) as mock_sleep:

        settings.return_value.max_search_calls = 15
        settings.return_value.search_timeout = 30
        settings.return_value.max_execution_time = 300
        settings.return_value.max_retries = 2

        result, count, returned_error = search_with_retry(
            search_function=search_function,
            query="Agentic AI",
            search_call_count=0,
            start_time=monotonic(),
        )

    assert result is None
    assert count == 1
    assert returned_error is error
    assert search_function.call_count == 1
    mock_sleep.assert_not_called()


def test_search_retry_exhaustion():
    """Verify that repeated failures respect the retry limit."""

    search_function = Mock()
    search_function.side_effect = TimeoutError("Search timed out")

    with patch(
        "research_agent.utils.retry.get_settings"
    ) as settings, patch(
        "research_agent.utils.retry.sleep"
    ) as mock_sleep:

        settings.return_value.max_search_calls = 15
        settings.return_value.search_timeout = 30
        settings.return_value.max_execution_time = 300
        settings.return_value.max_retries = 2
        settings.return_value.retry_base_delay = 1.0
        settings.return_value.retry_max_delay = 60.0
        settings.return_value.retry_jitter = 0.0

        result, count, error = search_with_retry(
            search_function=search_function,
            query="Agentic AI",
            search_call_count=0,
            start_time=monotonic(),
        )

    assert result is None
    assert count == 3
    assert isinstance(error, TimeoutError)
    assert search_function.call_count == 3
    assert mock_sleep.call_count == 2


@pytest.mark.parametrize("initial_count", [14, 15])
def test_search_retry_budget_exhaustion(initial_count):
    """Verify that retries cannot exceed the search budget."""

    search_function = Mock()
    search_function.side_effect = ConnectionError(
        "Connection failed"
    )

    with patch(
        "research_agent.utils.retry.get_settings"
    ) as settings, patch(
        "research_agent.utils.retry.sleep"
    ) as mock_sleep:

        settings.return_value.max_search_calls = 15
        settings.return_value.search_timeout = 30
        settings.return_value.max_execution_time = 300
        settings.return_value.max_retries = 2
        settings.return_value.retry_base_delay = 1.0
        settings.return_value.retry_max_delay = 60.0
        settings.return_value.retry_jitter = 0.0

        result, count, error = search_with_retry(
            search_function=search_function,
            query="Agentic AI",
            search_call_count=initial_count,
            start_time=monotonic(),
        )

    assert result is None
    assert count == 15
    assert error is not None
    assert search_function.call_count == 15 - initial_count
    mock_sleep.assert_not_called()


def test_search_retry_time_budget():
    """Verify that insufficient remaining time blocks retries."""

    search_function = Mock()
    search_function.side_effect = TimeoutError("Search timed out")

    with patch(
        "research_agent.utils.retry.get_settings"
    ) as settings, patch(
        "research_agent.utils.retry.sleep"
    ) as mock_sleep, patch(
        "research_agent.utils.budget.monotonic",
        return_value=299.5,
    ):

        settings.return_value.max_search_calls = 15
        settings.return_value.search_timeout = 30
        settings.return_value.max_execution_time = 300
        settings.return_value.max_retries = 2
        settings.return_value.retry_base_delay = 1.0
        settings.return_value.retry_max_delay = 60.0
        settings.return_value.retry_jitter = 0.0

        result, count, error = search_with_retry(
            search_function=search_function,
            query="Agentic AI",
            search_call_count=0,
            start_time=0,
        )

    assert result is None
    assert count == 1
    assert isinstance(error, TimeoutError)
    assert search_function.call_count == 1
    mock_sleep.assert_not_called()

# ==========================================
# Reporting resource reservation tests
# ==========================================

@patch("research_agent.utils.budget.monotonic", return_value=100)
def test_research_llm_reserve(mock_time):
    """Research must preserve one LLM call for reporting."""

    assert can_retry(18, 0, 0, reserve_for_report=True) is True
    assert can_retry(19, 0, 0, reserve_for_report=True) is False


@patch("research_agent.utils.budget.monotonic", return_value=100)
def test_report_can_use_reserved_llm_call(mock_time):
    """Reporter can access the reserved LLM call."""

    assert can_retry(19, 0, 0, reserve_for_report=False) is True
    assert can_retry(20, 0, 0, reserve_for_report=False) is False


@patch("research_agent.utils.budget.monotonic", return_value=270)
def test_research_time_reserve(mock_time):
    """Research must preserve 30 seconds for reporting."""

    assert can_retry(0, 0, 0, reserve_for_report=True) is False
    assert can_retry(0, 0, 0, reserve_for_report=False) is True


@patch("research_agent.utils.budget.monotonic", return_value=270)
def test_search_time_reserve(mock_time):
    """Search operations must respect the reporting time reserve."""

    assert can_retry_search(
        0, 0, 0, reserve_for_report=True
    ) is False


@patch("research_agent.utils.budget.monotonic", return_value=260)
def test_retry_delay_respects_reserve(mock_time):
    """Retry waiting time must not consume reserved time."""

    assert can_retry(0, 0, 5, reserve_for_report=True) is True
    assert can_retry(0, 0, 10, reserve_for_report=True) is False


@patch("research_agent.utils.budget.monotonic", return_value=100)
def test_llm_wrapper_respects_reserve(mock_time):
    """Verify that the LLM wrapper forwards the reservation flag."""

    generator = Mock()

    result, count, error = invoke_with_retry(
        generator=generator,
        prompt="Test prompt",
        llm_call_count=19,
        start_time=0,
        reserve_for_report=True,
    )

    assert result is None
    assert count == 19
    assert isinstance(error, BudgetExceededError)
    assert error.reason == "research_llm_budget_exhausted"

    generator.invoke.assert_not_called()


@patch("research_agent.utils.budget.monotonic", return_value=270)
def test_search_wrapper_respects_reserve(mock_time):
    """Verify that the search wrapper forwards the reservation flag."""

    search_function = Mock()

    result, count, error = search_with_retry(
        search_function=search_function,
        query="Agentic AI",
        search_call_count=0,
        start_time=0,
        reserve_for_report=True,
    )

    assert result is None
    assert count == 0
    assert isinstance(error, BudgetExceededError)
    assert error.reason == "research_time_budget_exhausted"

    search_function.assert_not_called()

# ==========================================
# Dynamic LLM timeout tests
# ==========================================

@pytest.mark.parametrize(
    "current_time, reserve_for_report, expected_timeout",
    [
        (100, False, 30.0),
        (285, False, 15.0),
        (260, True, 10.0),
        (269, True, 1.0),
    ],
)
def test_dynamic_llm_timeout(
    current_time,
    reserve_for_report,
    expected_timeout,
):
    generator = Mock()
    generator.invoke.return_value = "Success"

    with patch(
        "research_agent.utils.budget.monotonic",
        return_value=current_time,
    ):
        result, count, error = invoke_with_retry(
            generator=generator,
            prompt="Test prompt",
            llm_call_count=0,
            start_time=0,
            reserve_for_report=reserve_for_report,
        )

    assert result == "Success"
    assert count == 1
    assert error is None

    generator.invoke.assert_called_once_with(
        "Test prompt",
        timeout=expected_timeout,
    )


def test_timeout_recalculated_on_retry():
    generator = Mock()

    generator.invoke.side_effect = [
        ConnectionError("Temporary failure"),
        "Success",
    ]

    with patch(
        "research_agent.utils.budget.monotonic",
        side_effect=[250, 250, 255, 260, 260],
    ), patch("research_agent.utils.retry.sleep"):

        result, count, error = invoke_with_retry(
            generator=generator,
            prompt="Test prompt",
            llm_call_count=0,
            start_time=0,
            reserve_for_report=True,
        )

    assert result == "Success"
    assert count == 2
    assert error is None

    timeouts = [
        call.kwargs["timeout"]
        for call in generator.invoke.call_args_list
    ]

    assert timeouts == [20.0, 10.0]

# ==========================================
# Dynamic search timeout tests
# ==========================================

@pytest.mark.parametrize(
    "current_time, reserve_for_report, expected_timeout",
    [
        (100, False, 30.0),
        (285, False, 15.0),
        (260, True, 10.0),
        (269, True, 1.0),
    ],
)
def test_dynamic_search_timeout(
    current_time,
    reserve_for_report,
    expected_timeout,
):
    search_function = Mock()
    search_function.return_value = {"results": []}

    with patch(
        "research_agent.utils.budget.monotonic",
        return_value=current_time,
    ):
        result, count, error = search_with_retry(
            search_function=search_function,
            query="Agentic AI",
            search_call_count=0,
            start_time=0,
            reserve_for_report=reserve_for_report,
        )

    assert result == {"results": []}
    assert count == 1
    assert error is None

    search_function.assert_called_once_with(
        "Agentic AI",
        timeout=expected_timeout,
    )


def test_search_timeout_recalculated_on_retry():
    search_function = Mock()

    search_function.side_effect = [
        ConnectionError("Temporary failure"),
        {"results": []},
    ]

    with patch(
        "research_agent.utils.budget.monotonic",
        side_effect=[250, 250, 255, 260, 260],
    ), patch("research_agent.utils.retry.sleep"):

        result, count, error = search_with_retry(
            search_function=search_function,
            query="Agentic AI",
            search_call_count=0,
            start_time=0,
            reserve_for_report=True,
        )

    assert result == {"results": []}
    assert count == 2
    assert error is None

    timeouts = [
        call.kwargs["timeout"]
        for call in search_function.call_args_list
    ]

    assert timeouts == [20.0, 10.0]

def test_llm_budget_expires_before_request():
    """Verify that blocked LLM requests are not counted."""

    generator = Mock()

    # Time expires after the initial budget check.
    with patch(
        "research_agent.utils.budget.monotonic",
        side_effect=[269, 270, 270, 270],
    ), patch(
        "research_agent.utils.retry.sleep"
    ) as mock_sleep:

        result, count, error = invoke_with_retry(
            generator=generator,
            prompt="Test prompt",
            llm_call_count=5,
            start_time=0,
            reserve_for_report=True,
        )

    assert result is None
    assert count == 5
    assert isinstance(error, BudgetExceededError)
    assert error.reason == "research_time_budget_exhausted"

    generator.invoke.assert_not_called()
    mock_sleep.assert_not_called()


def test_search_budget_expires_before_request():
    """Verify that blocked search requests are not counted."""

    search_function = Mock()

    with patch(
        "research_agent.utils.budget.monotonic",
        side_effect=[269, 270, 270, 270],
    ), patch(
        "research_agent.utils.retry.sleep"
    ) as mock_sleep:

        result, count, error = search_with_retry(
            search_function=search_function,
            query="Agentic AI",
            search_call_count=5,
            start_time=0,
            reserve_for_report=True,
        )

    assert result is None
    assert count == 5
    assert isinstance(error, BudgetExceededError)
    assert error.reason == "research_time_budget_exhausted"

    search_function.assert_not_called()
    mock_sleep.assert_not_called()


def test_report_uses_final_reserved_llm_call():
    """Verify that reporting can consume reserved resources."""

    generator = Mock()
    generator.invoke.return_value = "Report generated"

    with patch(
        "research_agent.utils.budget.monotonic",
        return_value=285,
    ):

        result, count, error = invoke_with_retry(
            generator=generator,
            prompt="Generate report",
            llm_call_count=19,
            start_time=0,
            reserve_for_report=False,
        )

    assert result == "Report generated"
    assert count == 20
    assert error is None

    generator.invoke.assert_called_once_with(
        "Generate report",
        timeout=15.0,
    )


@pytest.mark.parametrize(
    "message, expected_delay",
    [
        ("Please try again in 37.5ms", 1.0375),
        ("Please try again in 500ms", 1.5),
        ("Please try again in 5s", 6.0),
        ("Please try again in 2.5s", 3.5),
    ],
)
def test_retry_delay_supports_time_units(message, expected_delay):
    error = Exception(message)

    assert get_retry_delay(error) == pytest.approx(expected_delay)

@patch("research_agent.utils.budget.monotonic", return_value=100)
@patch("research_agent.utils.retry.sleep")
def test_retry_recovers_from_output_parsing_error(
    mock_sleep,
    mock_time,
):
    """Verify recovery from an invalid structured LLM response."""

    generator = Mock()

    generator.invoke.side_effect = [
        OutputParserException("Missing required fields"),
        "Success",
    ]

    result, count, error = invoke_with_retry(
        generator, "Test prompt", 0, 0
    )

    assert result == "Success"
    assert count == 2
    assert error is None
    assert generator.invoke.call_count == 2
    mock_sleep.assert_called_once()

@patch("research_agent.utils.budget.monotonic", return_value=100)
@patch("research_agent.utils.retry.sleep")
def test_provider_error_diagnostic_logging(
    mock_sleep,
    mock_time,
    caplog,
):
    """Verify that provider error diagnostics are logged safely."""

    generator = Mock()

    failure = Exception("Sensitive provider response")
    failure.status_code = 400
    failure.code = "json_validate_failed"

    generator.invoke.side_effect = failure

    with caplog.at_level("WARNING"):
        result, count, error = invoke_with_retry(
            generator, "Test prompt", 0, 0
        )

    assert result is None
    assert count == 1
    assert error is failure

    assert "Category: invalid_request" in caplog.text
    assert "HTTP status: 400" in caplog.text
    assert "Provider code: json_validate_failed" in caplog.text

    # Raw provider response must not appear in logs.
    assert "Sensitive provider response" not in caplog.text

    generator.invoke.assert_called_once()
    mock_sleep.assert_not_called()


@patch("research_agent.utils.budget.monotonic", return_value=100)
def test_missing_provider_diagnostics(mock_time, caplog):
    """Verify safe logging when diagnostic fields are unavailable."""

    generator = Mock()
    failure = ValueError("Invalid response")

    generator.invoke.side_effect = failure

    with caplog.at_level("WARNING"):
        result, count, error = invoke_with_retry(
            generator, "Test prompt", 0, 0
        )

    assert result is None
    assert count == 1
    assert error is failure

    assert "HTTP status: None" in caplog.text
    assert "Provider code: None" in caplog.text


@pytest.mark.parametrize(
    "provider_code",
    [
        "invalid code with spaces",
        "invalid\ncode",
        "x" * 81,
        123,
    ],
)
@patch("research_agent.utils.budget.monotonic", return_value=100)
def test_invalid_provider_code_logging(
    mock_time,
    provider_code,
    caplog,
):
    """Verify that malformed provider codes are not logged."""

    generator = Mock()

    failure = Exception("Provider failure")
    failure.status_code = 400
    failure.code = provider_code

    generator.invoke.side_effect = failure

    with caplog.at_level("WARNING"):
        result, count, error = invoke_with_retry(
            generator, "Test prompt", 0, 0
        )

    assert result is None
    assert count == 1
    assert error is failure

    assert "Provider code: None" in caplog.text

@pytest.mark.parametrize(
    "body, expected_code",
    [
        (
            {"error": {"code": "json_validate_failed"}},
            "json_validate_failed",
        ),
        (
            {"code": "invalid_request_error"},
            "invalid_request_error",
        ),
        (
            {"error": {"code": "rate_limit_exceeded"}},
            "rate_limit_exceeded",
        ),
        ({"error": {"message": "Sensitive response"}}, "None"),
        ({"error": "Invalid structure"}, "None"),
        ({"error": {"code": "invalid code"}}, "None"),
        ({"error": {"code": 123}}, "None"),
        ("Non-JSON response", "None"),
        (None, "None"),
        ({}, "None"),
    ],
)
def test_provider_error_code_from_body(
    body,
    expected_code,
    caplog,
    monkeypatch,
):
    """Verify safe extraction of provider error codes."""

    monkeypatch.setattr(
        "research_agent.utils.budget.monotonic",
        lambda: 100.0,
    )

    error = Exception("Sensitive exception message")
    error.status_code = 400
    error.body = body

    generator = Mock()
    generator.invoke.side_effect = error

    result, call_count, returned_error = invoke_with_retry(
        generator=generator,
        prompt="Sensitive research prompt",
        llm_call_count=0,
        start_time=100.0,
    )

    assert result is None
    assert call_count == 1
    assert returned_error is error
    assert generator.invoke.call_count == 1

    assert f"Provider code: {expected_code}" in caplog.text
    assert "HTTP status: 400" in caplog.text

    assert "Sensitive exception message" not in caplog.text
    assert "Sensitive research prompt" not in caplog.text
    assert "Sensitive response" not in caplog.text

def test_recover_from_groq_json_validation_failure(monkeypatch):
    """Recover from a Groq structured-output generation failure."""

    monkeypatch.setattr(
        "research_agent.utils.budget.monotonic",
        lambda: 100.0,
    )

    monkeypatch.setattr(
        "research_agent.utils.retry.sleep",
        lambda _: None,
    )

    request = httpx.Request(
        "POST",
        "https://api.groq.com/openai/v1/chat/completions",
    )

    response = httpx.Response(
        status_code=400,
        request=request,
    )

    error = groq.BadRequestError(
        "Simulated JSON validation failure",
        response=response,
        body={
            "error": {
                "code": "json_validate_failed",
            },
        },
    )

    expected_result = {"status": "success"}

    generator = Mock()
    generator.invoke.side_effect = [
        error,
        expected_result,
    ]

    result, call_count, returned_error = invoke_with_retry(
        generator=generator,
        prompt="Test structured output recovery",
        llm_call_count=0,
        start_time=100.0,
    )

    assert result == expected_result
    assert call_count == 2
    assert returned_error is None
    assert generator.invoke.call_count == 2