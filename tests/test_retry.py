from unittest.mock import Mock, patch
from types import SimpleNamespace

import pytest

from research_agent.utils.retry import (
    get_retry_delay,
    is_retryable_error,
    can_retry,
    invoke_with_retry,
)


@pytest.fixture(autouse=True)
def mock_settings():
    with patch(
        "research_agent.utils.retry.get_settings"
    ) as settings:
        settings.return_value = SimpleNamespace(
            max_llm_calls=20,
            max_execution_time=300,
        )
        yield settings


@pytest.fixture
def rate_limit_error():
    error = Exception("Please try again in 2s")
    error.status_code = 429
    return error


# Retry delay tests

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

    assert get_retry_delay(error) == 60.0


# Retryable error tests

def test_rate_limit_is_retryable(rate_limit_error):
    assert is_retryable_error(rate_limit_error) is True


@pytest.mark.parametrize("status_code", [400, 401, 413, 500])
def test_non_retryable_errors(status_code):
    error = Exception("API error")
    error.status_code = status_code

    assert is_retryable_error(error) is False


def test_error_without_status_code():
    assert is_retryable_error(Exception()) is False


# Budget enforcement tests

@patch("research_agent.utils.retry.monotonic", return_value=100)
def test_retry_allowed(mock_time):
    assert can_retry(3, 0, 20) is True


@patch("research_agent.utils.retry.monotonic", return_value=100)
def test_llm_budget_exhausted(mock_time):
    assert can_retry(20, 0, 20) is False


@patch("research_agent.utils.retry.monotonic", return_value=290)
def test_insufficient_remaining_time(mock_time):
    assert can_retry(3, 0, 20) is False


@patch("research_agent.utils.retry.monotonic", return_value=300)
def test_execution_time_exhausted(mock_time):
    assert can_retry(3, 0, 0) is False


# Retry execution tests

@patch("research_agent.utils.retry.monotonic", return_value=100)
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


@patch("research_agent.utils.retry.monotonic", return_value=100)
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


@patch("research_agent.utils.retry.monotonic", return_value=100)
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


@patch("research_agent.utils.retry.monotonic", return_value=100)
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


@patch("research_agent.utils.retry.monotonic", return_value=100)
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


@patch("research_agent.utils.retry.monotonic", return_value=298)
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


@patch("research_agent.utils.retry.monotonic", return_value=100)
def test_initial_request_blocked(mock_time):
    generator = Mock()

    result, count, error = invoke_with_retry(
        generator, "Test prompt", 20, 0
    )

    assert result is None
    assert count == 20
    assert isinstance(error, RuntimeError)
    generator.invoke.assert_not_called()