from datetime import datetime, timezone
from unittest.mock import Mock

from frontend.usage_limiter import UsageLimiter, get_usage_limiter

def test_usage_limiter_is_shared():
    """Verify that repeated calls return the same limiter."""

    first_limiter = get_usage_limiter()
    second_limiter = get_usage_limiter()

    assert first_limiter is second_limiter


def test_first_research_request_is_allowed():
    """Verify that a new limiter permits the first request."""

    limiter = UsageLimiter()

    result = limiter.try_reserve(
        max_daily_runs=10,
        cooldown_seconds=60,
    )

    assert result is None


def test_daily_research_limit_is_enforced():
    """Verify that requests exceeding the daily limit are rejected."""

    limiter = UsageLimiter()

    for _ in range(3):
        assert limiter.try_reserve(
            max_daily_runs=3,
            cooldown_seconds=0,
        ) is None

    result = limiter.try_reserve(
        max_daily_runs=3,
        cooldown_seconds=0,
    )

    assert result == (
        "The daily research limit has been reached. "
        "Please try again after 00:00 UTC."
    )


def test_rejected_request_does_not_consume_allowance():
    """Verify that rejected requests do not increase daily usage."""

    limiter = UsageLimiter()

    assert limiter.try_reserve(1, 0) is None

    assert limiter.try_reserve(1, 0) is not None

    # Increase the limit to verify that only one run was counted.
    assert limiter.try_reserve(2, 0) is None

    assert limiter.try_reserve(2, 0) is not None

def test_daily_usage_resets_on_new_utc_date(monkeypatch):
    """Verify that a new UTC date resets the daily usage counter."""

    # Simulate the initial UTC date.
    mock_datetime = Mock()

    mock_datetime.now.return_value = datetime(
        2026, 12, 25, 23, 59,
        tzinfo=timezone.utc,
    )

    monkeypatch.setattr(
        "frontend.usage_limiter.datetime",
        mock_datetime,
    )

    limiter = UsageLimiter()

    # Exhaust the daily allowance.
    assert limiter.try_reserve(1, 0) is None
    assert limiter.try_reserve(1, 0) is not None

    # Simulate the beginning of the next UTC day.
    mock_datetime.now.return_value = datetime(
        2026, 12, 26, 0, 0,
        tzinfo=timezone.utc,
    )

    # Verify that the daily allowance has been restored.
    assert limiter.try_reserve(1, 0) is None

    # Verify that the daily limit still applies.
    assert limiter.try_reserve(1, 0) is not None

def test_research_cooldown_is_enforced(monkeypatch):
    """Verify that requests are rejected during cooldown."""

    mock_clock = Mock(return_value=100.0)

    monkeypatch.setattr(
        "frontend.usage_limiter.monotonic",
        mock_clock,
    )

    limiter = UsageLimiter()

    assert limiter.try_reserve(10, 60) is None

    limiter.mark_completed()

    # Simulate 20 seconds after research completion.
    mock_clock.return_value = 120.0

    result = limiter.try_reserve(10, 60)

    assert result == (
        "The application is in a research cooldown period. "
        "Please try again in 40 seconds."
    )


def test_research_allowed_after_cooldown(monkeypatch):
    """Verify that research is allowed when cooldown expires."""

    mock_clock = Mock(return_value=100.0)

    monkeypatch.setattr(
        "frontend.usage_limiter.monotonic",
        mock_clock,
    )

    limiter = UsageLimiter()

    assert limiter.try_reserve(10, 60) is None

    limiter.mark_completed()

    # Simulate exactly 60 seconds after completion.
    mock_clock.return_value = 160.0

    assert limiter.try_reserve(10, 60) is None

def test_cooldown_remaining_time_rounds_up(monkeypatch):
    """Verify that fractional cooldown time is rounded upward."""

    mock_clock = Mock(return_value=100.0)

    monkeypatch.setattr(
        "frontend.usage_limiter.monotonic",
        mock_clock,
    )

    limiter = UsageLimiter()

    assert limiter.try_reserve(10, 60) is None

    limiter.mark_completed()

    mock_clock.return_value = 159.5

    assert limiter.try_reserve(10, 60) == (
        "The application is in a research cooldown period. "
        "Please try again in 1 seconds."
    )


def test_zero_cooldown_allows_immediate_research():
    """Verify that zero cooldown disables waiting restrictions."""

    limiter = UsageLimiter()

    assert limiter.try_reserve(10, 0) is None

    limiter.mark_completed()

    assert limiter.try_reserve(10, 0) is None


def test_cooldown_rejection_does_not_consume_allowance(monkeypatch):
    """Verify that cooldown rejections do not consume daily usage."""

    mock_clock = Mock(return_value=100.0)

    monkeypatch.setattr(
        "frontend.usage_limiter.monotonic",
        mock_clock,
    )

    limiter = UsageLimiter()

    assert limiter.try_reserve(2, 60) is None

    limiter.mark_completed()

    # Reject multiple requests during cooldown.
    assert limiter.try_reserve(2, 60) is not None
    assert limiter.try_reserve(2, 60) is not None

    # Allow the cooldown to expire.
    mock_clock.return_value = 160.0

    # The second execution should still be available.
    assert limiter.try_reserve(2, 60) is None

    # The daily allowance is now exhausted.
    assert limiter.try_reserve(2, 60) is not None

def test_cooldown_persists_across_utc_midnight(monkeypatch):
    """Verify that resetting daily usage does not reset cooldown."""

    mock_datetime = Mock()

    mock_datetime.now.return_value = datetime(
        2026, 12, 25, 23, 59, 50,
        tzinfo=timezone.utc,
    )

    mock_clock = Mock(return_value=100.0)

    monkeypatch.setattr(
        "frontend.usage_limiter.datetime",
        mock_datetime,
    )

    monkeypatch.setattr(
        "frontend.usage_limiter.monotonic",
        mock_clock,
    )

    limiter = UsageLimiter()

    assert limiter.try_reserve(1, 60) is None

    limiter.mark_completed()

    # Simulate UTC midnight, 10 seconds after completion.
    mock_datetime.now.return_value = datetime(
        2026, 12, 26, 0, 0,
        tzinfo=timezone.utc,
    )

    mock_clock.return_value = 110.0

    # Daily allowance resets, but cooldown remains active.
    assert limiter.try_reserve(1, 60) == (
        "The application is in a research cooldown period. "
        "Please try again in 50 seconds."
    )

    # Simulate cooldown expiry.
    mock_clock.return_value = 160.0

    mock_datetime.now.return_value = datetime(
        2026, 12, 26, 0, 0, 50,
        tzinfo=timezone.utc,
    )

    assert limiter.try_reserve(1, 60) is None