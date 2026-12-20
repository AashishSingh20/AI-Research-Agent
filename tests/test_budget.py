import pytest
from types import SimpleNamespace

from research_agent.utils.budget import (
    get_remaining_time,
    get_remaining_llm_calls,
    get_remaining_search_calls,
    get_effective_timeout,
    get_research_time_blocking_reason,
    get_research_llm_blocking_reason,
)


@pytest.fixture(autouse=True)
def mock_settings(monkeypatch):
    """Provide predictable settings for all budget tests."""

    settings = SimpleNamespace(
        max_execution_time=300,
        max_llm_calls=20,
        max_search_calls=15,
        report_time_reserve=30,
        report_llm_reserve=1,
    )

    monkeypatch.setattr(
        "research_agent.utils.budget.get_settings",
        lambda: settings,
    )


@pytest.mark.parametrize(
    "elapsed,reserve,expected",
    [
        (100, False, 200),
        (100, True, 170),
        (260, True, 10),
        (270, True, 0),
        (300, False, 0),
        (350, False, 0),
    ],
)
def test_remaining_time(monkeypatch, elapsed, reserve, expected):
    """Verify remaining time calculations."""

    monkeypatch.setattr(
        "research_agent.utils.budget.monotonic",
        lambda: elapsed,
    )

    result = get_remaining_time(
        start_time=0,
        reserve_for_report=reserve,
    )

    assert result == expected


@pytest.mark.parametrize(
    "count,reserve,expected",
    [
        (0, False, 20),
        (0, True, 19),
        (18, True, 1),
        (19, True, 0),
        (20, False, 0),
        (25, False, 0),
    ],
)
def test_remaining_llm_calls(count, reserve, expected):
    """Verify remaining LLM call calculations."""

    result = get_remaining_llm_calls(
        llm_call_count=count,
        reserve_for_report=reserve,
    )

    assert result == expected


@pytest.mark.parametrize(
    "count,expected",
    [
        (0, 15),
        (10, 5),
        (15, 0),
        (20, 0),
    ],
)
def test_remaining_search_calls(count, expected):
    """Verify remaining search call calculations."""

    assert get_remaining_search_calls(count) == expected


@pytest.mark.parametrize(
    "elapsed,reserve,expected",
    [
        (100, False, 30),
        (260, True, 10),
        (290, False, 10),
        (270, True, 0),
        (300, False, 0),
        (350, False, 0),
    ],
)
def test_effective_timeout(
    monkeypatch, elapsed, reserve, expected
):
    """Verify dynamic timeout calculations."""

    monkeypatch.setattr(
        "research_agent.utils.budget.monotonic",
        lambda: elapsed,
    )

    result = get_effective_timeout(
        configured_timeout=30,
        start_time=0,
        reserve_for_report=reserve,
    )

    assert result == expected

@pytest.mark.parametrize(
    "elapsed,expected",
    [
        (100, None),
        (269, None),
        (270, "research_time_budget_exhausted"),
        (299, "research_time_budget_exhausted"),
        (300, "execution_time_exceeded"),
        (350, "execution_time_exceeded"),
    ],
)
def test_research_time_blocking_reason(
    monkeypatch, elapsed, expected
):
    """Verify research stops at the correct time boundaries."""

    monkeypatch.setattr(
        "research_agent.utils.budget.monotonic",
        lambda: elapsed,
    )

    result = get_research_time_blocking_reason(
        start_time=0,
    )

    assert result == expected


@pytest.mark.parametrize(
    "elapsed,count,expected",
    [
        (100, 0, None),
        (100, 18, None),
        (100, 19, "research_llm_budget_exhausted"),
        (100, 20, "llm_budget_exhausted"),
        (100, 25, "llm_budget_exhausted"),
        (270, 10, "research_time_budget_exhausted"),
        (300, 10, "execution_time_exceeded"),
        (300, 20, "execution_time_exceeded"),
    ],
)
def test_research_llm_blocking_reason(
    monkeypatch, elapsed, count, expected
):
    """Verify research respects time and LLM call limits."""

    monkeypatch.setattr(
        "research_agent.utils.budget.monotonic",
        lambda: elapsed,
    )

    result = get_research_llm_blocking_reason(
        start_time=0,
        llm_call_count=count,
    )

    assert result == expected

@pytest.mark.parametrize(
    "elapsed,expected",
    [
        (269.999, None),
        (270, "research_time_budget_exhausted"),
        (299.999, "research_time_budget_exhausted"),
        (300, "execution_time_exceeded"),
        (300.001, "execution_time_exceeded"),
    ],
)
def test_fractional_start_time_deadline(
    monkeypatch, elapsed, expected
):
    """Prevent floating-point deadline regression."""

    # Use the timestamp that exposed the precision bug.
    start_time = 16300.005

    # Simulate the current monotonic timestamp.
    monkeypatch.setattr(
        "research_agent.utils.budget.monotonic",
        lambda: start_time + elapsed,
    )

    result = get_research_time_blocking_reason(
        start_time=start_time,
    )

    assert result == expected