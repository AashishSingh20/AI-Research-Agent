from research_agent.models import ResearchTask, TaskStatus
from research_agent.state import initialize_state
from research_agent.nodes.researcher import researcher_node
import logging
from types import SimpleNamespace
from research_agent.config import Settings

def test_successful_search(monkeypatch, caplog):
    # Create an initial research state.
    state = initialize_state("What is Agentic AI?")

    # Add one research task.
    state["research_tasks"] = [
        ResearchTask(
            query="Agentic AI definition",
            objective="Understand Agentic AI",
        )
    ]

    # Create a fake search function.
    def fake_search(query, timeout=None):
        return {
            "results": [
                {
                    "title": "Agentic AI",
                    "url": "https://example.com",
                    "content": "Agentic AI performs tasks autonomously.",
                    "score": 0.9,
                }
            ]
        }

    # Replace the real search function with our fake function.
    monkeypatch.setattr(
        "research_agent.nodes.researcher.search_web",
        fake_search,
    )

    # Execute the researcher node.
    with caplog.at_level(logging.INFO):
        result = researcher_node(state)

    # Verify the results.
    assert result["search_call_count"] == 1
    assert len(result["evidence"]) == 1
    assert result["research_tasks"][0].status == TaskStatus.COMPLETED
    assert result["errors"] == []
    assert "Research iteration" in caplog.text

def test_search_failure(monkeypatch, caplog):
    # Create an initial research state.
    state = initialize_state("What is Agentic AI?")

    # Add a research task.
    state["research_tasks"] = [
        ResearchTask(
            query="Agentic AI definition",
            objective="Understand Agentic AI",
        )
    ]

    # Record the number of search attempts.
    executed_queries = []

    # Simulate a network timeout.
    def fake_search(query, timeout=None):
        executed_queries.append(query)
        raise TimeoutError("Request timed out")

    # Replace the real search function.
    monkeypatch.setattr(
        "research_agent.nodes.researcher.search_web",
        fake_search,
    )

    # Configure predictable retry settings.
    monkeypatch.setattr(
        "research_agent.utils.retry.get_settings",
        lambda: Settings(
            _env_file=None,
            groq_api_key="test-groq-key",
            tavily_api_key="test-tavily-key",
            search_timeout=30,
            max_search_calls=15,
            max_execution_time=300,
            max_retries=2,
            retry_base_delay=1.0,
            retry_max_delay=60.0,
            retry_jitter=0.0,
        ),
    )

    # Prevent actual waiting during retries.
    monkeypatch.setattr(
        "research_agent.utils.retry.sleep",
        lambda seconds: None,
    )

    # Execute the researcher node.
    result = researcher_node(state)

    # Verify failure handling.
    assert result["search_call_count"] == 3
    assert len(executed_queries) == 3
    assert result["evidence"] == []
    assert result["research_tasks"][0].status == TaskStatus.FAILED
    assert len(result["errors"]) == 1
    assert "TimeoutError" in result["errors"][0]

    # Verify that the failure was logged.
    assert any(
        record.levelno == logging.ERROR
        and "TimeoutError" in record.getMessage()
        for record in caplog.records
    )

def test_empty_search_results(monkeypatch):
    # Create an initial research state.
    state = initialize_state("What is Agentic AI?")

    # Add a research task.
    state["research_tasks"] = [
        ResearchTask(
            query="Agentic AI definition",
            objective="Understand Agentic AI",
        )
    ]

    # Simulate a successful search with no results.
    def fake_search(query, timeout=None):
        return {"results": []}

    # Replace the real search function.
    monkeypatch.setattr(
        "research_agent.nodes.researcher.search_web",
        fake_search,
    )

    # Execute the researcher node.
    result = researcher_node(state)

    # Verify the empty response is handled correctly.
    assert result["search_call_count"] == 1
    assert result["evidence"] == []
    assert result["research_tasks"][0].status == TaskStatus.FAILED
    assert len(result["errors"]) == 1
    assert "No valid evidence found" in result["errors"][0]

def test_duplicate_evidence(monkeypatch):
    # Create an initial research state.
    state = initialize_state("What is Agentic AI?")

    # Create two different research tasks.
    state["research_tasks"] = [
        ResearchTask(
            query="Agentic AI definition",
            objective="Understand Agentic AI",
        ),
        ResearchTask(
            query="Agentic AI applications",
            objective="Understand its applications",
        ),
    ]

    # Return the same source for both tasks.
    def fake_search(query, timeout=None):
        return {
            "results": [
                {
                    "title": "Agentic AI",
                    "url": "https://example.com",
                    "content": "Agentic AI performs tasks autonomously.",
                    "score": 0.9,
                }
            ]
        }

    # Replace the real search function.
    monkeypatch.setattr(
        "research_agent.nodes.researcher.search_web",
        fake_search,
    )

    # Execute the researcher node.
    result = researcher_node(state)

    # Verify that both searches were attempted.
    assert result["search_call_count"] == 2

    # Verify that duplicate evidence was removed.
    assert len(result["evidence"]) == 1

    # Verify that both tasks were completed.
    assert all(
        task.status == TaskStatus.COMPLETED
        for task in result["research_tasks"]
    )

    assert result["errors"] == []

def test_search_budget_exhausted(monkeypatch, caplog):
    # Create an initial research state.
    state = initialize_state("What is Agentic AI?")

    # Create two pending research tasks.
    state["research_tasks"] = [
        ResearchTask(
            query="Agentic AI definition",
            objective="Understand Agentic AI",
        ),
        ResearchTask(
            query="Agentic AI applications",
            objective="Understand its applications",
        ),
    ]

    # Create temporary settings with a search limit of one.
    class FakeSettings:
        max_search_calls = 1

    # Replace the real settings function.
    monkeypatch.setattr(
        "research_agent.nodes.researcher.get_settings",
        lambda: FakeSettings(),
    )

    # Record the queries actually executed.
    executed_queries = []

    def fake_search(query, timeout=None):
        executed_queries.append(query)

        return {
            "results": [
                {
                    "title": "Agentic AI",
                    "url": "https://example.com",
                    "content": "Agentic AI performs tasks autonomously.",
                    "score": 0.9,
                }
            ]
        }

    # Replace the real search function.
    monkeypatch.setattr(
        "research_agent.nodes.researcher.search_web",
        fake_search,
    )

    # Execute the researcher node.
    result = researcher_node(state)

    # Verify that only one search was executed.
    assert result["search_call_count"] == 1
    assert len(executed_queries) == 1

    # Verify task statuses.
    assert result["research_tasks"][0].status == TaskStatus.COMPLETED
    assert result["research_tasks"][1].status == TaskStatus.PENDING

    # Verify why the researcher stopped.
    assert result["termination_reason"] == "search_budget_exhausted"

    assert any(
        record.levelno == logging.WARNING
        and "budget" in record.getMessage().lower()
        for record in caplog.records
    )

def test_skip_processed_tasks(monkeypatch):
    # Create an initial research state.
    state = initialize_state("What is Agentic AI?")

    # Create tasks with different statuses.
    state["research_tasks"] = [
        ResearchTask(
            query="Agentic AI definition",
            objective="Understand Agentic AI",
            status=TaskStatus.COMPLETED,
        ),
        ResearchTask(
            query="Agentic AI history",
            objective="Understand its history",
            status=TaskStatus.FAILED,
        ),
        ResearchTask(
            query="Agentic AI applications",
            objective="Understand its applications",
            status=TaskStatus.PENDING,
        ),
    ]

    # Record which queries are executed.
    executed_queries = []

    def fake_search(query, timeout=None):
        executed_queries.append(query)

        return {
            "results": [
                {
                    "title": "Agentic AI",
                    "url": "https://example.com",
                    "content": "Agentic AI performs tasks autonomously.",
                    "score": 0.9,
                }
            ]
        }

    # Replace the real search function.
    monkeypatch.setattr(
        "research_agent.nodes.researcher.search_web",
        fake_search,
    )

    # Configure a predictable retry policy for testing.
    monkeypatch.setattr(
        "research_agent.utils.retry.get_settings",
        lambda: Settings(
            _env_file=None,
            groq_api_key="test-groq-key",
            tavily_api_key="test-tavily-key",
            search_timeout=30,
            max_search_calls=15,
            max_execution_time=300,
            max_retries=2,
            retry_base_delay=1.0,
            retry_max_delay=60.0,
            retry_jitter=0.0,
        ),
    )

    # Prevent actual waiting during retries.
    monkeypatch.setattr(
        "research_agent.utils.retry.sleep",
        lambda seconds: None,
    )

    # Execute the researcher node.
    result = researcher_node(state)

    # Verify that all three attempts were counted.
    assert result["search_call_count"] == 1
    assert executed_queries == ["Agentic AI applications"]

    # Verify that previous task statuses remain unchanged.
    assert result["research_tasks"][0].status == TaskStatus.COMPLETED
    assert result["research_tasks"][1].status == TaskStatus.FAILED

    # Verify that the pending task is now completed.
    assert result["research_tasks"][2].status == TaskStatus.COMPLETED

def test_state_immutability(monkeypatch):
    # Create an initial research state.
    state = initialize_state("What is Agentic AI?")

    # Add a pending research task.
    state["research_tasks"] = [
        ResearchTask(
            query="Agentic AI definition",
            objective="Understand Agentic AI",
        )
    ]

    # Create a fake search response.
    def fake_search(query, timeout=None):
        return {
            "results": [
                {
                    "title": "Agentic AI",
                    "url": "https://example.com",
                    "content": "Agentic AI performs tasks autonomously.",
                    "score": 0.9,
                }
            ]
        }

    # Replace the real search function.
    monkeypatch.setattr(
        "research_agent.nodes.researcher.search_web",
        fake_search,
    )

    # Execute the researcher node.
    result = researcher_node(state)

    # Verify that the original state remains unchanged.
    assert state["search_call_count"] == 0
    assert state["evidence"] == []
    assert state["errors"] == []
    assert state["research_tasks"][0].status == TaskStatus.PENDING

    # Verify that the returned updates are correct.
    assert result["search_call_count"] == 1
    assert len(result["evidence"]) == 1
    assert result["research_tasks"][0].status == TaskStatus.COMPLETED

    # Verify that the updated task is a separate object.
    assert result["research_tasks"][0] is not state["research_tasks"][0]

def test_researcher_iteration_count():
    state = initialize_state("What is Agentic AI?")

    state["iteration_count"] = 1

    result = researcher_node(state)

    assert result["iteration_count"] == 2
    assert state["iteration_count"] == 1

def test_search_retry_recovery(monkeypatch):
    """Verify recovery from a temporary search failure."""

    state = initialize_state("What is Agentic AI?")

    state["research_tasks"] = [
        ResearchTask(
            query="Agentic AI definition",
            objective="Understand Agentic AI",
        )
    ]

    executed_queries = []

    def fake_search(query, timeout=None):
        executed_queries.append(query)

        # Simulate failure on the first attempt.
        if len(executed_queries) == 1:
            raise ConnectionError("Temporary connection failure")

        # Return valid evidence on the second attempt.
        return {
            "results": [
                {
                    "title": "Agentic AI",
                    "url": "https://example.com",
                    "content": "Agentic AI performs tasks autonomously.",
                    "score": 0.9,
                }
            ]
        }

    monkeypatch.setattr(
        "research_agent.nodes.researcher.search_web",
        fake_search,
    )

    # Configure predictable retry settings.
    monkeypatch.setattr(
        "research_agent.utils.retry.get_settings",
        lambda: Settings(
            _env_file=None,
            groq_api_key="test-groq-key",
            tavily_api_key="test-tavily-key",
            search_timeout=30,
            max_search_calls=15,
            max_execution_time=300,
            max_retries=2,
            retry_base_delay=1.0,
            retry_max_delay=60.0,
            retry_jitter=0.0,
        ),
    )

    # Disable actual waiting.
    monkeypatch.setattr(
        "research_agent.utils.retry.sleep",
        lambda seconds: None,
    )

    result = researcher_node(state)

    # Verify successful recovery.
    assert result["search_call_count"] == 2
    assert len(executed_queries) == 2
    assert len(result["evidence"]) == 1
    assert result["research_tasks"][0].status == TaskStatus.COMPLETED
    assert result["errors"] == []
    assert result["termination_reason"] is None

    # Verify that the original state remains unchanged.
    assert state["search_call_count"] == 0
    assert state["evidence"] == []
    assert state["research_tasks"][0].status == TaskStatus.PENDING


def test_attempted_search_blocked_during_retry(monkeypatch):
    """Verify task status when the budget expires after a failed attempt."""

    from research_agent.utils.budget import BudgetExceededError

    state = initialize_state("What is Agentic AI?")

    state["research_tasks"] = [
        ResearchTask(
            query="Agentic AI definition",
            objective="Understand Agentic AI",
        ),
        ResearchTask(
            query="Agentic AI applications",
            objective="Understand its applications",
        ),
    ]

    # Simulate one failed search attempt followed by budget exhaustion.
    def fake_search_with_retry(**kwargs):
        return (
            None,
            kwargs["search_call_count"] + 1,
            BudgetExceededError("research_time_budget_exhausted"),
        )

    monkeypatch.setattr(
        "research_agent.nodes.researcher.search_with_retry",
        fake_search_with_retry,
    )

    # Ensure the initial time budget check allows research.
    monkeypatch.setattr(
        "research_agent.nodes.researcher.get_research_time_blocking_reason",
        lambda start_time: None,
    )

    result = researcher_node(state)

    # The attempted search must be counted.
    assert result["search_call_count"] == 1

    # The attempted task should be marked as failed.
    assert result["research_tasks"][0].status == TaskStatus.FAILED

    # The unattempted task should remain pending.
    assert result["research_tasks"][1].status == TaskStatus.PENDING

    # Preserve the correct termination reason.
    assert (
        result["termination_reason"]
        == "research_time_budget_exhausted"
    )

    # Record the unsuccessful task.
    assert len(result["errors"]) == 1

    # Verify that the original state remains unchanged.
    assert state["search_call_count"] == 0
    assert state["research_tasks"][0].status == TaskStatus.PENDING


def test_unattempted_search_blocked_by_budget(monkeypatch):
    """Verify that an unattempted task remains pending."""

    from research_agent.utils.budget import BudgetExceededError

    state = initialize_state("What is Agentic AI?")

    state["research_tasks"] = [
        ResearchTask(
            query="Agentic AI definition",
            objective="Understand Agentic AI",
        ),
    ]

    # Simulate budget exhaustion before any API request.
    def fake_search_with_retry(**kwargs):
        return (
            None,
            kwargs["search_call_count"],
            BudgetExceededError("research_time_budget_exhausted"),
        )

    monkeypatch.setattr(
        "research_agent.nodes.researcher.search_with_retry",
        fake_search_with_retry,
    )

    # Allow the initial researcher budget check to pass.
    monkeypatch.setattr(
        "research_agent.nodes.researcher.get_research_time_blocking_reason",
        lambda start_time: None,
    )

    result = researcher_node(state)

    # No search request should be counted.
    assert result["search_call_count"] == 0

    # The unattempted task must remain pending.
    assert result["research_tasks"][0].status == TaskStatus.PENDING

    # Preserve the termination reason.
    assert (
        result["termination_reason"]
        == "research_time_budget_exhausted"
    )

    # An unattempted task should not record a search failure.
    assert result["errors"] == []
    assert result["evidence"] == []

    # Verify that the original state remains unchanged.
    assert state["research_tasks"][0].status == TaskStatus.PENDING
    assert state["termination_reason"] is None


def test_researcher_budget_expires_during_retry(monkeypatch):
    """Verify task failure when the time budget expires during retry."""

    # Create predictable application settings.
    settings = Settings(
        _env_file=None,
        groq_api_key="test-groq-key",
        tavily_api_key="test-tavily-key",
        max_search_calls=15,
        max_execution_time=300,
        report_time_reserve=30,
        search_timeout=30,
        max_retries=2,
        retry_base_delay=1.0,
        retry_max_delay=60.0,
        retry_jitter=0.0,
    )

    state = initialize_state("What is Agentic AI?")
    state["start_time"] = 1000.0

    state["research_tasks"] = [
        ResearchTask(
            query="Agentic AI definition",
            objective="Understand Agentic AI",
        ),
        ResearchTask(
            query="Agentic AI applications",
            objective="Understand its applications",
        ),
    ]

    # Simulate a clock with 10 seconds of research time remaining.
    current_time = 1260.0

    executed_queries = []
    sleep_calls = []

    def fake_monotonic():
        return current_time

    def fake_search(query, timeout=None):
        executed_queries.append(query)

        # Simulate a temporary network failure.
        raise ConnectionError("Temporary connection failure")

    def fake_sleep(seconds):
        nonlocal current_time

        sleep_calls.append(seconds)

        # Simulate a scheduling delay that exhausts
        # the remaining research time.
        current_time += 10.0

    # Ensure all components use identical settings.
    for module in ("nodes.researcher", "utils.retry", "utils.budget"):
        monkeypatch.setattr(
            f"research_agent.{module}.get_settings",
            lambda: settings,
        )

    # Replace the real clock, external search and waiting.
    monkeypatch.setattr(
        "research_agent.utils.budget.monotonic",
        fake_monotonic,
    )

    monkeypatch.setattr(
        "research_agent.nodes.researcher.search_web",
        fake_search,
    )

    monkeypatch.setattr(
        "research_agent.utils.retry.sleep",
        fake_sleep,
    )

    # Execute the actual researcher and retry mechanism.
    result = researcher_node(state)

    # Only the first search should have been attempted.
    assert executed_queries == ["Agentic AI definition"]
    assert result["search_call_count"] == 1

    # Verify that a retry was scheduled.
    assert sleep_calls == [1.0]

    # The attempted task must be marked as failed.
    assert result["research_tasks"][0].status == TaskStatus.FAILED

    # The unattempted task must remain pending.
    assert result["research_tasks"][1].status == TaskStatus.PENDING

    # Verify correct termination and error handling.
    assert (
        result["termination_reason"]
        == "research_time_budget_exhausted"
    )

    assert len(result["errors"]) == 1
    assert result["evidence"] == []

    # Verify that the original state remains unchanged.
    assert state["search_call_count"] == 0
    assert state["research_tasks"][0].status == TaskStatus.PENDING