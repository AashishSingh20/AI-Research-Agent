from unittest.mock import Mock, patch

import pytest
from research_agent.config import Settings

from research_agent.models import ResearchPlan, PlannedTask
from research_agent.nodes.planner import planner_node
from research_agent.state import initialize_state




@pytest.fixture(autouse=True)
def fixed_settings(monkeypatch):
    """Use validated, predictable settings for all planner tests."""
    settings = Settings(
        _env_file=None,
        groq_api_key="test-key",
        tavily_api_key="test-key",
        llm_timeout=30.0,
        max_llm_calls=20,
        max_search_calls=15,
        max_execution_time=300,
        report_time_reserve=30,
        report_llm_reserve=1,
        max_retries=2,
        retry_base_delay=1.0,
        retry_max_delay=60.0,
        retry_jitter=0.0,
    )
    monkeypatch.setattr("research_agent.utils.retry.get_settings", lambda: settings)
    monkeypatch.setattr("research_agent.utils.budget.get_settings", lambda: settings)


def test_planner_generates_tasks():
    state = initialize_state("What is RAG?")

    fake_plan = ResearchPlan(
        tasks=[
            PlannedTask(
                query="RAG architecture",
                objective="Understand how RAG works",
            )
        ]
    )

    fake_llm = Mock()
    fake_llm.with_structured_output.return_value.invoke.return_value = fake_plan

    with patch(
        "research_agent.nodes.planner.get_llm",
        return_value=fake_llm,
    ):
        result = planner_node(state)

    assert len(result["research_tasks"]) == 1
    assert result["research_tasks"][0].query == "RAG architecture"
    assert result["llm_call_count"] == 1

    task = result["research_tasks"][0]

    assert task.objective == "Understand how RAG works"
    assert task.task_id
    assert task.status.value == "pending"

    assert state["research_tasks"] == []
    assert state["llm_call_count"] == 0

def test_planner_enforces_critical_tasks():
    """Ensure the planner never produces an entirely optional plan."""

    state = initialize_state("Is Agentic AI safe for healthcare?")

    # Simulate an LLM incorrectly marking all tasks as optional.
    mock_plan = ResearchPlan(
        tasks=[
            PlannedTask(
                query="AI patient safety",
                objective="Identify patient safety risks",
                is_critical=False,
            ),
            PlannedTask(
                query="AI data privacy",
                objective="Investigate privacy risks",
                is_critical=False,
            ),
        ]
    )

    # Replace the real LLM with a mock response.
    with patch("research_agent.nodes.planner.get_llm") as mock_llm:
        mock_llm.return_value.with_structured_output.return_value.invoke.return_value = (
            mock_plan
        )

        result = planner_node(state)

    # Verify that no research tasks were lost.
    assert len(result["research_tasks"]) == 2

    # Verify that Python marks every task as critical.
    assert all(
        task.is_critical
        for task in result["research_tasks"]
    )

    # Verify that the original LLM response remains unchanged.
    assert all(
        not task.is_critical
        for task in mock_plan.tasks
    )

@patch("research_agent.utils.retry.sleep")
def test_planner_recovers_after_temporary_failure(mock_sleep):
    """Ensure the planner retries after a temporary API failure."""

    state = initialize_state("What is RAG?")

    fake_plan = ResearchPlan(
        tasks=[
            PlannedTask(
                query="RAG architecture",
                objective="Understand how RAG works",
                is_critical=True,
            )
        ]
    )

    fake_llm = Mock()

    generator = fake_llm.with_structured_output.return_value

    # First attempt fails, second attempt succeeds.
    generator.invoke.side_effect = [
        ConnectionError("Connection failed"),
        fake_plan,
    ]

    with patch(
        "research_agent.nodes.planner.get_llm",
        return_value=fake_llm,
    ):
        result = planner_node(state)

    # Verify successful task generation.
    assert len(result["research_tasks"]) == 1
    assert result["research_tasks"][0].query == "RAG architecture"

    # Verify that both API attempts were counted.
    assert result["llm_call_count"] == 2
    assert generator.invoke.call_count == 2

    # Verify that one retry occurred.
    mock_sleep.assert_called_once()

    # Verify that the original state remains unchanged.
    assert state["llm_call_count"] == 0
    assert state["research_tasks"] == []

@patch("research_agent.utils.retry.sleep")
def test_planner_handles_permanent_failure(mock_sleep):
    """Ensure permanent failures do not trigger retries."""

    state = initialize_state("What is RAG?")

    fake_llm = Mock()
    generator = fake_llm.with_structured_output.return_value

    # Simulate an authentication failure.
    error = Exception("Invalid API key")
    error.status_code = 401

    generator.invoke.side_effect = error

    with patch(
        "research_agent.nodes.planner.get_llm",
        return_value=fake_llm,
    ):
        result = planner_node(state)

    # Verify that planning stopped safely.
    assert result["research_tasks"] == []
    assert result["termination_reason"] == "planning_failed"

    # Verify that the failed API attempt was counted.
    assert result["llm_call_count"] == 1

    # Verify that the failure was recorded.
    assert len(result["errors"]) == 1
    assert "Research planning failed" in result["errors"][0]

    # Verify that no retry occurred.
    generator.invoke.assert_called_once()
    mock_sleep.assert_not_called()

    # Verify that the original state remains unchanged.
    assert state["errors"] == []
    assert state["llm_call_count"] == 0

@patch("research_agent.utils.retry.sleep")
def test_planner_exhausts_retries(mock_sleep):
    """Ensure the planner stops after exhausting retries."""

    state = initialize_state("What is RAG?")


    fake_llm = Mock()
    generator = fake_llm.with_structured_output.return_value

    # Simulate a timeout on every API attempt.
    generator.invoke.side_effect = TimeoutError("Request timed out")

    with patch(
        "research_agent.nodes.planner.get_llm",
        return_value=fake_llm,
    ):
        result = planner_node(state)

    # Verify controlled failure.
    assert result["research_tasks"] == []
    assert result["termination_reason"] == "planning_failed"
    assert len(result["errors"]) == 1

    # Verify API attempts and retries.
    assert result["llm_call_count"] == 3
    assert generator.invoke.call_count == 3
    assert mock_sleep.call_count == 2

    # Verify that the original state remains unchanged.
    assert state["llm_call_count"] == 0
    assert state["errors"] == []

def test_planner_respects_llm_budget():
    """Ensure planning stops when the LLM budget is exhausted."""


    state = initialize_state("What is RAG?")

    # Simulate an exhausted LLM budget.
    state["llm_call_count"] = 20

    fake_llm = Mock()
    generator = fake_llm.with_structured_output.return_value

    with patch(
        "research_agent.nodes.planner.get_llm",
        return_value=fake_llm,
    ) as mock_get_llm:
        result = planner_node(state)

    # Verify controlled failure.
    assert result["research_tasks"] == []
    assert result["termination_reason"] == "llm_budget_exhausted"
    assert result.get("errors", []) == []

    # Verify that the call counter did not increase.
    assert result["llm_call_count"] == 20

    # Verify that no additional API request was made.
    generator.invoke.assert_not_called()
    mock_get_llm.assert_not_called()

@patch("research_agent.utils.budget.monotonic")
def test_planner_respects_time_budget(mock_time):
    """Ensure planning stops when the execution time is exhausted."""


    state = initialize_state("What is RAG?")

    # Simulate 300 seconds of elapsed execution time.
    mock_time.return_value = state["start_time"] + 300

    fake_llm = Mock()
    generator = fake_llm.with_structured_output.return_value

    with patch(
        "research_agent.nodes.planner.get_llm",
        return_value=fake_llm,
    ) as mock_get_llm:
        result = planner_node(state)

    # Verify controlled failure.
    assert result["research_tasks"] == []
    assert result["termination_reason"] == "execution_time_exceeded"
    assert result.get("errors", []) == []

    # Verify that no API requests were made.
    assert result["llm_call_count"] == 0
    generator.invoke.assert_not_called()
    mock_get_llm.assert_not_called()

@patch("research_agent.nodes.planner.get_llm")
def test_planner_initialization_failure(mock_get_llm):
    """Ensure LLM initialization failures are handled safely."""

    state = initialize_state("What is RAG?")

    # Simulate a failure while creating the LLM client.
    mock_get_llm.side_effect = ValueError("Invalid configuration")

    result = planner_node(state)

    # Verify controlled failure.
    assert result["research_tasks"] == []
    assert result["termination_reason"] == "planning_failed"

    # No LLM request should have been made.
    assert result["llm_call_count"] == 0

    # Verify that the error was recorded.
    assert len(result["errors"]) == 1
    assert result["errors"][0] == (
        "Planner initialization failed: ValueError"
    )

    # Verify that initialization was attempted only once.
    mock_get_llm.assert_called_once()

    # Verify that the original state remains unchanged.
    assert state["errors"] == []
    assert state["termination_reason"] is None

@patch("research_agent.nodes.planner.get_llm")
def test_planner_structured_output_failure(mock_get_llm):
    """Ensure structured output setup failures are handled safely."""

    state = initialize_state("What is RAG?")

    fake_llm = mock_get_llm.return_value

    # Simulate a failure during structured output configuration.
    fake_llm.with_structured_output.side_effect = ValueError(
        "Unsupported structured output configuration"
    )

    result = planner_node(state)

    # Verify controlled failure.
    assert result["research_tasks"] == []
    assert result["termination_reason"] == "planning_failed"

    # No LLM request should be counted.
    assert result["llm_call_count"] == 0

    # Verify error recording.
    assert len(result["errors"]) == 1
    assert result["errors"][0] == (
        "Planner initialization failed: ValueError"
    )

    # Verify that both setup operations were attempted once.
    mock_get_llm.assert_called_once()
    fake_llm.with_structured_output.assert_called_once()

    # Verify that the original state remains unchanged.
    assert state["errors"] == []
    assert state["llm_call_count"] == 0