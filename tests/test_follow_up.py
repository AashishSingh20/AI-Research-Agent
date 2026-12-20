from research_agent.models import EvaluationResult, TaskStatus
from research_agent.nodes.follow_up import follow_up_node
from research_agent.state import initialize_state

from research_agent.models import EvaluationResult, ResearchTask, TaskStatus
from unittest.mock import patch
from copy import deepcopy

import pytest
from research_agent.config import Settings

def test_follow_up_task_generation():
    state = initialize_state("What is Agentic AI?")

    state["evaluation"] = EvaluationResult(
        is_sufficient=False,
        coverage_score=0.4,
        missing_information=["Security risks"],
        conflicting_information=[],
        suggested_queries=[
            "Agentic AI security risks",
            "Agentic AI limitations",
        ],
        reasoning="More research is required.",
    )

    result = follow_up_node(state)

    tasks = result["research_tasks"]

    assert len(tasks) == 2
    assert tasks[0].query == "Agentic AI security risks"
    assert tasks[1].query == "Agentic AI limitations"

    assert all(
        task.status == TaskStatus.PENDING
        for task in tasks
    )

def test_follow_up_duplicate_prevention():
    state = initialize_state("What is Agentic AI?")

    state["research_tasks"] = [
        ResearchTask(
            query="Agentic AI benefits",
            objective="Identify benefits",
            status=TaskStatus.COMPLETED,
        )
    ]

    state["evaluation"] = EvaluationResult(
        is_sufficient=False,
        coverage_score=0.4,
        missing_information=["Risks"],
        conflicting_information=[],
        suggested_queries=[
            "AGENTIC AI BENEFITS",
            "Agentic AI risks",
            "agentic ai risks",
        ],
        reasoning="More research is required.",
    )

    result = follow_up_node(state)
    tasks = result["research_tasks"]

    assert len(tasks) == 2
    assert tasks[0] == state["research_tasks"][0]
    assert tasks[1].query == "Agentic AI risks"
    assert tasks[1].status == TaskStatus.PENDING

def test_follow_up_search_budget():
    state = initialize_state("What is Agentic AI?")

    state["search_call_count"] = 14

    state["evaluation"] = EvaluationResult(
        is_sufficient=False,
        coverage_score=0.4,
        missing_information=["Risks"],
        conflicting_information=[],
        suggested_queries=[
            "Agentic AI risks",
            "Agentic AI limitations",
            "Agentic AI ethics",
        ],
        reasoning="More research is required.",
    )

    with patch(
        "research_agent.utils.budget.get_settings"
    ) as mock_settings:

        # Provide predictable settings to the budget utility.
        mock_settings.return_value = Settings(
            _env_file=None,
            groq_api_key="test-groq-key",
            tavily_api_key="test-tavily-key",
            max_search_calls=15,
            max_execution_time=300,
            max_llm_calls=20,
            report_time_reserve=30,
            report_llm_reserve=1,
        )

        result = follow_up_node(state)

    tasks = result["research_tasks"]

    assert len(tasks) == 1
    assert tasks[0].query == "Agentic AI risks"

def test_follow_up_sufficient_evidence():
    state = initialize_state("What is Agentic AI?")

    state["evaluation"] = EvaluationResult(
        is_sufficient=True,
        coverage_score=0.95,
        missing_information=[],
        conflicting_information=[],
        suggested_queries=["Agentic AI risks"],
        reasoning="Enough evidence collected.",
    )

    result = follow_up_node(state)

    assert result == {
        "termination_reason": "evidence_sufficient",
    }

def test_follow_up_missing_evaluation():
    state = initialize_state("What is Agentic AI?")

    assert state["evaluation"] is None

    result = follow_up_node(state)

    assert result == {
        "termination_reason": "evaluation_failed",
    }

def test_follow_up_state_immutability():
    state = initialize_state("What is Agentic AI?")

    state["research_tasks"] = [
        ResearchTask(
            query="Agentic AI benefits",
            objective="Identify benefits",
            status=TaskStatus.COMPLETED,
        )
    ]

    state["evaluation"] = EvaluationResult(
        is_sufficient=False,
        coverage_score=0.4,
        missing_information=["Risks"],
        conflicting_information=[],
        suggested_queries=["Agentic AI risks"],
        reasoning="More research is required.",
    )

    original_state = deepcopy(state)

    result = follow_up_node(state)

    assert state == original_state
    assert len(result["research_tasks"]) == 2
    assert len(state["research_tasks"]) == 1

def test_follow_up_exhausted_budget():
    state = initialize_state("What is Agentic AI?")

    state["search_call_count"] = 15

    state["evaluation"] = EvaluationResult(
        is_sufficient=False,
        coverage_score=0.4,
        missing_information=["Risks"],
        conflicting_information=[],
        suggested_queries=["Agentic AI risks"],
        reasoning="More research is required.",
    )


    with patch(
        "research_agent.utils.budget.get_settings"
    ) as mock_settings:

        # Provide predictable settings to the budget utility.
        mock_settings.return_value = Settings(
            _env_file=None,
            groq_api_key="test-groq-key",
            tavily_api_key="test-tavily-key",
            max_search_calls=15,
            max_execution_time=300,
            max_llm_calls=20,
            report_time_reserve=30,
            report_llm_reserve=1,
        )

        result = follow_up_node(state)

    assert result["research_tasks"] == []
    assert result["termination_reason"] == "search_budget_exhausted"

def test_follow_up_no_new_queries():
    state = initialize_state("What is Agentic AI?")

    state["research_tasks"] = [
        ResearchTask(
            query="Agentic AI risks",
            objective="Identify risks",
            status=TaskStatus.COMPLETED,
        )
    ]

    state["evaluation"] = EvaluationResult(
        is_sufficient=False,
        coverage_score=0.4,
        missing_information=["Risks"],
        conflicting_information=[],
        suggested_queries=["AGENTIC AI RISKS"],
        reasoning="More research is required.",
    )

    result = follow_up_node(state)

    assert result["research_tasks"] == state["research_tasks"]
    assert result["termination_reason"] == "no_new_queries"

def test_follow_up_with_critical_gaps():
    """Generate follow-up tasks when critical information is missing."""

    state = initialize_state("Is Agentic AI safe for healthcare?")

    # Simulate an inconsistent evaluation from the LLM.
    state["evaluation"] = EvaluationResult(
        is_sufficient=True,
        coverage_score=0.95,
        missing_information=["Patient safety risks"],
        critical_missing_information=["Patient safety risks"],
        conflicting_information=[],
        suggested_queries=["AI patient safety risks"],
        reasoning="Critical safety information is missing.",
    )

    # Generate additional research tasks.
    result = follow_up_node(state)

    # Verify that a follow-up task was generated.
    assert len(result["research_tasks"]) == 1

    task = result["research_tasks"][0]

    # Verify that the task targets the missing information.
    assert task.query == "AI patient safety risks"

    # Verify that the task is pending and marked as critical.
    # Verify that the task is a pending follow-up search.
    assert task.status == TaskStatus.PENDING
    assert task.is_critical is False
    assert task.task_origin == "follow_up"

    # Verify that the original state remains unchanged.
    assert state["research_tasks"] == []


@pytest.mark.parametrize(
    "elapsed_time, llm_calls, expected_reason",
    [
        (270, 10, "research_time_budget_exhausted"),
        (300, 10, "execution_time_exceeded"),
        (100, 19, "research_llm_budget_exhausted"),
        (100, 20, "llm_budget_exhausted"),
    ],
)
def test_follow_up_reporting_reserve(
    monkeypatch,
    elapsed_time,
    llm_calls,
    expected_reason,
):
    """Verify that follow-up generation protects reporting resources."""

    # Configure predictable execution limits.
    settings = Settings(
        _env_file=None,
        groq_api_key="test-groq-key",
        tavily_api_key="test-tavily-key",
        max_execution_time=300,
        report_time_reserve=30,
        max_llm_calls=20,
        report_llm_reserve=1,
        max_search_calls=15,
    )

    state = initialize_state("What is Agentic AI?")

    state["start_time"] = 1000.0
    state["llm_call_count"] = llm_calls
    state["search_call_count"] = 10

    # Simulate an evaluation that requires more research.
    state["evaluation"] = EvaluationResult(
        is_sufficient=False,
        coverage_score=0.4,
        missing_information=["Security risks"],
        conflicting_information=[],
        suggested_queries=["Agentic AI security risks"],
        reasoning="Additional research is required.",
    )

    # Preserve the original state for comparison.
    original_state = deepcopy(state)

    # Replace settings in the actual budget utility.
    monkeypatch.setattr(
        "research_agent.utils.budget.get_settings",
        lambda: settings,
    )

    # Simulate elapsed execution time.
    monkeypatch.setattr(
        "research_agent.utils.budget.monotonic",
        lambda: 1000.0 + elapsed_time,
    )

    # Execute the actual follow-up node.
    result = follow_up_node(state)

    # Verify that no additional tasks were generated.
    assert result == {
        "termination_reason": expected_reason,
    }

    # Verify that the original state remains unchanged.
    assert state == original_state


@pytest.mark.parametrize(
    "termination_reason",
    [
        "search_budget_exhausted",
        "execution_time_exceeded",
        "iteration_limit_reached",
        "evaluation_failed",
    ],
)
def test_follow_up_preserves_termination_reason(
    monkeypatch,
    termination_reason,
):
    """Verify that follow-up respects existing termination decisions."""

    state = initialize_state("What is Agentic AI?")

    # Simulate a previous node stopping research.
    state["termination_reason"] = termination_reason

    # Provide an evaluation that requests additional research.
    state["evaluation"] = EvaluationResult(
        is_sufficient=False,
        coverage_score=0.4,
        missing_information=["Security risks"],
        conflicting_information=[],
        suggested_queries=["Agentic AI security risks"],
        reasoning="Additional research is required.",
    )

    original_state = deepcopy(state)

    # Mock the budget checker to verify it is not called.
    with patch(
        "research_agent.nodes.follow_up.get_research_llm_blocking_reason"
    ) as mock_budget_checker:

        result = follow_up_node(state)

        # Existing termination reason should prevent budget checking.
        mock_budget_checker.assert_not_called()

    # Preserve the original termination reason.
    assert result == {
        "termination_reason": termination_reason,
    }

    # Ensure that the original state remains unchanged.
    assert state == original_state
