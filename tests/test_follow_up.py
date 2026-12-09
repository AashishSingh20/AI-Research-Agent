from research_agent.models import EvaluationResult, TaskStatus
from research_agent.nodes.follow_up import follow_up_node
from research_agent.state import initialize_state

from research_agent.models import EvaluationResult, ResearchTask, TaskStatus
from unittest.mock import patch
from types import SimpleNamespace
from copy import deepcopy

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
        "research_agent.nodes.follow_up.get_settings"
    ) as mock_settings:

        mock_settings.return_value = SimpleNamespace(
            max_search_calls=15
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

    assert result == {}

def test_follow_up_missing_evaluation():
    state = initialize_state("What is Agentic AI?")

    assert state["evaluation"] is None

    result = follow_up_node(state)

    assert result == {}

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
        "research_agent.nodes.follow_up.get_settings"
    ) as mock_settings:

        mock_settings.return_value = SimpleNamespace(
            max_search_calls=15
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
    assert task.status == TaskStatus.PENDING
    assert task.is_critical is True

    # Verify that the original state remains unchanged.
    assert state["research_tasks"] == []