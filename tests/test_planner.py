from unittest.mock import Mock, patch

from research_agent.models import ResearchPlan, PlannedTask
from research_agent.nodes.planner import planner_node
from research_agent.state import initialize_state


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