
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
