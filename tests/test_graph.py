
from unittest.mock import patch

from research_agent.graph import build_graph
from research_agent.models import ResearchTask
from research_agent.state import initialize_state


def test_graph_execution():
    state = initialize_state("What is RAG?")

    fake_task = ResearchTask(
        query="RAG architecture",
        objective="Understand how RAG works",
    )

    with patch(
        "research_agent.graph.planner_node",
        return_value={
            "research_tasks": [fake_task],
            "llm_call_count": 1,
        },
    ) as fake_planner:
        graph = build_graph()
        result = graph.invoke(state)

    fake_planner.assert_called_once()

    assert result["question"] == "What is RAG?"
    assert len(result["research_tasks"]) == 1
    assert result["research_tasks"][0].query == "RAG architecture"
    assert result["llm_call_count"] == 1
    assert result["evidence"] == []
