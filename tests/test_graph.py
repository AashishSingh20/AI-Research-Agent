from unittest.mock import patch

from research_agent.graph import build_graph
from research_agent.models import ResearchTask, TaskStatus
from research_agent.state import initialize_state


def test_graph_execution():
    # Initialize the research state.
    state = initialize_state("What is RAG?")

    # Create a fake task for the planner.
    fake_task = ResearchTask(
        query="RAG architecture",
        objective="Understand how RAG works",
    )

    # Create a fake Tavily search response.
    fake_response = {
        "results": [
            {
                "title": "RAG Architecture",
                "url": "https://example.com",
                "content": "RAG combines retrieval and generation.",
                "score": 0.9,
            }
        ]
    }

    # Replace the planner and web search with fake versions.
    with patch(
        "research_agent.graph.planner_node",
        return_value={
            "research_tasks": [fake_task],
            "llm_call_count": 1,
        },
    ) as fake_planner, patch(
        "research_agent.nodes.researcher.search_web",
        return_value=fake_response,
    ) as fake_search:

        # Build and execute the complete workflow.
        graph = build_graph()
        result = graph.invoke(state)

    # Verify that both components were called.
    fake_planner.assert_called_once()
    fake_search.assert_called_once_with("RAG architecture")

    # Verify the final state.
    assert result["question"] == "What is RAG?"
    assert len(result["research_tasks"]) == 1
    assert result["research_tasks"][0].query == "RAG architecture"
    assert result["research_tasks"][0].status == TaskStatus.COMPLETED
    assert result["llm_call_count"] == 1
    assert result["search_call_count"] == 1
    assert len(result["evidence"]) == 1
    assert result["evidence"][0].title == "RAG Architecture"
    assert result["errors"] == []