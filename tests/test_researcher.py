from research_agent.models import ResearchTask, TaskStatus
from research_agent.state import initialize_state
from research_agent.nodes.researcher import researcher_node


def test_successful_search(monkeypatch):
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
    def fake_search(query):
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
    result = researcher_node(state)

    # Verify the results.
    assert result["search_call_count"] == 1
    assert len(result["evidence"]) == 1
    assert result["research_tasks"][0].status == TaskStatus.COMPLETED
    assert result["errors"] == []

def test_search_failure(monkeypatch):
    # Create an initial research state.
    state = initialize_state("What is Agentic AI?")

    # Add a research task.
    state["research_tasks"] = [
        ResearchTask(
            query="Agentic AI definition",
            objective="Understand Agentic AI",
        )
    ]

    # Simulate a network timeout.
    def fake_search(query):
        raise TimeoutError("Request timed out")

    # Replace the real search function.
    monkeypatch.setattr(
        "research_agent.nodes.researcher.search_web",
        fake_search,
    )

    # Execute the researcher node.
    result = researcher_node(state)

    # Verify failure handling.
    assert result["search_call_count"] == 1
    assert result["evidence"] == []
    assert result["research_tasks"][0].status == TaskStatus.FAILED
    assert len(result["errors"]) == 1
    assert "TimeoutError" in result["errors"][0]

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
    def fake_search(query):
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
    def fake_search(query):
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

def test_search_budget_exhausted(monkeypatch):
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

    def fake_search(query):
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

    def fake_search(query):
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

    # Verify that only the pending task was executed.
    assert executed_queries == ["Agentic AI applications"]
    assert result["search_call_count"] == 1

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
    def fake_search(query):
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