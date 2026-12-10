from unittest.mock import patch

from research_agent.graph import build_graph
from research_agent.models import (
    ResearchTask,
    TaskStatus,
    EvaluationResult,
)
from research_agent.state import initialize_state


def test_graph_execution():
    """Verify that research stops when sufficient evidence is collected."""

    # Initialize the research state.
    state = initialize_state("What is RAG?")

    # Create a fake research task for the planner.
    fake_task = ResearchTask(
        query="RAG architecture",
        objective="Understand how RAG works",
    )

    # Simulate a successful Tavily search response.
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

    # Simulate an evaluation with sufficient evidence.
    fake_evaluation = EvaluationResult(
        is_sufficient=True,
        coverage_score=0.90,
        missing_information=[],
        critical_missing_information=[],
        conflicting_information=[],
        suggested_queries=[],
        reasoning="The research objective is adequately supported.",
    )

    # Mock external dependencies to avoid real API requests.
    with patch(
        "research_agent.graph.planner_node",
        return_value={
            "research_tasks": [fake_task],
            "llm_call_count": 1,
        },
    ) as fake_planner, patch(
        "research_agent.nodes.researcher.search_web",
        return_value=fake_response,
    ) as fake_search, patch(
        "research_agent.nodes.evaluator.get_llm",
    ) as fake_llm, patch(
        "research_agent.graph.reporter_node",
        return_value={
            "final_report": "# Test Research Report",
            "report_path": "reports/test_report.md",
            "llm_call_count": 3,
        },
    ) as fake_reporter:

        # Configure the mocked evaluator LLM response.
        fake_invoke = (
            fake_llm.return_value
            .with_structured_output.return_value.invoke
        )
        fake_invoke.return_value = fake_evaluation

        # Build and execute the complete research workflow.
        graph = build_graph()
        result = graph.invoke(state)

    # Verify that each component executed exactly once.
    fake_planner.assert_called_once()
    fake_search.assert_called_once_with("RAG architecture")
    fake_invoke.assert_called_once()

    # Verify that the original research question is preserved.
    assert result["question"] == "What is RAG?"

    # Verify successful research task completion.
    assert len(result["research_tasks"]) == 1
    assert result["research_tasks"][0].query == "RAG architecture"
    assert result["research_tasks"][0].status == TaskStatus.COMPLETED

    # Verify resource consumption.
    assert result["llm_call_count"] == 3
    assert result["search_call_count"] == 1
    assert result["iteration_count"] == 1

    # Verify collected evidence.
    assert len(result["evidence"]) == 1
    assert result["evidence"][0].title == "RAG Architecture"

    # Verify successful evaluation and termination.
    assert result["evaluation"].is_sufficient is True
    assert result["termination_reason"] == "evidence_sufficient"
    assert result["errors"] == []

    # Verify successful report generation.
    fake_reporter.assert_called_once()

    assert result["final_report"] == "# Test Research Report"
    assert result["report_path"] == "reports/test_report.md"

def test_graph_iterative_research():
    """Verify that the agent performs additional research automatically."""

    state = initialize_state("Is Agentic AI safe for healthcare?")

    # Create the initial research task.
    initial_task = ResearchTask(
        query="Agentic AI healthcare benefits",
        objective="Investigate healthcare benefits",
    )

    # Simulate search results for two research rounds.
    search_responses = [
        {
            "results": [
                {
                    "title": "Healthcare AI Benefits",
                    "url": "https://example.com/benefits",
                    "content": "AI improves healthcare productivity.",
                    "score": 0.9,
                }
            ]
        },
        {
            "results": [
                {
                    "title": "Patient Safety Risks",
                    "url": "https://example.com/safety",
                    "content": "AI requires human oversight to reduce risks.",
                    "score": 0.9,
                }
            ]
        },
    ]

    # First evaluation identifies missing critical information.
    first_evaluation = EvaluationResult(
        is_sufficient=False,
        coverage_score=0.60,
        missing_information=["Patient safety risks"],
        critical_missing_information=["Patient safety risks"],
        conflicting_information=[],
        suggested_queries=["AI patient safety risks"],
        reasoning="Critical safety information is missing.",
    )

    # Second evaluation confirms sufficient evidence.
    second_evaluation = EvaluationResult(
        is_sufficient=True,
        coverage_score=0.95,
        missing_information=[],
        critical_missing_information=[],
        conflicting_information=[],
        suggested_queries=[],
        reasoning="All critical research objectives are supported.",
    )

    # Mock external dependencies for both research rounds.
    with patch(
        "research_agent.graph.planner_node",
        return_value={
            "research_tasks": [initial_task],
            "llm_call_count": 1,
        },
    ) as fake_planner, patch(
        "research_agent.nodes.researcher.search_web",
        side_effect=search_responses,
    ) as fake_search, patch(
        "research_agent.nodes.evaluator.get_llm",
    ) as fake_llm, patch(
        "research_agent.graph.reporter_node",
        return_value={
            "final_report": "# Iterative Research Report",
            "report_path": "reports/iterative_report.md",
            "llm_call_count": 4,
        },
    ) as fake_reporter:

        # Return a different evaluation after each research round.
        fake_invoke = (
            fake_llm.return_value
            .with_structured_output.return_value.invoke
        )

        fake_invoke.side_effect = [
            first_evaluation,
            second_evaluation,
        ]

        # Execute the complete iterative workflow.
        graph = build_graph()
        result = graph.invoke(state)

    # Verify that planning happens only once.
    fake_planner.assert_called_once()

    # Verify that two searches and evaluations were performed.
    assert fake_search.call_count == 2
    assert fake_invoke.call_count == 2

    # Verify that the follow-up query was actually searched.
    assert fake_search.call_args_list[1].args == (
        "AI patient safety risks",
    )

    # Verify resource consumption across both rounds.
    assert result["iteration_count"] == 2
    assert result["search_call_count"] == 2
    assert result["llm_call_count"] == 4

    # Verify that evidence from both rounds is preserved.
    assert len(result["evidence"]) == 2
    assert len(result["research_tasks"]) == 2

    # Verify that both research tasks are completed.
    assert all(
        task.status == TaskStatus.COMPLETED
        for task in result["research_tasks"]
    )

    # Verify successful termination after resolving critical gaps.
    assert result["evaluation"].is_sufficient is True
    assert result["evaluation"].critical_missing_information == []
    assert result["termination_reason"] == "evidence_sufficient"
    assert result["errors"] == []

    # Verify report generation after iterative research.
    fake_reporter.assert_called_once()
    
    assert result["final_report"] == "# Iterative Research Report"
    assert result["report_path"] == "reports/iterative_report.md"

def test_graph_iteration_limit():
    """Verify that research stops when the iteration limit is reached."""

    state = initialize_state("What are the risks of Agentic AI?")

    # Create the initial research task.
    initial_task = ResearchTask(
        query="Agentic AI risks",
        objective="Identify major risks",
    )

    # Simulate a successful search response.
    fake_response = {
        "results": [
            {
                "title": "Agentic AI Risks",
                "url": "https://example.com/risks",
                "content": "Autonomous AI systems introduce security risks.",
                "score": 0.9,
            }
        ]
    }

    # Simulate an evaluator that always requests more research.
    fake_evaluation = EvaluationResult(
        is_sufficient=False,
        coverage_score=0.95,
        missing_information=["Privacy risks"],
        critical_missing_information=["Privacy risks"],
        conflicting_information=[],
        suggested_queries=["Agentic AI privacy risks"],
        reasoning="Critical privacy information is still missing.",
    )

    # Mock external dependencies and the iteration limit.
    with patch(
        "research_agent.graph.planner_node",
        return_value={
            "research_tasks": [initial_task],
            "llm_call_count": 1,
        },
    ), patch(
        "research_agent.nodes.researcher.search_web",
        return_value=fake_response,
    ) as fake_search, patch(
        "research_agent.nodes.evaluator.get_llm",
    ) as fake_llm, patch(
        "research_agent.routing.get_settings",
    ) as fake_settings, patch(
        "research_agent.graph.reporter_node",
        return_value={
            "final_report": "# Incomplete Research Report",
            "report_path": "reports/incomplete_report.md",
            "llm_call_count": 4,
        },
    ) as fake_reporter:

        # Allow a maximum of two research rounds.
        fake_settings.return_value.max_iterations = 2
        fake_settings.return_value.max_execution_time = 300
        fake_settings.return_value.max_search_calls = 15
        fake_settings.return_value.max_llm_calls = 20

        # Return insufficient evidence after every evaluation.
        fake_invoke = (
            fake_llm.return_value
            .with_structured_output.return_value.invoke
        )
        fake_invoke.return_value = fake_evaluation

        graph = build_graph()
        result = graph.invoke(state)

    # Verify that research stops after exactly two rounds.
    assert result["iteration_count"] == 2
    assert fake_search.call_count == 2
    assert fake_invoke.call_count == 2

    # Verify resource consumption.
    assert result["search_call_count"] == 2
    assert result["llm_call_count"] == 4

    # Verify that unresolved information is preserved.
    assert result["evaluation"].is_sufficient is False
    assert result["evaluation"].critical_missing_information == [
        "Privacy risks"
    ]

    # Verify that the iteration limit overrides further research.
    assert result["termination_reason"] == "iteration_limit_reached"

    # Verify report generation despite incomplete research.
    fake_reporter.assert_called_once()
    
    assert result["final_report"] == "# Incomplete Research Report"
    assert result["report_path"] == "reports/incomplete_report.md"