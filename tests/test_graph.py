import json
from unittest.mock import patch

from research_agent.graph import build_graph
from research_agent.models import (
    ResearchTask,
    TaskStatus,
    EvaluationResult,
    RawEvaluationResult,
    ObjectiveAssessment,
    CriticalGapResolution,
)
from research_agent.state import initialize_state

import pytest
from research_agent.config import Settings

def build_mock_evaluation(prompt, task, *, status, is_sufficient,
                          gaps, queries, reasoning, source_titles):
    """Build a raw LLM response using source IDs actually in the prompt."""
    evidence = json.loads(prompt.split("\nCollected evidence:\n", 1)[1])
    source_ids = [
        source["source_id"] for source in evidence
        if source["title"] in source_titles
    ]
    assert source_ids, "Expected supporting evidence in evaluator prompt"
    return RawEvaluationResult(
        objective_assessments=[ObjectiveAssessment(
            task_id=task.task_id,
            status=status,
            supporting_source_ids=source_ids,
            reasoning=reasoning,
        )],
        is_sufficient=is_sufficient,
        missing_information=gaps,
        critical_missing_information=gaps,
        conflicting_information=[],
        suggested_queries=queries,
        reasoning=reasoning,
    )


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
        fake_invoke.side_effect = lambda prompt, timeout: build_mock_evaluation(
            prompt, fake_task, status="adequate", is_sufficient=True,
            gaps=[], queries=[],
            reasoning="The research objective is adequately supported.",
            source_titles={"RAG Architecture"},
        )

        # Build and execute the complete research workflow.
        graph = build_graph()
        result = graph.invoke(state)

    # Verify that each component executed exactly once.
    fake_planner.assert_called_once()
    fake_search.assert_called_once_with("RAG architecture", timeout=30)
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
    assert result["evaluation"].coverage_score == 1.0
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

        def evaluate_round(prompt, timeout):
            second_round = fake_invoke.call_count == 2
            evaluation = build_mock_evaluation(
                prompt,
                initial_task,
                status="adequate",
                is_sufficient=second_round,
                gaps=[] if second_round else [
                    "Patient safety risks"
                ],
                queries=[] if second_round else [
                    "AI patient safety risks"
                ],
                reasoning=(
                    "All critical research requirements are supported."
                    if second_round
                    else "Critical safety information is missing."
                ),
                source_titles={"Healthcare AI Benefits"},
            )
            if second_round:
                evidence = json.loads(
                    prompt.split(
                        "\nCollected evidence:\n", 1
                    )[1]
                )
                safety_source_ids = [
                    source["source_id"]
                    for source in evidence
                    if source["title"] == "Patient Safety Risks"
                ]
                assert safety_source_ids
                assert "Patient safety risks" in prompt.split(
                    "\nPreviously unresolved critical gaps:\n", 1
                )[1].split("\nCollected evidence:\n", 1)[0]
                evaluation.resolved_critical_gaps = [
                    CriticalGapResolution(
                        gap="Patient safety risks",
                        supporting_source_ids=safety_source_ids,
                        reasoning=(
                            "The new evidence addresses patient "
                            "safety through human oversight."
                        ),
                    )
                ]
            return evaluation
        
        fake_invoke.side_effect = evaluate_round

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
    assert result["research_tasks"][1].task_origin == "follow_up"
    assert result["research_tasks"][1].is_critical is False
    assert len(result["evaluation"].objective_assessments) == 1

    # Verify that both research tasks are completed.
    assert all(
        task.status == TaskStatus.COMPLETED
        for task in result["research_tasks"]
    )

    # Verify successful termination after resolving critical gaps.
    assert result["evaluation"].coverage_score == 1.0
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
        fake_invoke.side_effect = lambda prompt, timeout: build_mock_evaluation(
            prompt, initial_task, status="partially_adequate",
            is_sufficient=False, gaps=["Privacy risks"],
            queries=["Agentic AI privacy risks"],
            reasoning="Critical privacy information is still missing.",
            source_titles={"Agentic AI Risks"},
        )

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
    assert result["evaluation"].coverage_score == 0.5
    assert result["evaluation"].critical_missing_information == [
        "Identify major risks",
        "Privacy risks"
    ]

    # Verify that the iteration limit overrides further research.
    assert result["termination_reason"] == "iteration_limit_reached"

    # Verify report generation despite incomplete research.
    fake_reporter.assert_called_once()
    
    assert result["final_report"] == "# Incomplete Research Report"
    assert result["report_path"] == "reports/incomplete_report.md"

def test_graph_planner_failure():
    """Verify that failed planning skips unnecessary research nodes."""

    state = initialize_state("What is RAG?")

    # Simulate a failed planner.
    with patch(
        "research_agent.graph.planner_node",
        return_value={
            "research_tasks": [],
            "llm_call_count": 1,
            "errors": ["Research planning failed: Exception"],
            "termination_reason": "planning_failed",
        },
    ) as fake_planner, patch(
        "research_agent.graph.researcher_node",
    ) as fake_researcher, patch(
        "research_agent.graph.evaluator_node",
    ) as fake_evaluator, patch(
        "research_agent.graph.follow_up_node",
    ) as fake_follow_up, patch(
        "research_agent.graph.reporter_node",
        return_value={
            "final_report": "# Fallback Research Report",
            "report_path": "reports/fallback_report.md",
        },
    ) as fake_reporter:

        # Build and execute the graph.
        graph = build_graph()
        result = graph.invoke(state)

    # Verify that planning was attempted.
    fake_planner.assert_called_once()

    # Verify that unnecessary nodes were skipped.
    fake_researcher.assert_not_called()
    fake_evaluator.assert_not_called()
    fake_follow_up.assert_not_called()

    # Verify that the reporter was executed.
    fake_reporter.assert_called_once()

    # Verify resource consumption.
    assert result["llm_call_count"] == 1
    assert result["search_call_count"] == 0
    assert result["iteration_count"] == 0

    # Verify that failure information is preserved.
    assert result["termination_reason"] == "planning_failed"
    assert len(result["errors"]) == 1
    assert result["research_tasks"] == []
    assert result["evidence"] == []

    # Verify the report output.
    assert result["final_report"] == "# Fallback Research Report"
    assert result["report_path"] == "reports/fallback_report.md"


@pytest.mark.parametrize(
    "elapsed_time, search_calls, llm_calls, expected_reason",
    [
        (100, 15, 2, "search_budget_exhausted"),
        (100, 1, 19, "research_llm_budget_exhausted"),
        (100, 1, 20, "llm_budget_exhausted"),
        (270, 1, 2, "research_time_budget_exhausted"),
        (300, 1, 2, "execution_time_exceeded"),
    ],
)
def test_graph_budget_termination(
    monkeypatch,
    elapsed_time,
    search_calls,
    llm_calls,
    expected_reason,
):
    """Verify that exhausted budgets route execution to the reporter."""

    # Configure predictable execution limits.
    settings = Settings(
        _env_file=None,
        groq_api_key="test-groq-key",
        tavily_api_key="test-tavily-key",
        max_execution_time=300,
        max_iterations=3,
        max_search_calls=15,
        max_llm_calls=20,
        report_time_reserve=30,
        report_llm_reserve=1,
    )

    state = initialize_state("What is Agentic AI?")
    state["start_time"] = 1000.0

    initial_task = ResearchTask(
        query="Agentic AI definition",
        objective="Understand Agentic AI",
    )

    # Simulate an evaluation requesting additional research.
    evaluation = EvaluationResult(
        is_sufficient=False,
        coverage_score=0.4,
        missing_information=["Security risks"],
        critical_missing_information=["Security risks"],
        conflicting_information=[],
        suggested_queries=["Agentic AI security risks"],
        reasoning="Additional research is required.",
    )

    # Ensure routing and budget utilities use identical settings.
    for module in ("routing", "utils.budget"):
        monkeypatch.setattr(
            f"research_agent.{module}.get_settings",
            lambda: settings,
        )

    # Simulate elapsed execution time.
    for module in ("routing", "utils.budget"):
        monkeypatch.setattr(
            f"research_agent.{module}.monotonic",
            lambda: 1000.0 + elapsed_time,
        )

    # Simulate node outputs while preserving actual graph routing.
    with (
        patch(
            "research_agent.graph.planner_node",
            return_value={
                "research_tasks": [initial_task],
                "llm_call_count": 1,
            },
        ) as fake_planner,
        patch(
            "research_agent.graph.researcher_node",
            return_value={
                "research_tasks": [
                    initial_task.model_copy(
                        update={"status": TaskStatus.COMPLETED}
                    )
                ],
                "search_call_count": search_calls,
                "iteration_count": 1,
            },
        ) as fake_researcher,
        patch(
            "research_agent.graph.evaluator_node",
            return_value={
                "evaluation": evaluation,
                "llm_call_count": llm_calls,
            },
        ) as fake_evaluator,
        patch(
            "research_agent.graph.follow_up_node",
        ) as fake_follow_up,
        patch(
            "research_agent.graph.reporter_node",
            return_value={
                "final_report": "# Incomplete Research Report",
            },
        ) as fake_reporter,
    ):
        # Build and execute the actual LangGraph workflow.
        graph = build_graph()
        result = graph.invoke(state)

        # Verify that the initial research round executed.
        fake_planner.assert_called_once()
        fake_researcher.assert_called_once()
        fake_evaluator.assert_called_once()

        # Additional research must not be scheduled.
        fake_follow_up.assert_not_called()

        # Execution must reach the reporter.
        fake_reporter.assert_called_once()

    # Verify that the correct termination reason is preserved.
    assert result["termination_reason"] == expected_reason

    # Verify that resource counters remain accurate.
    assert result["iteration_count"] == 1
    assert result["search_call_count"] == search_calls
    assert result["llm_call_count"] == llm_calls

    # Verify that unresolved information is preserved.
    assert result["evaluation"].is_sufficient is False
    assert result["evaluation"].critical_missing_information == [
        "Security risks"
    ]

    # Verify that the reporter output reaches the final state.
    assert result["final_report"] == "# Incomplete Research Report"


def test_graph_budget_expires_during_follow_up(monkeypatch):
    """Verify reporter routing when the budget expires during follow-up."""

    settings = Settings(
        _env_file=None,
        groq_api_key="test-groq-key",
        tavily_api_key="test-tavily-key",
        max_execution_time=300,
        max_iterations=3,
        max_search_calls=15,
        max_llm_calls=20,
        report_time_reserve=30,
        report_llm_reserve=1,
    )

    state = initialize_state("What is Agentic AI?")
    state["start_time"] = 1000.0

    initial_task = ResearchTask(
        query="Agentic AI definition",
        objective="Understand Agentic AI",
        status=TaskStatus.COMPLETED,
    )

    evaluation = EvaluationResult(
        is_sufficient=False,
        coverage_score=0.4,
        missing_information=["Security risks"],
        conflicting_information=[],
        suggested_queries=["Agentic AI security risks"],
        reasoning="Additional research is required.",
    )

    # Initially, 10 seconds of research time remain.
    current_time = 1260.0

    for module in ("routing", "utils.budget"):
        monkeypatch.setattr(
            f"research_agent.{module}.get_settings",
            lambda: settings,
        )

        monkeypatch.setattr(
            f"research_agent.{module}.monotonic",
            lambda: current_time,
        )

    # Import the actual follow-up implementation.
    from research_agent.nodes.follow_up import follow_up_node

    def delayed_follow_up(state):
        nonlocal current_time

        # Simulate a delay before follow-up execution.
        current_time = 1270.0

        # Execute the actual follow-up node.
        return follow_up_node(state)

    with (
        patch(
            "research_agent.graph.planner_node",
            return_value={
                "research_tasks": [initial_task],
                "llm_call_count": 1,
            },
        ),
        patch(
            "research_agent.graph.researcher_node",
            return_value={
                "search_call_count": 1,
                "iteration_count": 1,
            },
        ) as fake_researcher,
        patch(
            "research_agent.graph.evaluator_node",
            return_value={
                "evaluation": evaluation,
                "llm_call_count": 2,
            },
        ),
        patch(
            "research_agent.graph.follow_up_node",
            side_effect=delayed_follow_up,
        ) as fake_follow_up,
        patch(
            "research_agent.graph.reporter_node",
            return_value={
                "final_report": "# Incomplete Research Report",
            },
        ) as fake_reporter,
    ):
        graph = build_graph()
        result = graph.invoke(state)

        # Follow-up must execute exactly once.
        fake_follow_up.assert_called_once()

        # A second research round must not execute.
        fake_researcher.assert_called_once()

        # Execution must reach the reporter.
        fake_reporter.assert_called_once()

    assert (
        result["termination_reason"]
        == "research_time_budget_exhausted"
    )

    # No additional research tasks should be created.
    assert len(result["research_tasks"]) == 1

    # Resource counters must remain unchanged.
    assert result["iteration_count"] == 1
    assert result["search_call_count"] == 1
    assert result["llm_call_count"] == 2

    assert result["final_report"] == "# Incomplete Research Report"
