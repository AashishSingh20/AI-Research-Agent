from unittest.mock import patch

from research_agent.models import EvaluationResult, ResearchTask
from research_agent.state import initialize_state
from research_agent.routing import get_termination_reason
import pytest

from research_agent.config import Settings

from research_agent.routing import (
    termination_check_node,
    route_after_termination_check,
    route_after_follow_up,
    route_after_planner,
)

@pytest.fixture(autouse=True)
def mock_routing_settings():
    """Use consistent settings for routing and budget tests."""

    settings = Settings(
        _env_file=None,
        groq_api_key="test-groq-key",
        max_iterations=3,
        max_execution_time=300,
        max_search_calls=15,
        max_llm_calls=20,
        report_time_reserve=30,
        report_llm_reserve=1,
    )

    with patch(
        "research_agent.routing.get_settings",
        return_value=settings,
    ), patch(
        "research_agent.utils.budget.get_settings",
        return_value=settings,
    ):
        yield settings

def test_termination_evidence_sufficient():
    """Stop research when evidence is sufficient and no critical gaps exist."""

    # Initialize a fresh research state.
    state = initialize_state("What is Agentic AI?")

    # Simulate a successful evaluation with no missing information.
    state["evaluation"] = EvaluationResult(
        is_sufficient=True,
        coverage_score=0.90,
        missing_information=[],
        critical_missing_information=[],
        conflicting_information=[],
        suggested_queries=[],
        reasoning="All major research objectives are supported.",
    )

    # Determine whether the research should terminate.
    reason = get_termination_reason(state)

    # Verify that research stops for the correct reason.
    assert reason == "evidence_sufficient"

def test_termination_with_critical_gaps():
    """Prevent successful termination when critical gaps remain."""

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

    # Check whether research should terminate.
    reason = get_termination_reason(state)

    # None indicates that no termination condition has been met.
    assert reason is None

def test_termination_iteration_limit():
    """Stop research when the maximum iteration limit is reached."""

    state = initialize_state("What is Agentic AI?")

    # Simulate an evaluation requesting additional research.
    state["evaluation"] = EvaluationResult(
        is_sufficient=False,
        coverage_score=0.70,
        missing_information=["Security risks"],
        critical_missing_information=["Security risks"],
        conflicting_information=[],
        suggested_queries=["Agentic AI security risks"],
        reasoning="Additional research is required.",
    )

    # Simulate three completed research rounds.
    state["iteration_count"] = 3

    reason = get_termination_reason(state)

    # Verify that execution limits override the LLM's decision.
    assert reason == "iteration_limit_reached"

def test_termination_search_budget():
    """Stop research when the web search budget is exhausted."""

    state = initialize_state("What is Agentic AI?")

    # Simulate an evaluation requesting additional research.
    state["evaluation"] = EvaluationResult(
        is_sufficient=False,
        coverage_score=0.80,
        missing_information=["Security risks"],
        critical_missing_information=["Security risks"],
        conflicting_information=[],
        suggested_queries=["Agentic AI security risks"],
        reasoning="Additional evidence is required.",
    )

    # Simulate exhaustion of the available search budget.
    state["search_call_count"] = 15

    reason = get_termination_reason(state)

    # Verify that the agent stops for the correct reason.
    assert reason == "search_budget_exhausted"

def test_termination_llm_budget():
    """Stop research when the LLM call budget is exhausted."""

    state = initialize_state("What is Agentic AI?")

    # Simulate an evaluation requesting additional research.
    state["evaluation"] = EvaluationResult(
        is_sufficient=False,
        coverage_score=0.80,
        missing_information=["Security risks"],
        critical_missing_information=["Security risks"],
        conflicting_information=[],
        suggested_queries=["Agentic AI security risks"],
        reasoning="Additional research is required.",
    )

    # Simulate exhaustion of the available LLM budget.
    state["llm_call_count"] = 20

    reason = get_termination_reason(state)

    # Verify that research stops for the correct reason.
    assert reason == "llm_budget_exhausted"

def test_termination_execution_time():
    """Stop research when the execution time limit is reached."""

    state = initialize_state("What is Agentic AI?")

    # Simulate an evaluation requesting additional research.
    state["evaluation"] = EvaluationResult(
        is_sufficient=False,
        coverage_score=0.80,
        missing_information=["Security risks"],
        critical_missing_information=["Security risks"],
        conflicting_information=[],
        suggested_queries=["Agentic AI security risks"],
        reasoning="Additional research is required.",
    )

    # Set a simulated research start time.
    state["start_time"] = 1000.0

    # Simulate the current clock value.
    with patch(
        "research_agent.utils.budget.monotonic",
        return_value=1301.0,
    ):
        reason = get_termination_reason(state)

    # Verify that research stops when the time limit is exceeded.
    assert reason == "execution_time_exceeded"

def test_termination_evaluation_failure():
    """Stop research when a valid evaluation is unavailable."""

    state = initialize_state("What is Agentic AI?")

    # Simulate an evaluator that failed to produce a result.
    state["evaluation"] = None

    reason = get_termination_reason(state)

    # Verify that research stops when evaluation is unavailable.
    assert reason == "evaluation_failed"

def test_termination_no_suggested_queries():
    """Stop research when no additional search queries are available."""

    state = initialize_state("What is Agentic AI?")

    # Simulate incomplete research without additional search queries.
    state["evaluation"] = EvaluationResult(
        is_sufficient=False,
        coverage_score=0.80,
        missing_information=["Security risks"],
        critical_missing_information=["Security risks"],
        conflicting_information=[],
        suggested_queries=[],
        reasoning="No additional search queries could be identified.",
    )

    reason = get_termination_reason(state)

    # Verify that research stops when no further queries exist.
    assert reason == "no_new_queries"

def test_termination_preserves_existing_reason():
    """Preserve a termination reason recorded by an earlier node."""

    state = initialize_state("What is Agentic AI?")

    # Simulate a termination reason recorded by the researcher.
    state["termination_reason"] = "search_budget_exhausted"

    # Simulate an evaluator that considers the evidence sufficient.
    state["evaluation"] = EvaluationResult(
        is_sufficient=True,
        coverage_score=0.95,
        missing_information=[],
        critical_missing_information=[],
        conflicting_information=[],
        suggested_queries=[],
        reasoning="The collected evidence is sufficient.",
    )

    # Determine the final termination reason.
    reason = get_termination_reason(state)

    # Verify that the existing termination reason is preserved.
    assert reason == "search_budget_exhausted"

def test_research_continuation():
    """Continue research when evidence is insufficient and budgets remain."""

    state = initialize_state("What is Agentic AI?")

    # Simulate incomplete research with additional search queries.
    state["evaluation"] = EvaluationResult(
        is_sufficient=False,
        coverage_score=0.60,
        missing_information=["Security risks"],
        critical_missing_information=["Security risks"],
        conflicting_information=[],
        suggested_queries=["Agentic AI security risks"],
        reasoning="Additional research is required.",
    )

    # Simulate resource consumption after the first research round.
    state["iteration_count"] = 1
    state["search_call_count"] = 3
    state["llm_call_count"] = 2

    reason = get_termination_reason(state)

    # No termination reason means research should continue.
    assert reason is None

def test_conditional_routing_continue():
    """Route to additional research when no termination reason exists."""

    state = initialize_state("What is Agentic AI?")

    # No termination condition has been reached.
    assert state["termination_reason"] is None

    # Both routing functions should allow research to continue.
    assert route_after_termination_check(state) == "continue"
    assert route_after_follow_up(state) == "continue"


def test_conditional_routing_stop():
    """Stop the workflow when a termination reason exists."""

    state = initialize_state("What is Agentic AI?")

    # Simulate exhaustion of the research iteration limit.
    state["termination_reason"] = "iteration_limit_reached"

    # Both routing functions should stop the workflow.
    assert route_after_termination_check(state) == "stop"
    assert route_after_follow_up(state) == "stop"


def test_termination_check_node():
    """Record the termination reason without modifying input state."""

    state = initialize_state("What is Agentic AI?")

    # Simulate a termination decision.
    with patch(
        "research_agent.routing.get_termination_reason",
        return_value="iteration_limit_reached",
    ):
        result = termination_check_node(state)

    # Verify the returned state update.
    assert result["termination_reason"] == "iteration_limit_reached"

    # Verify that the original state remains unchanged.
    assert state["termination_reason"] is None

def test_route_after_planner_success():
    """Continue research when planning succeeds."""

    state = initialize_state("What is RAG?")

    state["research_tasks"] = [
        ResearchTask(
            query="RAG architecture",
            objective="Understand how RAG works",
        )
    ]

    assert route_after_planner(state) == "continue"


def test_route_after_planner_failure():
    """Stop research when planning fails."""

    state = initialize_state("What is RAG?")

    state["termination_reason"] = "planning_failed"

    assert route_after_planner(state) == "stop"


def test_route_after_planner_empty_tasks():
    """Stop research when no tasks are available."""

    state = initialize_state("What is RAG?")

    assert state["research_tasks"] == []
    assert state["termination_reason"] is None

    assert route_after_planner(state) == "stop"


def test_route_after_planner_existing_termination():
    """Respect termination reasons even when tasks exist."""

    state = initialize_state("What is RAG?")

    state["research_tasks"] = [
        ResearchTask(
            query="RAG architecture",
            objective="Understand how RAG works",
        )
    ]

    state["termination_reason"] = "execution_time_exceeded"

    assert route_after_planner(state) == "stop"

@pytest.mark.parametrize(
    "elapsed_time, llm_calls, expected_reason",
    [
        (269, 18, None),
        (270, 18, "research_time_budget_exhausted"),
        (299, 18, "research_time_budget_exhausted"),
        (300, 18, "execution_time_exceeded"),
        (100, 19, "research_llm_budget_exhausted"),
        (100, 20, "llm_budget_exhausted"),
    ],
)
def test_reporting_budget_boundaries(
    elapsed_time,
    llm_calls,
    expected_reason,
):
    """Verify that research protects reporting resources."""

    state = initialize_state("What is Agentic AI?")

    state["start_time"] = 1000.0
    state["llm_call_count"] = llm_calls

    state["evaluation"] = EvaluationResult(
        is_sufficient=False,
        coverage_score=0.60,
        missing_information=["Security risks"],
        critical_missing_information=["Security risks"],
        conflicting_information=[],
        suggested_queries=["Agentic AI security risks"],
        reasoning="Additional research is required.",
    )

    with patch(
        "research_agent.utils.budget.monotonic",
        return_value=1000.0 + elapsed_time,
    ):
        reason = get_termination_reason(state)

    assert reason == expected_reason

def test_context_exhaustion_routes_to_reporter():
    """Stop research when no evidence fits the context budget."""

    state = initialize_state("What is Agentic AI?")

    # Simulate context exhaustion recorded by the evaluator.
    state["evaluation"] = None
    state["termination_reason"] = "evidence_context_exhausted"

    # Verify that the original termination reason is preserved.
    result = termination_check_node(state)

    assert result["termination_reason"] == "evidence_context_exhausted"

    # Apply the state update, similar to LangGraph.
    updated_state = {**state, **result}

    # Verify that the router stops further research.
    assert route_after_termination_check(updated_state) == "stop"