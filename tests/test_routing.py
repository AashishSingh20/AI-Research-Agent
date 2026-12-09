from unittest.mock import patch

from research_agent.models import EvaluationResult
from research_agent.state import initialize_state
from research_agent.routing import get_termination_reason

from research_agent.routing import (
    termination_check_node,
    route_after_termination_check,
    route_after_follow_up,
)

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

    # Mock the settings to enforce a predictable iteration limit.
    with patch("research_agent.routing.get_settings") as mock_settings:
        mock_settings.return_value.max_iterations = 3
        mock_settings.return_value.max_execution_time = 300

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

    # Mock execution limits to isolate the search budget condition.
    with patch("research_agent.routing.get_settings") as mock_settings:
        mock_settings.return_value.max_execution_time = 300
        mock_settings.return_value.max_iterations = 3
        mock_settings.return_value.max_search_calls = 15
        mock_settings.return_value.max_llm_calls = 20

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

    # Mock execution limits to isolate the LLM budget condition.
    with patch("research_agent.routing.get_settings") as mock_settings:
        mock_settings.return_value.max_execution_time = 300
        mock_settings.return_value.max_iterations = 3
        mock_settings.return_value.max_search_calls = 15
        mock_settings.return_value.max_llm_calls = 20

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

    # Mock the execution time limit and current clock value.
    with patch("research_agent.routing.get_settings") as mock_settings:
        mock_settings.return_value.max_execution_time = 300

        with patch(
            "research_agent.routing.monotonic",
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

    # Mock execution limits to ensure budgets are available.
    with patch("research_agent.routing.get_settings") as mock_settings:
        mock_settings.return_value.max_execution_time = 300
        mock_settings.return_value.max_iterations = 3
        mock_settings.return_value.max_search_calls = 15
        mock_settings.return_value.max_llm_calls = 20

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

    # Mock execution limits to ensure budgets are still available.
    with patch("research_agent.routing.get_settings") as mock_settings:
        mock_settings.return_value.max_execution_time = 300
        mock_settings.return_value.max_iterations = 3
        mock_settings.return_value.max_search_calls = 15
        mock_settings.return_value.max_llm_calls = 20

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

    # Mock execution limits to ensure resources remain available.
    with patch("research_agent.routing.get_settings") as mock_settings:
        mock_settings.return_value.max_execution_time = 300
        mock_settings.return_value.max_iterations = 3
        mock_settings.return_value.max_search_calls = 15
        mock_settings.return_value.max_llm_calls = 20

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