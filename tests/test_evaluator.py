from unittest.mock import patch

from research_agent.models import Evidence, EvaluationResult
from research_agent.nodes.evaluator import evaluator_node
from research_agent.state import initialize_state

from research_agent.config import get_settings
from copy import deepcopy
from research_agent.models import ResearchTask

def test_evaluator_success():
    # Create a sample research state.
    state = initialize_state(
        "What are the benefits and risks of Agentic AI?"
    )

    # Add sample evidence.
    state["evidence"] = [
        Evidence(
            title="Sample Article",
            url="https://example.com/agentic-ai",
            content="Agentic AI improves productivity.",
            search_query="Agentic AI benefits",
        )
    ]

    # Create an expected LLM response.
    expected = EvaluationResult(
        is_sufficient=False,
        coverage_score=0.4,
        missing_information=["Security risks"],
        conflicting_information=[],
        suggested_queries=["Agentic AI security risks"],
        reasoning="Benefits are covered but risks are missing.",
    )

    # Replace the real LLM with a mock.
    with patch("research_agent.nodes.evaluator.get_llm") as mock_llm:

        mock_llm.return_value.with_structured_output.return_value.invoke.return_value = expected

        # Execute the evaluator.
        result = evaluator_node(state)

        # Verify the returned evaluation.
        assert result["evaluation"] == expected

        # Verify the LLM call counter.
        assert result["llm_call_count"] == 1

def test_evaluator_budget_exhausted():
    # Create a research state.
    state = initialize_state("What is Agentic AI?")

    # Add sample evidence.
    state["evidence"] = [
        Evidence(
            title="Sample Article",
            url="https://example.com/agentic-ai",
            content="Agentic AI performs autonomous tasks.",
            search_query="Agentic AI",
        )
    ]

    # Simulate an exhausted LLM budget.
    state["llm_call_count"] = get_settings().max_llm_calls

    with patch("research_agent.nodes.evaluator.get_llm") as mock_llm:

        result = evaluator_node(state)

        assert result["evaluation"] is None

        assert result["termination_reason"] == "llm_budget_exhausted"

        mock_llm.assert_not_called()

def test_evaluator_api_failure():
    # Create a research state.
    state = initialize_state("What is Agentic AI?")

    # Add sample evidence.
    state["evidence"] = [
        Evidence(
            title="Sample Article",
            url="https://example.com/agentic-ai",
            content="Agentic AI performs autonomous tasks.",
            search_query="Agentic AI",
        )
    ]

    with patch("research_agent.nodes.evaluator.get_llm") as mock_llm:

        # Simulate an API timeout.
        mock_llm.return_value.with_structured_output.return_value.invoke.side_effect = TimeoutError(
            "Simulated timeout"
        )

        result = evaluator_node(state)

        # Verify failure handling.
        assert result["evaluation"] is None

        assert result["termination_reason"] == "evaluation_failed"

        assert result["llm_call_count"] == 1

        assert "Evaluation failed (TimeoutError)" in result["errors"]

def test_evaluator_empty_evidence():
    # Create a state without evidence.
    state = initialize_state("What is Agentic AI?")

    with patch("research_agent.nodes.evaluator.get_llm") as mock_llm:

        result = evaluator_node(state)

        evaluation = result["evaluation"]

        # Verify evaluation results.
        assert evaluation.is_sufficient is False

        assert evaluation.coverage_score == 0.0

        assert evaluation.suggested_queries == [state["question"]]

        # Verify that the LLM counter remains unchanged.
        assert result.get(
            "llm_call_count", state["llm_call_count"]
        ) == 0

        # Verify that the LLM client was never called.
        mock_llm.assert_not_called()

def test_evaluator_state_immutability():
    # Create a research state.
    state = initialize_state("What is Agentic AI?")

    state["evidence"] = [
        Evidence(
            title="Sample Article",
            url="https://example.com/agentic-ai",
            content="Agentic AI performs autonomous tasks.",
            search_query="Agentic AI",
        )
    ]

    # Create an independent copy of the original state.
    original_state = deepcopy(state)

    with patch("research_agent.nodes.evaluator.get_llm") as mock_llm:

        # Simulate an API failure.
        mock_llm.return_value.with_structured_output.return_value.invoke.side_effect = TimeoutError(
            "Simulated timeout"
        )

        evaluator_node(state)

        # Verify that the original state remains unchanged.
        assert state == original_state

def test_evaluator_prompt_content():
    state = initialize_state("What is Agentic AI?")

    state["research_tasks"] = [
        ResearchTask(
            query="Agentic AI applications",
            objective="Identify real-world applications",
        )
    ]

    state["evidence"] = [
        Evidence(
            title="Sample Article",
            url="https://example.com/agentic-ai",
            content="Agentic AI performs autonomous tasks.",
            search_query="Agentic AI applications",
        )
    ]

    with patch("research_agent.nodes.evaluator.get_llm") as mock_llm:

        # Get the mocked invoke function.
        mock_invoke = (
            mock_llm.return_value
            .with_structured_output.return_value.invoke
        )

        evaluator_node(state)

        # Verify that invoke was called exactly once.
        mock_invoke.assert_called_once()

        # Extract the prompt passed to invoke.
        prompt = mock_invoke.call_args.args[0]

        # Verify prompt content.
        assert state["question"] in prompt
        assert state["research_tasks"][0].query in prompt
        assert state["research_tasks"][0].objective in prompt
        assert state["evidence"][0].content in prompt
        assert str(state["evidence"][0].url) in prompt

def test_evaluator_critical_information_gating():
    """Critical gaps must override the LLM's sufficiency decision."""

    state = initialize_state("Is Agentic AI safe for healthcare?")

    # Provide evidence that covers benefits but not safety risks.
    state["evidence"] = [
        Evidence(
            title="AI in Healthcare",
            url="https://example.com/healthcare",
            content="AI improves healthcare productivity.",
            search_query="AI healthcare benefits",
        )
    ]

    # Simulate an inconsistent evaluation returned by the LLM.
    mock_evaluation = EvaluationResult(
        is_sufficient=True,
        coverage_score=0.95,
        missing_information=["Patient safety risks"],
        critical_missing_information=["Patient safety risks"],
        conflicting_information=[],
        suggested_queries=["AI patient safety risks"],
        reasoning="Critical safety information is missing.",
    )

    # Mock the LLM to avoid making a real API request.
    with patch("research_agent.nodes.evaluator.get_llm") as mock_llm:
        mock_llm.return_value.with_structured_output.return_value.invoke.return_value = (
            mock_evaluation
        )

        result = evaluator_node(state)

    # Verify that Python overrides the incorrect sufficiency flag.
    assert result["evaluation"].is_sufficient is False

    # Verify that the coverage score and critical gaps are preserved.
    assert result["evaluation"].coverage_score == 0.95
    assert result["evaluation"].critical_missing_information == [
        "Patient safety risks"
    ]

    # Verify that the original evaluation object remains unchanged.
    assert mock_evaluation.is_sufficient is True

def test_evaluator_empty_evidence_critical_gaps():
    """Critical objectives must remain unsupported without evidence."""

    state = initialize_state("Is Agentic AI safe for healthcare?")

    # Create critical and optional research tasks.
    state["research_tasks"] = [
        ResearchTask(
            query="AI patient safety",
            objective="Identify patient safety risks",
            is_critical=True,
        ),
        ResearchTask(
            query="AI implementation costs",
            objective="Estimate implementation costs",
            is_critical=False,
        ),
    ]

    # Verify that empty evidence is handled without calling the LLM.
    with patch("research_agent.nodes.evaluator.get_llm") as mock_llm:
        result = evaluator_node(state)

        mock_llm.assert_not_called()

    # Research cannot be sufficient without evidence.
    assert result["evaluation"].is_sufficient is False
    assert result["evaluation"].coverage_score == 0.0

    # Only critical objectives should appear in the critical gaps.
    assert result["evaluation"].critical_missing_information == [
        "Identify patient safety risks"
    ]