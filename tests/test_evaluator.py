from unittest.mock import patch

from research_agent.models import Evidence, EvaluationResult
from research_agent.nodes.evaluator import evaluator_node
from research_agent.state import initialize_state

from research_agent.config import get_settings, Settings
import pytest
from copy import deepcopy
from research_agent.models import ResearchTask

@pytest.fixture(autouse=True)
def consistent_settings():
    settings = Settings(_env_file=None, groq_api_key="test-key", max_llm_calls=20,
                        max_execution_time=300, report_time_reserve=30,
                        report_llm_reserve=1, llm_timeout=30.0, max_retries=2,
                        retry_base_delay=1.0, retry_max_delay=60.0, retry_jitter=0.0)
    with patch("research_agent.utils.retry.get_settings", return_value=settings), \
         patch("research_agent.utils.budget.get_settings", return_value=settings), \
         patch("research_agent.utils.retry.sleep"), \
         patch(__name__ + ".get_settings", return_value=settings):
        yield settings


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

@patch("research_agent.utils.retry.sleep")
def test_evaluator_api_failure(mock_sleep):
    """Verify controlled failure after exhausting retries."""


    state = initialize_state("What is Agentic AI?")

    state["evidence"] = [
        Evidence(
            title="Sample Article",
            url="https://example.com/agentic-ai",
            content="Agentic AI performs autonomous tasks.",
            search_query="Agentic AI",
        )
    ]

    with patch(
        "research_agent.nodes.evaluator.get_llm"
    ) as mock_llm:

        generator = (
            mock_llm.return_value
            .with_structured_output.return_value
        )

        # Simulate a timeout on every invocation attempt.
        generator.invoke.side_effect = TimeoutError(
            "Simulated timeout"
        )

        result = evaluator_node(state)

        # Verify controlled failure.
        assert result["evaluation"] is None
        assert result["termination_reason"] == "evaluation_failed"

        # One initial attempt and two retries.
        assert result["llm_call_count"] == 3
        assert generator.invoke.call_count == 3

        # Verify that two retry delays were requested.
        assert mock_sleep.call_count == 2

        # Verify error recording.
        assert len(result["errors"]) == 1
        assert "TimeoutError" in result["errors"][0]

        # Verify original state remains unchanged.
        assert state["llm_call_count"] == 0
        assert state["errors"] == []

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
        
        # Simulate a valid structured LLM response.
        mock_invoke.return_value = EvaluationResult(
            is_sufficient=False,
            coverage_score=0.4,
            missing_information=["Real-world applications"],
            critical_missing_information=[],
            conflicting_information=[],
            suggested_queries=["Real-world Agentic AI applications"],
            reasoning="The evidence provides a definition but lacks applications.",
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

@patch("research_agent.utils.retry.sleep")
def test_evaluator_recovers_after_temporary_failure(
    mock_sleep
):
    """Verify successful evaluation after a temporary failure."""

    # Configure predictable retry settings.

    state = initialize_state("What is Agentic AI?")

    state["evidence"] = [
        Evidence(
            title="Sample Article",
            url="https://example.com/agentic-ai",
            content="Agentic AI performs autonomous tasks.",
            search_query="Agentic AI",
        )
    ]

    # Create a successful evaluation response.
    expected_evaluation = EvaluationResult(
        is_sufficient=True,
        coverage_score=0.95,
        missing_information=[],
        critical_missing_information=[],
        conflicting_information=[],
        suggested_queries=[],
        reasoning="The evidence sufficiently answers the question.",
    )

    with patch(
        "research_agent.nodes.evaluator.get_llm"
    ) as mock_llm:

        generator = (
            mock_llm.return_value
            .with_structured_output.return_value
        )

        # First attempt fails; second attempt succeeds.
        generator.invoke.side_effect = [
            ConnectionError("Temporary connection failure"),
            expected_evaluation,
        ]

        result = evaluator_node(state)

        # Verify successful recovery.
        assert result["evaluation"] == expected_evaluation
        assert result["llm_call_count"] == 2

        # Verify retry behaviour.
        assert generator.invoke.call_count == 2
        mock_sleep.assert_called_once()

        # Verify no unresolved errors.
        assert result.get("errors", []) == []
        assert result.get("termination_reason") is None

        # Verify original state remains unchanged.
        assert state["llm_call_count"] == 0
        assert state["errors"] == []

@patch("research_agent.utils.retry.sleep")
def test_evaluator_handles_permanent_failure(mock_sleep):
    """Verify that authentication failures are not retried."""

    state = initialize_state("What is Agentic AI?")

    state["evidence"] = [
        Evidence(
            title="Sample Article",
            url="https://example.com/agentic-ai",
            content="Agentic AI performs autonomous tasks.",
            search_query="Agentic AI",
        )
    ]

    # Simulate an authentication error.
    error = Exception("Invalid API key")
    error.status_code = 401

    with patch(
        "research_agent.nodes.evaluator.get_llm"
    ) as mock_llm:

        generator = (
            mock_llm.return_value
            .with_structured_output.return_value
        )

        generator.invoke.side_effect = error

        result = evaluator_node(state)

        # Verify controlled failure.
        assert result["evaluation"] is None
        assert result["termination_reason"] == "evaluation_failed"

        # Permanent errors must not trigger retries.
        assert result["llm_call_count"] == 1
        generator.invoke.assert_called_once()
        mock_sleep.assert_not_called()

        # Verify error recording.
        assert len(result["errors"]) == 1

        # Verify original state remains unchanged.
        assert state["llm_call_count"] == 0
        assert state["errors"] == []

@patch("research_agent.utils.budget.monotonic")
def test_evaluator_respects_time_budget(
    mock_monotonic
):
    """Verify that expired execution budgets block LLM requests."""


    state = initialize_state("What is Agentic AI?")

    state["evidence"] = [
        Evidence(
            title="Sample Article",
            url="https://example.com/agentic-ai",
            content="Agentic AI performs autonomous tasks.",
            search_query="Agentic AI",
        )
    ]

    # Simulate 300 seconds of elapsed execution time.
    mock_monotonic.return_value = state["start_time"] + 300

    with patch(
        "research_agent.nodes.evaluator.get_llm"
    ) as mock_llm:

        generator = (
            mock_llm.return_value
            .with_structured_output.return_value
        )

        result = evaluator_node(state)

        # Verify controlled failure.
        assert result["evaluation"] is None
        assert result["termination_reason"] == "execution_time_exceeded"

        # No LLM request should be attempted.
        assert result.get("llm_call_count", state["llm_call_count"]) == 0
        generator.invoke.assert_not_called()

        # Budget exhaustion is not an API failure.
        assert result.get("errors", state["errors"]) == []
        mock_llm.assert_not_called()

        # Verify original state remains unchanged.
        assert state["llm_call_count"] == 0
        assert state["errors"] == []

@patch("research_agent.nodes.evaluator.get_llm")
def test_evaluator_initialization_failure(mock_get_llm):
    """Verify safe handling of LLM initialization failures."""

    state = initialize_state("What is Agentic AI?")

    state["evidence"] = [
        Evidence(
            title="Sample Article",
            url="https://example.com/agentic-ai",
            content="Agentic AI performs autonomous tasks.",
            search_query="Agentic AI",
        )
    ]

    # Simulate LLM client initialization failure.
    mock_get_llm.side_effect = ValueError(
        "Invalid configuration"
    )

    result = evaluator_node(state)

    assert result["evaluation"] is None
    assert result["termination_reason"] == "evaluation_failed"
    assert result["llm_call_count"] == 0

    assert len(result["errors"]) == 1
    assert result["errors"][0] == (
        "Evaluator initialization failed: ValueError"
    )

    mock_get_llm.assert_called_once()

    # Verify original state remains unchanged.
    assert state["errors"] == []
    assert len(state["evidence"]) == 1


@patch("research_agent.nodes.evaluator.get_llm")
def test_evaluator_structured_output_failure(mock_get_llm):
    """Verify safe handling of structured output setup failures."""

    state = initialize_state("What is Agentic AI?")

    state["evidence"] = [
        Evidence(
            title="Sample Article",
            url="https://example.com/agentic-ai",
            content="Agentic AI performs autonomous tasks.",
            search_query="Agentic AI",
        )
    ]

    fake_llm = mock_get_llm.return_value

    # Simulate structured output configuration failure.
    fake_llm.with_structured_output.side_effect = ValueError(
        "Unsupported structured output configuration"
    )

    result = evaluator_node(state)

    assert result["evaluation"] is None
    assert result["termination_reason"] == "evaluation_failed"
    assert result["llm_call_count"] == 0

    assert len(result["errors"]) == 1
    assert result["errors"][0] == (
        "Evaluator initialization failed: ValueError"
    )

    mock_get_llm.assert_called_once()
    fake_llm.with_structured_output.assert_called_once()

    # Verify original state remains unchanged.
    assert state["errors"] == []
    assert len(state["evidence"]) == 1


from unittest.mock import patch

from research_agent.config import Settings
from research_agent.models import Evidence, EvaluationResult
from research_agent.state import initialize_state
from research_agent.nodes.evaluator import evaluator_node


def test_evaluator_context_exhaustion():
    """Verify that an empty optimized context prevents LLM requests."""

    state = initialize_state("What is Agentic AI?")

    state["evidence"] = [
        Evidence(
            source_id="source-1",
            title="Agentic AI",
            url="https://example.com/agentic-ai",
            content="Agentic AI can perform autonomous tasks.",
            search_query="Agentic AI",
        )
    ]

    # Allow only an empty JSON list: [].
    settings = Settings(
        _env_file=None,
        groq_api_key="test-api-key",
        max_evidence_context_chars=2,
    )

    with (
        patch(
            "research_agent.nodes.evaluator.get_settings",
            return_value=settings,
        ),
        patch(
            "research_agent.nodes.evaluator.get_llm"
        ) as mock_llm,
        patch(
            "research_agent.nodes.evaluator.invoke_with_retry"
        ) as mock_invoke,
    ):
        result = evaluator_node(state)

    # Verify controlled termination.
    assert result["evaluation"] is None
    assert result["termination_reason"] == (
        "evidence_context_exhausted"
    )

    # Verify that no LLM request was attempted.
    mock_invoke.assert_not_called()

    # Verify that the original evidence is preserved.
    assert len(state["evidence"]) == 1
    assert state["llm_call_count"] == 0


def test_evaluator_discloses_context_truncation():
    """Verify that shortened evidence is disclosed."""

    state = initialize_state("What is Agentic AI?")

    state["evidence"] = [
        Evidence(
            source_id="source-1",
            title="Agentic AI",
            url="https://example.com/agentic-ai",
            content="A" * 1500,
            search_query="Agentic AI",
        )
    ]

    settings = Settings(
        _env_file=None,
        groq_api_key="test-api-key",
        max_evidence_content_length=100,
        max_evidence_context_chars=24000,
    )

    # Simulate an LLM evaluation without context disclosure.
    evaluation = EvaluationResult(
        is_sufficient=True,
        coverage_score=0.95,
        missing_information=[],
        critical_missing_information=[],
        conflicting_information=[],
        suggested_queries=[],
        reasoning="Evidence supports the research question.",
    )

    with (
        patch(
            "research_agent.nodes.evaluator.get_settings",
            return_value=settings,
        ),
        patch(
            "research_agent.nodes.evaluator.get_llm"
        ),
        patch(
            "research_agent.nodes.evaluator.invoke_with_retry",
            return_value=(evaluation, 1, None),
        ) as mock_invoke,
    ):
        result = evaluator_node(state)

    # Verify that the evaluation was completed.
    assert result["evaluation"] is not None
    assert result["llm_call_count"] == 1

    # Verify that the application adds context limitations.
    assert "1 of 1 collected sources" in (
        result["evaluation"].reasoning
    )

    assert "1 included sources were shortened" in (
        result["evaluation"].reasoning
    )

    # Verify that the configured content limit was applied.
    prompt = mock_invoke.call_args.kwargs["prompt"]

    assert "A" * 100 in prompt
    assert "A" * 101 not in prompt

    # Verify that the original evidence remains unchanged.
    assert len(state["evidence"][0].content) == 1500
