from unittest.mock import patch

from research_agent.execution import (
    execute_research,
    recover_execution,
)
from research_agent.state import initialize_state
from research_agent.models import Evidence, EvaluationResult

from langgraph.graph import StateGraph, START, END
from research_agent.state import ResearchState

def test_successful_execution():
    """Verify that successful execution returns the final state."""

    # Create the initial research state.
    state = initialize_state("What is RAG?")

    # Simulate an intermediate graph state.
    intermediate_state = {
        **state,
        "llm_call_count": 1,
    }

    # Simulate a successfully completed graph state.
    final_state = {
        **intermediate_state,
        "llm_call_count": 3,
        "termination_reason": "evidence_sufficient",
        "final_report": "Generated research report.",
        "report_path": "reports/test_report.md",
    }

    # Replace the real graph with a mock graph.
    with (
        patch(
            "research_agent.execution.build_graph"
        ) as mock_build_graph,
        patch(
            "research_agent.execution.recover_execution"
        ) as mock_recover,
    ):

        mock_graph = mock_build_graph.return_value

        # Simulate LangGraph streaming state snapshots.
        mock_graph.stream.return_value = iter(
            [
                state,
                intermediate_state,
                final_state,
            ]
        )

        # Execute the research workflow.
        result = execute_research(state)

        # Verify that the latest state is returned.
        assert result == final_state
        assert result["llm_call_count"] == 3
        assert result["termination_reason"] == "evidence_sufficient"

        # Verify that the graph was initialized once.
        mock_build_graph.assert_called_once_with()

        # Verify that values streaming mode was used.
        mock_graph.stream.assert_called_once_with(
            state,
            stream_mode="values",
        )

        # Recovery should not run during successful execution.
        mock_recover.assert_not_called()

        # Verify that the original state remains unchanged.
        assert state["llm_call_count"] == 0
        assert state["final_report"] == ""
        assert state["termination_reason"] is None


def test_graph_initialization_failure():
    """Verify recovery when graph initialization fails."""

    # Create the initial research state.
    state = initialize_state("What is RAG?")

    with (
        patch(
            "research_agent.execution.build_graph"
        ) as mock_build_graph,
        patch(
            "research_agent.execution.generate_fallback_report"
        ) as mock_fallback,
        patch(
            "research_agent.execution.save_report"
        ) as mock_save,
    ):

        # Simulate an unexpected graph initialization failure.
        mock_build_graph.side_effect = RuntimeError(
            "Graph initialization failed"
        )

        # Simulate fallback report generation and storage.
        mock_fallback.return_value = "Partial research report."
        mock_save.return_value = "reports/recovered_report.md"

        # Execute the research workflow.
        result = execute_research(state)

        # Verify that the failure was handled correctly.
        assert result["termination_reason"] == "graph_execution_failed"

        # Verify that the error was recorded.
        assert "Graph execution failed: RuntimeError" in result["errors"]

        # Verify that the initial state was preserved.
        assert result["question"] == state["question"]
        assert result["research_tasks"] == []
        assert result["evidence"] == []

        # No external API calls should have been made.
        assert result["llm_call_count"] == 0
        assert result["search_call_count"] == 0

        # Verify fallback report generation and storage.
        assert result["final_report"] == "Partial research report."
        assert result["report_path"] == "reports/recovered_report.md"

        mock_fallback.assert_called_once()

        mock_save.assert_called_once_with(
            "Partial research report."
        )

        # Verify that the original state was not modified.
        assert state["errors"] == []
        assert state["termination_reason"] is None
        assert state["final_report"] == ""


def test_recovery_after_evidence_collection():
    """Verify that collected evidence survives a graph failure."""

    state = initialize_state("What is RAG?")

    # Create sample evidence collected during research.
    evidence = Evidence(
        source_id="source-1",
        title="RAG Architecture",
        url="https://example.com/rag",
        content="RAG combines retrieval and generation.",
        search_query="RAG architecture",
        relevance_score=0.9,
    )

    # Simulate the state after successful evidence collection.
    research_state = {
        **state,
        "evidence": [evidence],
        "llm_call_count": 1,
        "search_call_count": 1,
        "iteration_count": 1,
    }

    def failing_stream():
        """Simulate successful research followed by a failure."""

        yield state
        yield research_state

        # Simulate an unexpected evaluator failure.
        raise RuntimeError("Evaluator crashed")

    with (
        patch(
            "research_agent.execution.build_graph"
        ) as mock_build_graph,
        patch(
            "research_agent.execution.save_report"
        ) as mock_save,
    ):

        mock_graph = mock_build_graph.return_value

        # Simulate streaming followed by an exception.
        mock_graph.stream.return_value = failing_stream()

        # Avoid writing a real report file.
        mock_save.return_value = "reports/recovered_report.md"

        result = execute_research(state)

        # Verify that the graph failure was recorded.
        assert result["termination_reason"] == "graph_execution_failed"

        assert "Graph execution failed: RuntimeError" in result["errors"]

        # Verify that collected evidence was preserved.
        assert len(result["evidence"]) == 1
        assert result["evidence"][0] == evidence

        # Verify that recorded execution counters were preserved.
        assert result["llm_call_count"] == 1
        assert result["search_call_count"] == 1
        assert result["iteration_count"] == 1

        # Verify actual fallback report generation.
        assert result["final_report"]
        assert "RAG Architecture" in result["final_report"]
        assert "https://example.com/rag" in result["final_report"]

        # Verify report storage was attempted.
        assert result["report_path"] == "reports/recovered_report.md"

        mock_save.assert_called_once_with(
            result["final_report"]
        )

        # Verify that the original state remains unchanged.
        assert state["evidence"] == []
        assert state["errors"] == []
        assert state["llm_call_count"] == 0
        assert state["termination_reason"] is None


def test_user_interruption():
    """Verify graceful recovery when the user interrupts research."""

    state = initialize_state("What is RAG?")

    # Create evidence collected before the interruption.
    evidence = Evidence(
        source_id="source-1",
        title="RAG Architecture",
        url="https://example.com/rag",
        content="RAG combines retrieval and generation.",
        search_query="RAG architecture",
        relevance_score=0.9,
    )

    # Simulate a completed research step.
    research_state = {
        **state,
        "evidence": [evidence],
        "llm_call_count": 1,
        "search_call_count": 1,
        "iteration_count": 1,
    }

    def interrupted_stream():
        """Simulate the user pressing Ctrl+C during research."""

        yield state
        yield research_state

        # Simulate a keyboard interruption.
        raise KeyboardInterrupt()

    with (
        patch(
            "research_agent.execution.build_graph"
        ) as mock_build_graph,
        patch(
            "research_agent.execution.save_report"
        ) as mock_save,
    ):

        mock_graph = mock_build_graph.return_value

        mock_graph.stream.return_value = interrupted_stream()

        mock_save.return_value = "reports/interrupted_report.md"

        result = execute_research(state)

        # Verify that interruption is distinguished from failure.
        assert result["termination_reason"] == "user_interrupted"

        assert (
            "Research interrupted by the user."
            in result["errors"]
        )

        # Verify that collected evidence is preserved.
        assert result["evidence"] == [evidence]

        # Verify that recorded execution counters are preserved.
        assert result["llm_call_count"] == 1
        assert result["search_call_count"] == 1
        assert result["iteration_count"] == 1

        # Verify fallback report generation.
        assert result["final_report"]
        assert "RAG Architecture" in result["final_report"]
        assert "https://example.com/rag" in result["final_report"]

        # Verify report storage.
        assert result["report_path"] == "reports/interrupted_report.md"

        mock_save.assert_called_once_with(
            result["final_report"]
        )

        # Verify that the original state remains unchanged.
        assert state["evidence"] == []
        assert state["errors"] == []
        assert state["termination_reason"] is None


def test_fallback_report_generation_failure():
    """Verify emergency report generation when fallback fails."""

    state = initialize_state("What is RAG?")

    # Create evidence collected before the graph failure.
    evidence = Evidence(
        source_id="source-1",
        title="RAG Architecture",
        url="https://example.com/rag",
        content="RAG combines retrieval and generation.",
        search_query="RAG architecture",
        relevance_score=0.9,
    )

    research_state = {
        **state,
        "evidence": [evidence],
        "llm_call_count": 1,
        "search_call_count": 1,
        "iteration_count": 1,
    }

    def failing_stream():
        """Simulate a failure after evidence collection."""

        yield state
        yield research_state

        raise RuntimeError("Graph execution failed")

    with (
        patch(
            "research_agent.execution.build_graph"
        ) as mock_build_graph,
        patch(
            "research_agent.execution.generate_fallback_report"
        ) as mock_fallback,
        patch(
            "research_agent.execution.save_report"
        ) as mock_save,
    ):

        mock_graph = mock_build_graph.return_value
        mock_graph.stream.return_value = failing_stream()

        # Simulate failure inside the fallback generator.
        mock_fallback.side_effect = ValueError(
            "Fallback generation failed"
        )

        mock_save.return_value = "reports/emergency_report.md"

        result = execute_research(state)

        # Verify that the original termination reason is preserved.
        assert result["termination_reason"] == "graph_execution_failed"

        # Verify that both failures were recorded.
        assert (
            "Graph execution failed: RuntimeError"
            in result["errors"]
        )

        assert (
            "Fallback report generation failed: ValueError"
            in result["errors"]
        )

        # Verify emergency report generation.
        report = result["final_report"]

        assert "# Emergency Research Report" in report
        assert "What is RAG?" in report
        assert "**Status:** Incomplete" in report
        assert "graph_execution_failed" in report

        # Verify that available sources were preserved.
        assert "RAG Architecture" in report
        assert "https://example.com/rag" in report
        assert result["evidence"] == [evidence]

        # Verify that recorded API counters remain unchanged.
        assert result["llm_call_count"] == 1
        assert result["search_call_count"] == 1

        # Verify emergency report storage.
        assert result["report_path"] == "reports/emergency_report.md"

        mock_fallback.assert_called_once()
        mock_save.assert_called_once_with(report)

        # Verify that the original state was not modified.
        assert state["errors"] == []
        assert state["evidence"] == []
        assert state["final_report"] == ""


def test_recovery_report_storage_failure():
    """Verify that a recovered report survives storage failure."""

    state = initialize_state("What is RAG?")

    # Create evidence collected before the failure.
    evidence = Evidence(
        source_id="source-1",
        title="RAG Architecture",
        url="https://example.com/rag",
        content="RAG combines retrieval and generation.",
        search_query="RAG architecture",
        relevance_score=0.9,
    )

    research_state = {
        **state,
        "evidence": [evidence],
        "llm_call_count": 1,
        "search_call_count": 1,
        "iteration_count": 1,
    }

    def failing_stream():
        """Simulate a graph failure after evidence collection."""

        yield state
        yield research_state

        raise RuntimeError("Graph execution failed")

    with (
        patch(
            "research_agent.execution.build_graph"
        ) as mock_build_graph,
        patch(
            "research_agent.execution.save_report"
        ) as mock_save,
    ):

        mock_graph = mock_build_graph.return_value
        mock_graph.stream.return_value = failing_stream()

        # Simulate missing file-writing permissions.
        mock_save.side_effect = PermissionError(
            "Permission denied"
        )

        result = execute_research(state)

        # Verify that the original termination reason is preserved.
        assert result["termination_reason"] == "graph_execution_failed"

        # Verify that both failures were recorded.
        assert (
            "Graph execution failed: RuntimeError"
            in result["errors"]
        )

        assert (
            "Recovery report storage failed: PermissionError"
            in result["errors"]
        )

        # Verify that the report remains available in memory.
        assert result["final_report"]
        assert "RAG Architecture" in result["final_report"]
        assert "https://example.com/rag" in result["final_report"]

        # No report path should exist because saving failed.
        assert result["report_path"] is None

        # Verify that evidence and counters were preserved.
        assert result["evidence"] == [evidence]
        assert result["llm_call_count"] == 1
        assert result["search_call_count"] == 1

        # Verify that report storage was attempted.
        mock_save.assert_called_once_with(
            result["final_report"]
        )

        # Verify that the original state remains unchanged.
        assert state["errors"] == []
        assert state["evidence"] == []
        assert state["final_report"] == ""
        assert state["report_path"] is None


def test_emergency_recovery_without_evidence():
    """Verify emergency recovery when no evidence is available."""

    state = initialize_state("What is RAG?")

    with (
        patch(
            "research_agent.execution.build_graph"
        ) as mock_build_graph,
        patch(
            "research_agent.execution.generate_fallback_report"
        ) as mock_fallback,
        patch(
            "research_agent.execution.save_report"
        ) as mock_save,
    ):

        # Simulate failure before research begins.
        mock_build_graph.side_effect = RuntimeError(
            "Graph initialization failed"
        )

        # Simulate failure during fallback report generation.
        mock_fallback.side_effect = ValueError(
            "Fallback generation failed"
        )

        mock_save.return_value = "reports/emergency_report.md"

        result = execute_research(state)

        # Verify the termination reason.
        assert result["termination_reason"] == "graph_execution_failed"

        # Verify that both failures were recorded.
        assert (
            "Graph execution failed: RuntimeError"
            in result["errors"]
        )

        assert (
            "Fallback report generation failed: ValueError"
            in result["errors"]
        )

        # Verify that the emergency report is generated.
        report = result["final_report"]

        assert "# Emergency Research Report" in report
        assert "**Status:** Incomplete" in report
        assert "**Evidence collected:** 0" in report
        assert "No evidence was collected." in report

        # Verify that no evidence or API usage was invented.
        assert result["evidence"] == []
        assert result["research_tasks"] == []
        assert result["llm_call_count"] == 0
        assert result["search_call_count"] == 0
        assert result["iteration_count"] == 0

        # Verify that report storage was attempted.
        assert result["report_path"] == "reports/emergency_report.md"

        mock_save.assert_called_once_with(report)

        # Verify that the original state remains unchanged.
        assert state["errors"] == []
        assert state["final_report"] == ""
        assert state["termination_reason"] is None


def test_real_graph_streaming_recovery():
    """Verify recovery using actual LangGraph state streaming."""

    state = initialize_state("What is RAG?")

    evidence = Evidence(
        source_id="source-1",
        title="RAG Architecture",
        url="https://example.com/rag",
        content="RAG combines retrieval and generation.",
        search_query="RAG architecture",
        relevance_score=0.9,
    )

    def successful_node(current_state: ResearchState) -> dict:
        """Simulate successful evidence collection."""

        return {
            "evidence": [evidence],
            "search_call_count": 1,
            "llm_call_count": 1,
            "iteration_count": 1,
        }

    def failing_node(current_state: ResearchState) -> dict:
        """Simulate an unexpected node failure."""

        raise RuntimeError("Unexpected evaluator failure")

    # Create an actual LangGraph workflow.
    builder = StateGraph(ResearchState)

    # Register the test nodes.
    builder.add_node("successful_node", successful_node)
    builder.add_node("failing_node", failing_node)

    # Connect the nodes in execution order.
    builder.add_edge(START, "successful_node")
    builder.add_edge("successful_node", "failing_node")
    builder.add_edge("failing_node", END)

    # Compile the actual graph.
    graph = builder.compile()

    with (
        patch(
            "research_agent.execution.build_graph",
            return_value=graph,
        ),
        patch(
            "research_agent.execution.save_report"
        ) as mock_save,
    ):

        mock_save.return_value = "reports/recovered_report.md"

        # Execute using actual LangGraph streaming.
        result = execute_research(state)

        # Verify that the unexpected failure was handled.
        assert result["termination_reason"] == "graph_execution_failed"

        assert (
            "Graph execution failed: RuntimeError"
            in result["errors"]
        )

        # Verify that actual state streaming preserved evidence.
        assert result["evidence"] == [evidence]

        # Verify that recorded execution counters were preserved.
        assert result["search_call_count"] == 1
        assert result["llm_call_count"] == 1
        assert result["iteration_count"] == 1

        # Verify actual fallback report generation.
        assert result["final_report"]
        assert "RAG Architecture" in result["final_report"]
        assert "https://example.com/rag" in result["final_report"]

        # Verify report storage was attempted.
        mock_save.assert_called_once_with(
            result["final_report"]
        )

        # Verify that the original state remains unchanged.
        assert state["evidence"] == []
        assert state["errors"] == []
        assert state["termination_reason"] is None


def test_recovery_preserves_historical_evaluation():
    """Prevent outdated evaluation during execution recovery."""

    state = initialize_state("What is RAG?")

    evaluation = EvaluationResult(
        is_sufficient=False,
        coverage_score=0.5,
        missing_information=["Security risks"],
        critical_missing_information=["Security risks"],
        conflicting_information=[],
        suggested_queries=["RAG security risks"],
        reasoning="Critical information is missing.",
    )

    state["evaluation"] = evaluation
    state["last_successful_evaluation"] = evaluation

    with patch(
        "research_agent.execution.save_report",
        return_value="reports/recovered_report.md",
    ):
        result = recover_execution(
            state,
            termination_reason="graph_execution_failed",
            error_message="Simulated graph failure.",
        )

    # Current evaluation must be unavailable.
    assert result["evaluation"] is None

    # Historical evaluation must be preserved.
    assert result["last_successful_evaluation"] == evaluation

    # Verify the actual fallback report.
    assert "Security risks" in result["final_report"]
    assert "**Estimated coverage:**" not in result["final_report"]
    assert "**Status:** Incomplete" in result["final_report"]

    # Original state must remain unchanged.
    assert state["evaluation"] == evaluation
    assert state["last_successful_evaluation"] == evaluation
    assert state["errors"] == []
    assert state["termination_reason"] is None

def test_recovery_report_storage_disabled():
    """Verify that recovered reports are not saved when persistence is disabled."""

    state = initialize_state(
        "What is RAG?",
        persist_report=False,
    )

    with patch(
        "research_agent.execution.save_report"
    ) as mock_save:

        result = recover_execution(
            state,
            termination_reason="graph_execution_failed",
            error_message="Simulated graph failure.",
        )

    # Verify that filesystem storage was never attempted.
    mock_save.assert_not_called()

    # Verify that the recovered report is preserved.
    assert result["final_report"]
    assert result["report_path"] is None

    # Verify that the storage policy survives recovery.
    assert result["persist_report"] is False

    # Verify that the termination reason is preserved.
    assert result["termination_reason"] == "graph_execution_failed"