
from research_agent.graph import build_graph
from research_agent.state import ResearchState
from research_agent.nodes.reporter import (
    generate_fallback_report,
    save_report,
)
from research_agent.utils.logger import get_logger


# Create a logger for the execution module.
logger = get_logger(__name__)


def recover_execution(
    state: ResearchState,
    termination_reason: str,
    error_message: str,
) -> ResearchState:
    """Recover the last available state and generate a fallback report."""

    # Preserve the latest available evaluation as historical.
    previous_evaluation = state["evaluation"]

    if previous_evaluation is None:
        previous_evaluation = state.get(
            "last_successful_evaluation"
        )

    # Create a new state without modifying the original.
    recovered_state = {
        **state,
        "evaluation": None,
        "last_successful_evaluation": previous_evaluation,
        "termination_reason": termination_reason,
        "errors": [*state["errors"], error_message],
    }

    logger.warning(
        "Recovering research execution. Reason: %s, Evidence: %d",
        termination_reason,
        len(recovered_state["evidence"]),
    )

    try:
        # Generate a fallback report without another LLM call.
        report = generate_fallback_report(
            recovered_state,
            error_message,
        )

    except Exception as exc:
        # Handle failures inside the fallback generator itself.
        logger.error(
            "Fallback report generation failed. Error type: %s",
            type(exc).__name__,
        )

        recovered_state["errors"].append(
            f"Fallback report generation failed: {type(exc).__name__}"
        )

        # Create a minimal emergency report using available state.
        report = (
            "# Emergency Research Report\n\n"
            f"**Research question:** {recovered_state['question']}\n\n"
            "**Status:** Incomplete\n\n"
            f"**Termination reason:** {termination_reason}\n\n"
            f"**Evidence collected:** "
            f"{len(recovered_state['evidence'])}\n\n"
            "Research could not be completed and normal fallback "
            "report generation failed.\n\n"
            "## Available Sources\n\n"
        )

        # Preserve available source references.
        for evidence in recovered_state["evidence"]:
            report += f"- {evidence.title}: {evidence.url}\n"

        # Clearly disclose when no evidence is available.
        if not recovered_state["evidence"]:
            report += "No evidence was collected.\n"

    # Preserve the generated report in the recovered state.
    recovered_state["final_report"] = report
    recovered_state["report_path"] = None

    # Save the recovered report only when persistence is enabled.
    if recovered_state["persist_report"]:
        try:
            # Attempt to save the recovered report.
            recovered_state["report_path"] = save_report(report)

        except Exception as exc:
            # Preserve the report in memory if saving fails.
            logger.error(
                "Recovery report storage failed. Error type: %s",
                type(exc).__name__,
            )

            recovered_state["errors"].append(
                f"Recovery report storage failed: {type(exc).__name__}"
            )

    else:
        logger.info("Recovery report filesystem persistence disabled")

    return recovered_state


def execute_research(state: ResearchState) -> ResearchState:
    """Execute the graph while preserving completed state snapshots."""

    # Keep the initial state in case execution fails immediately.
    latest_state = state.copy()

    try:
        graph = build_graph()

        # Receive updated state after completed graph steps.
        for snapshot in graph.stream(
            state,
            stream_mode="values",
        ):
            latest_state = snapshot.copy()

        return latest_state

    except KeyboardInterrupt:
        # Handle interruption requested by the user.
        logger.warning("Research interrupted by the user")

        return recover_execution(
            latest_state,
            termination_reason="user_interrupted",
            error_message="Research interrupted by the user.",
        )

    except Exception as exc:
        # Handle unexpected graph execution failures.
        logger.error(
            "Graph execution failed. Error type: %s",
            type(exc).__name__,
        )

        return recover_execution(
            latest_state,
            termination_reason="graph_execution_failed",
            error_message=(
                f"Graph execution failed: {type(exc).__name__}"
            ),
        )
