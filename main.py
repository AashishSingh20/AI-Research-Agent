from research_agent.state import initialize_state
from research_agent.config import get_settings
from research_agent.utils.logger import configure_logging, get_logger
from research_agent.execution import execute_research
from research_agent.utils.metrics import calculate_execution_metrics
from pydantic import ValidationError

# Create a logger for this module.
logger = get_logger(__name__)

def main():
    """Run the research agent from the command line."""

    question = input("Enter your research question: ").strip()

    if not question:
        print("Research question cannot be empty.")
        return


    # Load and validate application configuration.
    try:
        settings = get_settings()

    except ValidationError:
        # Avoid exposing sensitive configuration values.
        print("Configuration error: Missing or invalid settings.")
        print("Please check your .env file and API keys.")
        return

    # Configure logging only after successful validation.
    configure_logging(settings.log_level)

    logger.info("Research agent initialized")

    state = initialize_state(question)

    print("\nResearch started. Please wait...\n")

    logger.info("Research workflow started")

    # Execute research with state preservation and failure recovery.
    result = execute_research(state)

    # Calculate metrics immediately after research execution.
    metrics = calculate_execution_metrics(result)

    logger.info(
        "Research workflow finished. Termination reason: %s",
        metrics.termination_reason,
    )

    print("\n" + "=" * 60)
    print("RESEARCH REPORT")
    print("=" * 60)

    print(result["final_report"])

    print("\n" + "=" * 60)
    print("EXECUTION SUMMARY")
    print("=" * 60)

    # Display total execution duration.
    print(f"Execution duration: {metrics.duration_seconds:.2f}s")

    # Display research task statistics.
    print("\nResearch tasks:")
    print(f"  Total: {metrics.total_tasks}")
    print(f"  Completed: {metrics.completed_tasks}")
    print(f"  Failed: {metrics.failed_tasks}")
    print(f"  Pending: {metrics.pending_tasks}")

    # Display collected evidence and evaluation coverage.
    print(f"\nEvidence collected: {metrics.evidence_count}")

    if metrics.coverage_score is not None:
        print(
            f"Estimated coverage: "
            f"{metrics.coverage_score:.1%}"
        )
    else:
        print("Estimated coverage: N/A")

    # Display resource consumption and configured limits.
    print("\nBudget utilization:")

    print(
        f"  Execution time: "
        f"{metrics.duration_seconds:.2f}/"
        f"{settings.max_execution_time}s "
        f"({metrics.time_budget_used_percent:.1f}%)"
    )

    print(
        f"  Research iterations: "
        f"{metrics.iteration_count}/"
        f"{settings.max_iterations} "
        f"({metrics.iteration_budget_used_percent:.1f}%)"
    )

    print(
        f"  Search calls: "
        f"{metrics.search_call_count}/"
        f"{settings.max_search_calls} "
        f"({metrics.search_budget_used_percent:.1f}%)"
    )

    print(
        f"  LLM calls: "
        f"{metrics.llm_call_count}/"
        f"{settings.max_llm_calls} "
        f"({metrics.llm_budget_used_percent:.1f}%)"
    )

    # Display execution outcome.
    print(f"\nTermination reason: {metrics.termination_reason}")

    # Display report generation and storage status separately.
    print(
        f"Report generated: "
        f"{'Yes' if metrics.report_generated else 'No'}"
    )

    print(
        f"Report saved: "
        f"{'Yes' if metrics.report_saved else 'No'}"
    )

    print(f"Report path: {result['report_path'] or 'N/A'}")

    # Display recorded execution errors.
    print(f"\nError count: {metrics.error_count}")

    if result["errors"]:
        print("Errors:")

        for error in result["errors"]:
            print(f"- {error}")
    else:
        print("Errors: None")


if __name__ == "__main__":
    main()
