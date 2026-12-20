from research_agent.config import get_settings
from research_agent.models import ResearchTask
from research_agent.state import ResearchState
from research_agent.utils.logger import get_logger

from research_agent.utils.budget import (
    get_research_llm_blocking_reason,
    get_remaining_search_calls,
)


# Create a logger for the follow-up module.
logger = get_logger(__name__)


def follow_up_node(state: ResearchState) -> dict:
    """Generate additional research tasks from evaluation."""

    logger.info("Follow-up task generation started")

    # Check whether additional research is allowed.
    blocking_reason = (
        state["termination_reason"]
        or get_research_llm_blocking_reason(
            start_time=state["start_time"],
            llm_call_count=state["llm_call_count"],
        )
    )

    # Stop before creating tasks if the budget is exhausted.
    if blocking_reason is not None:

        logger.warning(
            "Follow-up generation blocked. Reason: %s",
            blocking_reason,
        )

        return {
            "termination_reason": blocking_reason,
        }

    evaluation = state["evaluation"]

    # No follow-up tasks can be generated without an evaluation.
    if evaluation is None:

        logger.warning(
            "No evaluation available. Skipping follow-up generation"
        )

        return {
            "termination_reason": "evaluation_failed",
        }

    # Skip additional research when evidence is sufficient.
    if (
        evaluation.is_sufficient
        and not evaluation.critical_missing_information
    ):

        logger.info(
            "Evidence sufficient. No follow-up tasks required"
        )

        return {
            "termination_reason": "evidence_sufficient",
        }

    # Copy existing research tasks.
    tasks = list(state["research_tasks"])

    # Calculate remaining search calls using the shared budget utility.
    remaining_budget = get_remaining_search_calls(
        state["search_call_count"]
    )

    logger.info(
        "Suggested queries: %d, Remaining search budget: %d",
        len(evaluation.suggested_queries),
        remaining_budget,
    )

    # Store existing queries to prevent duplicates.
    existing_queries = {
        task.query.strip().lower()
        for task in tasks
    }

    new_tasks = []
    duplicate_count = 0

    for query in evaluation.suggested_queries:

        # Respect the remaining search budget.
        if len(new_tasks) >= remaining_budget:

            logger.debug(
                "Remaining search budget reached during task generation"
            )

            break

        # Normalize the query.
        normalized_query = query.strip().lower()

        # Skip duplicate queries.
        if normalized_query in existing_queries:

            duplicate_count += 1

            continue

        # Create a new research task.
        new_tasks.append(
            ResearchTask(
                query=query,
                objective=f"Investigate research gap: {query}",
                is_critical=False,
                task_origin="follow_up",
            )
        )

        # Prevent duplicates within suggested queries.
        existing_queries.add(normalized_query)

    logger.info(
        "Follow-up generation completed. New tasks: %d, "
        "Duplicates skipped: %d",
        len(new_tasks),
        duplicate_count,
    )

    # Stop if no additional tasks could be generated.
    if not new_tasks:

        termination_reason = (
            "search_budget_exhausted"
            if remaining_budget <= 0
            else "no_new_queries"
        )

        logger.warning(
            "No follow-up tasks generated. Reason: %s",
            termination_reason,
        )

        return {
            "research_tasks": tasks,
            "termination_reason": termination_reason,
        }

    # Preserve old tasks and append new tasks.
    return {
        "research_tasks": tasks + new_tasks,
    }