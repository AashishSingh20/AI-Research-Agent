from research_agent.config import get_settings
from research_agent.models import TaskStatus
from research_agent.state import ResearchState
from research_agent.utils.logger import get_logger
from research_agent.utils.retry import search_with_retry
from research_agent.utils.budget import BudgetExceededError

from research_agent.tools.search import (
    search_web,
    process_search_response,
    deduplicate_evidence,
)

from research_agent.utils.budget import (
    get_research_time_blocking_reason,
)

# Create a logger for the researcher module.
logger = get_logger(__name__)


def researcher_node(state: ResearchState) -> dict:
    """Execute research tasks and collect evidence."""

    # Load application settings.
    settings = get_settings()

    # Create copies of existing lists to avoid changing
    # the original research state directly.
    tasks = list(state["research_tasks"])
    evidence = list(state["evidence"])
    errors = list(state["errors"])

    # Retrieve the number of searches already attempted.
    search_call_count = state["search_call_count"]

    # Preserve any existing termination reason.
    termination_reason = state["termination_reason"]

    logger.info(
        "Research iteration started. Iteration: %d, Existing evidence: %d",
        state["iteration_count"] + 1,
        len(evidence),
    )

    # Loop through all research tasks.
    for index, task in enumerate(tasks):
        # Check whether research should stop before another search.
        blocking_reason = (
            termination_reason
            or get_research_time_blocking_reason(
                state["start_time"]
            )
        )

        if blocking_reason is not None:

            termination_reason = blocking_reason

            logger.warning(
                "Research stopped. Reason: %s",
                termination_reason,
            )

            break

        # Skip tasks that are already completed or failed.
        if task.status != TaskStatus.PENDING:
            logger.debug(
                "Skipping non-pending task. Task ID: %s",
                task.task_id,
            )
            continue

        # Check whether the maximum search limit is reached.
        if search_call_count >= settings.max_search_calls:

            logger.warning(
                "Search budget exhausted. Used: %d, Limit: %d",
                search_call_count,
                settings.max_search_calls,
            )

            termination_reason = "search_budget_exhausted"
            break

        logger.info(
            "Executing search. Task ID: %s, Next attempt: %d/%d",
            task.task_id,
            search_call_count + 1,
            settings.max_search_calls,
        )

        # Preserve the call count before attempting the current task.
        previous_search_call_count = search_call_count

        try:
            # Execute the search with controlled retries.
            response, search_call_count, error = search_with_retry(
                search_function=search_web,
                query=task.query,
                search_call_count=search_call_count,
                start_time=state["start_time"],
                reserve_for_report=True,
            )

            # Forward unresolved errors to the existing error handler.
            if error is not None:
                raise error

            # Validate and convert search results.
            new_evidence, processing_errors = process_search_response(
                response,
                task.query,
            )


        except BudgetExceededError as exc:
        
            # Preserve the reason why research must stop.
            termination_reason = exc.reason

            # If a search was attempted but could not finish
            # successfully, mark the current task as failed.
            if search_call_count > previous_search_call_count:
            
                tasks[index] = task.model_copy(
                    update={"status": TaskStatus.FAILED}
                )

                # Record why the attempted task failed.
                errors.append(
                    f"Task {task.task_id}: Search failed "
                    f"({exc.reason})"
                )

            logger.warning(
                "Research stopped. Reason: %s",
                termination_reason,
            )

            break

        except Exception as exc:

            logger.error(
                "Search failed. Task ID: %s, Error type: %s",
                task.task_id,
                type(exc).__name__,
            )

            # Record the error type without exposing sensitive details.
            errors.append(
                f"Task {task.task_id}: Search failed "
                f"({type(exc).__name__})"
            )

            # Mark the task as failed without changing the original.
            tasks[index] = task.model_copy(
                update={"status": TaskStatus.FAILED}
            )

            # Continue with the next research task.
            continue

        # Remove evidence that has already been collected.
        unique_evidence = deduplicate_evidence(
            evidence,
            new_evidence,
        )

        # Add unique evidence to our local evidence list.
        evidence.extend(unique_evidence)

        logger.info(
            "Search processed. Valid results: %d, New evidence: %d",
            len(new_evidence),
            len(unique_evidence),
        )

        # Store errors encountered while processing results.
        errors.extend(processing_errors)

        if processing_errors:
            logger.warning(
                "Search result processing errors. Task ID: %s, Count: %d",
                task.task_id,
                len(processing_errors),
            )

        # Check whether the search returned valid evidence.
        if new_evidence:
            status = TaskStatus.COMPLETED
        else:
            status = TaskStatus.FAILED

            logger.warning(
                "No valid evidence found. Task ID: %s",
                task.task_id,
            )

            # Record why the research task failed.
            errors.append(
                f"Task {task.task_id}: No valid evidence found"
            )

        # Create an updated task without modifying the original.
        tasks[index] = task.model_copy(
            update={"status": status}
        )

        logger.debug(
            "Task status updated. Task ID: %s, Status: %s",
            task.task_id,
            status.value,
        )

    logger.info(
        "Research iteration finished. Total evidence: %d, Search calls: %d",
        len(evidence),
        search_call_count,
    )

    # Return updated information to LangGraph.
    return {
        "research_tasks": tasks,
        "evidence": evidence,
        "errors": errors,
        "search_call_count": search_call_count,
        "termination_reason": termination_reason,
        "iteration_count": state["iteration_count"] + 1,
    }