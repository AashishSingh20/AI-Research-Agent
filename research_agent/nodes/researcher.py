from research_agent.config import get_settings
from research_agent.models import TaskStatus
from research_agent.state import ResearchState, initialize_state

from research_agent.tools.search import (
    search_web,
    process_search_response,
    deduplicate_evidence,
)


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

    # Loop through all research tasks.
    for index, task in enumerate(tasks):

        # Skip tasks that are already completed or failed.
        if task.status != TaskStatus.PENDING:
            continue

        # Check whether the maximum search limit is reached.
        if search_call_count >= settings.max_search_calls:
            termination_reason = "search_budget_exhausted"
            break

        # Count the search attempt before making the request.
        search_call_count += 1

        try:
            # Perform the web search.
            response = search_web(task.query)

            # Validate and convert search results.
            new_evidence, processing_errors = process_search_response(
                response,
                task.query,
            )

        except Exception as exc:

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

        # Store errors encountered while processing results.
        errors.extend(processing_errors)

        # Check whether the search returned valid evidence.
        if new_evidence:
            status = TaskStatus.COMPLETED
        else:
            status = TaskStatus.FAILED

            # Record why the research task failed.
            errors.append(
                f"Task {task.task_id}: No valid evidence found"
            )

        # Create an updated task without modifying the original.
        tasks[index] = task.model_copy(
            update={"status": status}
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

def test_researcher_iteration_count():
    state = initialize_state("What is Agentic AI?")

    state["iteration_count"] = 1

    result = researcher_node(state)

    assert result["iteration_count"] == 2
    assert state["iteration_count"] == 1