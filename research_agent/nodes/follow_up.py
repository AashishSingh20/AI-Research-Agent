from research_agent.config import get_settings
from research_agent.models import ResearchTask
from research_agent.state import ResearchState


def follow_up_node(state: ResearchState) -> dict:
    """Generate additional research tasks from evaluation."""

    settings = get_settings()
    evaluation = state["evaluation"]

    # No follow-up tasks can be generated without an evaluation.
    if evaluation is None:
        return {}
    
    # Skip additional research only when the evidence is sufficient
    # and no critical research requirements remain unsupported.
    if (
        evaluation.is_sufficient
        and not evaluation.critical_missing_information
    ):
        return {}

    # Copy existing research tasks.
    tasks = list(state["research_tasks"])

    # Calculate the remaining search budget.
    remaining_budget = (
        settings.max_search_calls - state["search_call_count"]
    )

    # Store existing queries to prevent duplicates.
    existing_queries = {
        task.query.strip().lower()
        for task in tasks
    }

    new_tasks = []

    for query in evaluation.suggested_queries:

        # Respect the remaining search budget.
        if len(new_tasks) >= remaining_budget:
            break

        # Normalize the query.
        normalized_query = query.strip().lower()

        # Skip duplicate queries.
        if normalized_query in existing_queries:
            continue

        # Create a new research task.
        new_tasks.append(
            ResearchTask(
                query=query,
                objective=f"Investigate research gap: {query}",
            )
        )

        # Prevent duplicates within suggested queries.
        existing_queries.add(normalized_query)

    # Stop if no additional tasks could be generated.
    if not new_tasks:
        return {
            "research_tasks": tasks,
            "termination_reason": (
                "search_budget_exhausted"
                if remaining_budget <= 0
                else "no_new_queries"
            ),
        }
    
    # Preserve old tasks and append new tasks.
    return {
        "research_tasks": tasks + new_tasks,
    }