from research_agent.models import ResearchPlan, ResearchTask
from research_agent.state import ResearchState
from research_agent.tools.llm import get_llm
from research_agent.utils.logger import get_logger
from research_agent.utils.retry import invoke_with_retry
from research_agent.utils.budget import BudgetExceededError

from research_agent.utils.budget import (
    get_research_llm_blocking_reason,
)

# Create a logger for the planner module.
logger = get_logger(__name__)


# Instructions that guide the LLM in creating a research plan.
PLANNER_PROMPT = """
You are a research planning agent.

Break the user's research question into 1 to 5 research tasks.

Rules:
- Generate queries suitable for web search engines.
- Each task must have a clear research objective.
- Cover different aspects of the research question.
- Avoid duplicate or overlapping queries.
- Focus on finding existing evidence and published information.
- Do not propose conducting new experiments or user studies.
- Identify tasks that are essential to answering the research question.
- Set is_critical to True for essential research tasks.
- Set is_critical to False for optional or supporting research tasks.
- Ensure at least one task is critical.
- Do not classify essential information as optional.

Research question:
{question}
"""


def planner_node(state: ResearchState) -> dict:
    """Generate structured research tasks from the user's question."""

    logger.info("Research planning started")

    # Check available resources before initializing the LLM.
    blocking_reason = (
        state["termination_reason"]
        or get_research_llm_blocking_reason(
            start_time=state["start_time"],
            llm_call_count=state["llm_call_count"],
        )
    )

    # Stop planning if the research budget is exhausted.
    if blocking_reason is not None:

        logger.warning(
            "Planning skipped. Reason: %s",
            blocking_reason,
        )

        return {
            "research_tasks": [],
            "llm_call_count": state["llm_call_count"],
            "termination_reason": blocking_reason,
        }

    # Initialize the LLM and configure structured output.
    try:
        llm = get_llm().with_structured_output(
            ResearchPlan,
            method="json_schema",
        )
    
    except Exception as exc:
    
        logger.error(
            "Planner initialization failed. Error type: %s",
            type(exc).__name__,
        )
    
        # Copy existing errors to avoid modifying the input state.
        errors = list(state["errors"])
    
        errors.append(
            f"Planner initialization failed: {type(exc).__name__}"
        )
    
        # Return a controlled failure without making an LLM request.
        return {
            "research_tasks": [],
            "llm_call_count": state["llm_call_count"],
            "errors": errors,
            "termination_reason": "planning_failed",
        }

    # Insert the user's research question into the prompt.
    prompt = PLANNER_PROMPT.format(
        question=state["question"]
    )

    logger.debug("Sending planning request to LLM")

    # Send the prompt to the LLM and receive the research plan.
    # Generate the research plan using controlled retries.
    plan, llm_call_count, error = invoke_with_retry(
        generator=llm,
        prompt=prompt,
        llm_call_count=state["llm_call_count"],
        start_time=state["start_time"],
        reserve_for_report=True,
    )

    # Handle budget exhaustion separately from API failures.
    if isinstance(error, BudgetExceededError):

        logger.warning(
            "Planning stopped. Reason: %s",
            error.reason,
        )

        return {
            "research_tasks": [],
            "llm_call_count": llm_call_count,
            "termination_reason": error.reason,
        }

    # Handle unsuccessful planning without crashing the workflow.
    if error is not None or plan is None:

        logger.error(
            "Research planning failed. Error type: %s",
            type(error).__name__ if error is not None else "EmptyResponse",
        )

        errors = list(state["errors"])

        errors.append(
            "Research planning failed: "
            + (type(error).__name__ if error is not None else "EmptyResponse")
        )

        return {
            "research_tasks": [],
            "llm_call_count": llm_call_count,
            "errors": errors,
            "termination_reason": "planning_failed",
        }

    # Convert planned tasks into trackable research tasks.
    # Preserve the critical flag so the evaluator can identify
    # essential information that must not be overlooked.
    tasks = [
        ResearchTask(
            query=task.query,
            objective=task.objective,
            is_critical=task.is_critical,
        )
        for task in plan.tasks
    ]

    # Ensure the research plan contains at least one critical task.
    # If the LLM marks every task as optional, treat all tasks
    # as critical rather than risk overlooking essential information.
    if not any(task.is_critical for task in tasks):

        logger.warning(
            "No critical tasks identified. Marking all tasks as critical"
        )

        tasks = [
            task.model_copy(update={"is_critical": True})
            for task in tasks
        ]

    critical_count = sum(task.is_critical for task in tasks)

    logger.info(
        "Research plan generated. Total tasks: %d, Critical tasks: %d",
        len(tasks),
        critical_count,
    )

    # Return state updates without directly modifying the input state.
    return {
        "research_tasks": tasks,
        "llm_call_count": llm_call_count,
    }