from research_agent.models import ResearchPlan, ResearchTask
from research_agent.state import ResearchState
from research_agent.tools.llm import get_llm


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

    # Configure the LLM to return a validated ResearchPlan object.
    llm = get_llm().with_structured_output(
        ResearchPlan,
        method="json_schema",
    )

    # Insert the user's research question into the prompt.
    prompt = PLANNER_PROMPT.format(
        question=state["question"]
    )

    # Send the prompt to the LLM and receive the research plan.
    plan = llm.invoke(prompt)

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
        tasks = [
            task.model_copy(update={"is_critical": True})
            for task in tasks
        ]

    # Return state updates without directly modifying the input state.
    return {
        "research_tasks": tasks,
        "llm_call_count": state["llm_call_count"] + 1,
    }