
from research_agent.models import ResearchPlan, ResearchTask
from research_agent.state import ResearchState
from research_agent.tools.llm import get_llm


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

Research question:
{question}
"""


def planner_node(state: ResearchState) -> dict:
    """Generate an initial research plan."""

    llm = get_llm().with_structured_output(
    ResearchPlan,
    method="json_schema",
    )

    prompt = PLANNER_PROMPT.format(
        question=state["question"]
    )

    plan = llm.invoke(prompt)

    tasks = [
        ResearchTask(
            query=task.query,
            objective=task.objective,
        )
        for task in plan.tasks
    ]

    return {
        "research_tasks": tasks,
        "llm_call_count": state["llm_call_count"] + 1,
    }
