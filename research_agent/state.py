from typing import TypedDict
from time import monotonic

from research_agent.models import (
    ResearchTask,
    Evidence,
    EvaluationResult,
)

class ResearchState(TypedDict):
    """Shared state of the research agent workflow."""

    question: str

    research_tasks: list[ResearchTask]
    evidence: list[Evidence]
    evaluation: EvaluationResult | None  #This means the evaluation can contain either an Evaluation Result object or None

    iteration_count: int
    search_call_count: int
    llm_call_count: int

    start_time: float

    errors: list[str]
    termination_reason: str | None

    final_report: str
    report_path: str | None


def initialize_state(question: str) -> ResearchState:
    """Create a fresh state for a research execution."""

    question = question.strip()

    if not question:
        raise ValueError("Research question cannot be empty.")

    return {
        "question": question,
        "research_tasks": [],
        "evidence": [],
        "evaluation": None,
        "iteration_count": 0,
        "search_call_count": 0,
        "llm_call_count": 0,
        "start_time": monotonic(),
        "errors": [],
        "termination_reason": None,
        "final_report": "",
        "report_path": None,
    }

