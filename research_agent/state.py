from typing import TypedDict
from time import monotonic

from research_agent.models import (
    ResearchTask,
    Evidence,
    EvaluationResult,
    ResearchReport,
)

class ResearchState(TypedDict):
    """Shared state of the research agent workflow."""

    question: str

    research_tasks: list[ResearchTask]
    evidence: list[Evidence]
    evaluation: EvaluationResult | None

    # NEW: Preserve the most recent successful evaluation.
    last_successful_evaluation: EvaluationResult | None

    iteration_count: int
    search_call_count: int
    llm_call_count: int

    start_time: float

    errors: list[str]
    termination_reason: str | None

    final_report: str
    report_path: str | None

    # Control whether reports are saved to the filesystem.
    persist_report: bool

    # Preserve structured report for quality evaluation.
    structured_report: ResearchReport | None

    # Preserve the exact evidence supplied to the reporter.
    report_evidence: list[Evidence]

def initialize_state(
    question: str,
    *,
    persist_report: bool = True,
) -> ResearchState:
    """Create a fresh state for a research execution."""

    question = question.strip()

    if not question:
        raise ValueError("Research question cannot be empty.")

    return {
        "question": question,
        "research_tasks": [],
        "evidence": [],
        "evaluation": None,

        # NEW: No successful evaluation exists initially.
        "last_successful_evaluation": None,

        "iteration_count": 0,
        "search_call_count": 0,
        "llm_call_count": 0,
        "start_time": monotonic(),
        "errors": [],
        "termination_reason": None,
        "final_report": "",
        "report_path": None,
        "persist_report": persist_report,
        "structured_report": None,
        "report_evidence": [],
    }