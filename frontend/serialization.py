from datetime import datetime, timezone
from time import monotonic
from uuid import uuid4

from research_agent.models import (
    Evidence,
    EvaluationResult,
    ExecutionMetrics,
    ResearchReport,
    ResearchTask,
)
from research_agent.state import ResearchState

from typing import Literal
from uuid import UUID

from pydantic import (
    AwareDatetime,
    BaseModel,
    Field,
)

STORAGE_SCHEMA_VERSION = 1


class StoredResearchResult(BaseModel):
    """Validate persistent research state."""

    question: str = Field(min_length=1, max_length=1000)

    research_tasks: list[ResearchTask]
    evidence: list[Evidence]

    evaluation: EvaluationResult | None
    last_successful_evaluation: EvaluationResult | None

    iteration_count: int = Field(ge=0, strict=True)
    search_call_count: int = Field(ge=0, strict=True)
    llm_call_count: int = Field(ge=0, strict=True)

    errors: list[str]
    termination_reason: str | None

    final_report: str

    structured_report: ResearchReport | None
    report_evidence: list[Evidence]


class StoredResearchRecord(BaseModel):
    """Validate a complete browser storage record."""

    schema_version: Literal[1]

    report_id: UUID
    created_at: AwareDatetime

    result: StoredResearchResult
    metrics: ExecutionMetrics


def serialize_research_result(
    result: ResearchState,
    metrics: ExecutionMetrics,
) -> dict:
    """Convert a research result into a browser storage record."""

    evaluation = result["evaluation"]

    last_evaluation = result["last_successful_evaluation"]

    structured_report = result["structured_report"]

    return {
        "schema_version": STORAGE_SCHEMA_VERSION,
        "report_id": str(uuid4()),
        "created_at": datetime.now(timezone.utc).isoformat(),

        "result": {
            "question": result["question"],

            "research_tasks": [
                task.model_dump(mode="json")
                for task in result["research_tasks"]
            ],

            "evidence": [
                evidence.model_dump(mode="json")
                for evidence in result["evidence"]
            ],

            "evaluation": (
                evaluation.model_dump(mode="json")
                if evaluation is not None
                else None
            ),

            "last_successful_evaluation": (
                last_evaluation.model_dump(mode="json")
                if last_evaluation is not None
                else None
            ),

            "iteration_count": result["iteration_count"],
            "search_call_count": result["search_call_count"],
            "llm_call_count": result["llm_call_count"],

            "errors": list(result["errors"]),
            "termination_reason": result["termination_reason"],
            "final_report": result["final_report"],

            "structured_report": (
                structured_report.model_dump(mode="json")
                if structured_report is not None
                else None
            ),

            "report_evidence": [
                evidence.model_dump(mode="json")
                for evidence in result["report_evidence"]
            ],
        },

        "metrics": metrics.model_dump(mode="json"),
    }



def deserialize_research_result(
    record: dict,
) -> tuple[ResearchState, ExecutionMetrics]:
    """Validate and reconstruct a stored research result."""

    if record.get("schema_version") != STORAGE_SCHEMA_VERSION:
        raise ValueError("Unsupported storage schema version.")

    validated_record = StoredResearchRecord.model_validate(
        record
    )

    data = validated_record.result

    result: ResearchState = {
        "question": data.question,

        "research_tasks": data.research_tasks,
        "evidence": data.evidence,

        "evaluation": data.evaluation,

        "last_successful_evaluation": (
            data.last_successful_evaluation
        ),

        "iteration_count": data.iteration_count,
        "search_call_count": data.search_call_count,
        "llm_call_count": data.llm_call_count,

        "start_time": monotonic(),

        "errors": data.errors,
        "termination_reason": data.termination_reason,

        "final_report": data.final_report,
        "report_path": None,
        "persist_report": False,

        "structured_report": data.structured_report,
        "report_evidence": data.report_evidence,
    }

    return result, validated_record.metrics
