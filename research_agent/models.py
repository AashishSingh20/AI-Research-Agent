from enum import Enum
from typing import Annotated
from uuid import uuid4

from pydantic import BaseModel, Field, HttpUrl, StringConstraints
from typing import Literal

NonEmptyString = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1),
]

class TaskStatus(str, Enum):
    """Possible execution states of a research task."""

    PENDING = "pending"
    COMPLETED = "completed"
    FAILED = "failed"


class ResearchTask(BaseModel):
    task_id: NonEmptyString = Field(
        default_factory=lambda: str(uuid4())
    )
    query: NonEmptyString
    objective: NonEmptyString
    status: TaskStatus = TaskStatus.PENDING
    is_critical: bool = True

    # Identify whether the task belongs to the initial
    # research plan or a follow-up research iteration.
    task_origin: Literal["initial", "follow_up"] = "initial"


class Evidence(BaseModel):
    """Evidence collected from an external research source."""

    source_id: NonEmptyString = Field(
        default_factory=lambda: str(uuid4())
    )
    title: NonEmptyString
    url: HttpUrl
    content: NonEmptyString
    search_query: NonEmptyString

    relevance_score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )

    # Hostname of the research source.
    source_domain: NonEmptyString | None = None

    # Category of the research source.
    source_type: NonEmptyString = "unknown"

    # Estimated credibility based on source characteristics.
    credibility_score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )

ObjectiveAssessmentStatus = Literal[
    "adequate",
    "partially_adequate",
    "inadequate",
]

class ObjectiveAssessment(BaseModel):
    """Represent evidence coverage of an individual research objective."""

    task_id: NonEmptyString

    status: ObjectiveAssessmentStatus

    supporting_source_ids: list[NonEmptyString]

    reasoning: NonEmptyString

class CriticalGapResolution(BaseModel):
    """Represent a previously identified critical gap resolved by evidence."""

    gap: NonEmptyString

    supporting_source_ids: list[NonEmptyString] = Field(
        min_length=1,
    )

    reasoning: NonEmptyString

class RawEvaluationResult(BaseModel):
    """Represent the unverified evaluation returned by the LLM."""

    objective_assessments: list[ObjectiveAssessment]

    is_sufficient: bool

    missing_information: list[NonEmptyString]

    critical_missing_information: list[NonEmptyString]

    resolved_critical_gaps: list[CriticalGapResolution] = Field(
        default_factory=list
    )

    conflicting_information: list[NonEmptyString]

    suggested_queries: list[NonEmptyString]

    reasoning: NonEmptyString

class EvaluationResult(BaseModel):
    is_sufficient: bool

    coverage_score: float = Field(ge=0.0, le=1.0)

    objective_assessments: list[ObjectiveAssessment] = Field(
        default_factory=list
    )

    missing_information: list[NonEmptyString]

    critical_missing_information: list[NonEmptyString] = Field(
        default_factory=list
    )

    conflicting_information: list[NonEmptyString]

    suggested_queries: list[NonEmptyString]

    reasoning: NonEmptyString


class PlannedTask(BaseModel):
    query: NonEmptyString
    objective: NonEmptyString
    is_critical: bool = True


class ResearchPlan(BaseModel):
    """A collection of planned research tasks."""

    tasks: list[PlannedTask] = Field(
        min_length=1,
        max_length=5,
    )

class ReportFinding(BaseModel):
    """Represent an individual research finding with supporting sources."""

    heading: NonEmptyString
    content: NonEmptyString
    source_ids: list[NonEmptyString] = Field(min_length=1)  

class ResearchReport(BaseModel):
    """Represent a structured research report."""

    title: NonEmptyString
    executive_summary: NonEmptyString
    findings: list[ReportFinding] = Field(min_length=1)
    limitations: list[NonEmptyString]
    conclusion: NonEmptyString


class ExecutionMetrics(BaseModel):
    """Represent measurable results of a research execution."""

    # Total execution duration in seconds.
    duration_seconds: float = Field(ge=0.0)

    # Research task statistics.
    total_tasks: int = Field(ge=0)
    completed_tasks: int = Field(ge=0)
    failed_tasks: int = Field(ge=0)
    pending_tasks: int = Field(ge=0)

    # Evidence and resource usage.
    evidence_count: int = Field(ge=0)
    iteration_count: int = Field(ge=0)
    llm_call_count: int = Field(ge=0)
    search_call_count: int = Field(ge=0)

    # Percentage of configured budgets consumed.
    time_budget_used_percent: float = Field(ge=0.0)
    iteration_budget_used_percent: float = Field(ge=0.0)
    llm_budget_used_percent: float = Field(ge=0.0)
    search_budget_used_percent: float = Field(ge=0.0)

    # Research evaluation statistics.
    coverage_score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )

    # Execution outcome.
    termination_reason: str | None = None
    error_count: int = Field(ge=0)

    # Report availability and storage status.
    report_generated: bool
    report_saved: bool

GroundingStatus = Literal[
    "supported",
    "partially_supported",
    "unsupported",
    "contradicted",
]


class FindingGroundingAssessment(BaseModel):
    """Store the grounding assessment of an individual finding."""

    finding_index: int = Field(ge=0)

    status: GroundingStatus

    reasoning: NonEmptyString


class GroundednessAssessment(BaseModel):
    """Store grounding assessments for a research report."""

    assessments: list[FindingGroundingAssessment] = Field(
        min_length=1,
    )