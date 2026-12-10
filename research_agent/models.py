from enum import Enum
from typing import Annotated
from uuid import uuid4

from pydantic import BaseModel, Field, HttpUrl, StringConstraints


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


class EvaluationResult(BaseModel):
    is_sufficient: bool

    coverage_score: float = Field(ge=0.0, le=1.0)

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