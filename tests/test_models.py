import pytest
from pydantic import ValidationError

from research_agent.models import (
    ResearchTask,
    TaskStatus,
    Evidence,
    EvaluationResult,
    ReportFinding,
    ResearchReport,
    FindingGroundingAssessment,
    GroundednessAssessment,
    ObjectiveAssessment,
    RawEvaluationResult,
    CriticalGapResolution,
)


# ResearchTask tests

def test_research_task_defaults():
    task = ResearchTask(
        query="RAG architecture",
        objective="Understand RAG",
    )

    assert task.task_id
    assert task.status == TaskStatus.PENDING


def test_research_task_unique_ids():
    task1 = ResearchTask(query="Query 1", objective="Objective 1")
    task2 = ResearchTask(query="Query 2", objective="Objective 2")

    assert task1.task_id != task2.task_id


@pytest.mark.parametrize("query", ["", " ", "   "])
def test_research_task_invalid_query(query):
    with pytest.raises(ValidationError):
        ResearchTask(
            query=query,
            objective="Understand RAG",
        )


def test_research_task_invalid_status():
    with pytest.raises(ValidationError):
        ResearchTask(
            query="RAG architecture",
            objective="Understand RAG",
            status="unknown",
        )


# Evidence tests

def test_evidence_valid():
    evidence = Evidence(
        title="Research Paper",
        url="https://example.com/paper",
        content="Sample research content",
        search_query="RAG architecture",
        relevance_score=0.85,
    )

    assert evidence.source_id
    assert evidence.relevance_score == 0.85


def test_evidence_invalid_url():
    with pytest.raises(ValidationError):
        Evidence(
            title="Research Paper",
            url="invalid-url",
            content="Sample content",
            search_query="RAG architecture",
        )


@pytest.mark.parametrize("score", [-0.1, 1.1])
def test_evidence_invalid_relevance_score(score):
    with pytest.raises(ValidationError):
        Evidence(
            title="Research Paper",
            url="https://example.com/paper",
            content="Sample content",
            search_query="RAG architecture",
            relevance_score=score,
        )

def test_evidence_source_metadata_defaults():
    """Verify backward compatibility of source metadata."""

    evidence = Evidence(
        title="Research Paper",
        url="https://example.com/paper",
        content="Sample content",
        search_query="RAG architecture",
    )

    assert evidence.source_domain is None
    assert evidence.source_type == "unknown"
    assert evidence.credibility_score is None


@pytest.mark.parametrize("score", [0.0, 0.85, 1.0])
def test_evidence_valid_source_metadata(score):
    """Verify valid source quality metadata."""

    evidence = Evidence(
        title="Research Paper",
        url="https://arxiv.org/abs/1706.03762",
        content="Sample research content",
        search_query="Transformer architecture",
        source_domain="arxiv.org",
        source_type="academic",
        credibility_score=score,
    )

    assert evidence.source_domain == "arxiv.org"
    assert evidence.source_type == "academic"
    assert evidence.credibility_score == score


@pytest.mark.parametrize("score", [-0.1, 1.1])
def test_evidence_invalid_credibility_score(score):
    """Reject credibility scores outside the valid range."""

    with pytest.raises(ValidationError):
        Evidence(
            title="Research Paper",
            url="https://example.com/paper",
            content="Sample content",
            search_query="RAG architecture",
            credibility_score=score,
        )


@pytest.mark.parametrize(
    "field",
    ["source_domain", "source_type"],
)
@pytest.mark.parametrize("value", ["", " ", "   "])
def test_evidence_invalid_source_metadata(field, value):
    """Reject empty or whitespace-only source metadata."""

    data = {
        "title": "Research Paper",
        "url": "https://example.com/paper",
        "content": "Sample content",
        "search_query": "RAG architecture",
    }

    data[field] = value

    with pytest.raises(ValidationError):
        Evidence(**data)


# EvaluationResult tests

def test_evaluation_result_valid():
    result = EvaluationResult(
        is_sufficient=False,
        coverage_score=0.6,
        missing_information=["Experimental evidence"],
        conflicting_information=[],
        suggested_queries=["RAG benchmark studies"],
        reasoning="More evidence is required.",
    )

    assert result.is_sufficient is False
    assert result.coverage_score == 0.6


@pytest.mark.parametrize("score", [-0.1, 1.1])
def test_evaluation_invalid_coverage_score(score):
    with pytest.raises(ValidationError):
        EvaluationResult(
            is_sufficient=False,
            coverage_score=score,
            missing_information=[],
            conflicting_information=[],
            suggested_queries=[],
            reasoning="Evaluation completed.",
        )

# ReportFinding tests

def test_report_finding_valid():
    finding = ReportFinding(
        heading="Task Automation",
        content="AI agents can automate tasks.",
        source_ids=["source-1", "source-2"],
    )

    assert finding.heading == "Task Automation"
    assert len(finding.source_ids) == 2


@pytest.mark.parametrize("source_ids", [[], [""], [" "]])
def test_report_finding_invalid_source_ids(source_ids):
    with pytest.raises(ValidationError):
        ReportFinding(
            heading="Task Automation",
            content="AI agents can automate tasks.",
            source_ids=source_ids,
        )


@pytest.mark.parametrize("heading", ["", " ", "   "])
def test_report_finding_invalid_heading(heading):
    with pytest.raises(ValidationError):
        ReportFinding(
            heading=heading,
            content="AI agents can automate tasks.",
            source_ids=["source-1"],
        )


@pytest.mark.parametrize("content", ["", " ", "   "])
def test_report_finding_invalid_content(content):
    with pytest.raises(ValidationError):
        ReportFinding(
            heading="Task Automation",
            content=content,
            source_ids=["source-1"],
        )

# ResearchReport tests

def test_research_report_valid():
    report = ResearchReport(
        title="Agentic AI Research",
        executive_summary="Overview of Agentic AI.",
        findings=[
            ReportFinding(
                heading="Automation",
                content="AI agents can automate tasks.",
                source_ids=["source-1"],
            )
        ],
        limitations=["Limited experimental evidence."],
        conclusion="Agentic AI supports automation.",
    )

    assert report.title == "Agentic AI Research"
    assert len(report.findings) == 1
    assert isinstance(report.findings[0], ReportFinding)
    assert report.findings[0].source_ids == ["source-1"]


def test_research_report_empty_findings():
    with pytest.raises(ValidationError):
        ResearchReport(
            title="Research Report",
            executive_summary="Research summary.",
            findings=[],
            limitations=[],
            conclusion="Research conclusion.",
        )


@pytest.mark.parametrize(
    "field",
    ["title", "executive_summary", "conclusion"],
)
@pytest.mark.parametrize("value", ["", " ", "   "])
def test_research_report_invalid_fields(field, value):
    data = {
        "title": "Research Report",
        "executive_summary": "Research summary.",
        "findings": [
            ReportFinding(
                heading="Automation",
                content="AI agents can automate tasks.",
                source_ids=["source-1"],
            )
        ],
        "limitations": [],
        "conclusion": "Research conclusion.",
    }

    data[field] = value

    with pytest.raises(ValidationError):
        ResearchReport(**data)

@pytest.mark.parametrize(
    "status",
    [
        "supported",
        "partially_supported",
        "unsupported",
        "contradicted",
    ],
)
def test_valid_finding_grounding_assessment(status):
    assessment = FindingGroundingAssessment(
        finding_index=0,
        status=status,
        reasoning="Sample assessment reasoning.",
    )

    assert assessment.finding_index == 0
    assert assessment.status == status


def test_invalid_grounding_status():
    with pytest.raises(ValidationError):
        FindingGroundingAssessment(
            finding_index=0,
            status="unknown",
            reasoning="Sample reasoning.",
        )


def test_invalid_finding_index():
    with pytest.raises(ValidationError):
        FindingGroundingAssessment(
            finding_index=-1,
            status="supported",
            reasoning="Sample reasoning.",
        )


@pytest.mark.parametrize("reasoning", ["", " ", "   "])
def test_invalid_grounding_reasoning(reasoning):
    with pytest.raises(ValidationError):
        FindingGroundingAssessment(
            finding_index=0,
            status="supported",
            reasoning=reasoning,
        )


def test_valid_groundedness_assessment():
    finding = FindingGroundingAssessment(
        finding_index=0,
        status="supported",
        reasoning="Evidence supports the finding.",
    )

    assessment = GroundednessAssessment(
        assessments=[finding],
    )

    assert len(assessment.assessments) == 1
    assert assessment.assessments[0] == finding


def test_empty_groundedness_assessment():
    with pytest.raises(ValidationError):
        GroundednessAssessment(assessments=[])

def test_research_task_default_origin():
    """Verify that research tasks default to initial."""

    task = ResearchTask(
        query="Hydrogen storage",
        objective="Understand storage safety",
    )

    assert task.task_origin == "initial"


def test_research_task_follow_up_origin():
    """Verify that follow-up tasks can be identified."""

    task = ResearchTask(
        query="Hydrogen leakage risks",
        objective="Investigate leakage risks",
        is_critical=False,
        task_origin="follow_up",
    )

    assert task.task_origin == "follow_up"
    assert task.is_critical is False


@pytest.mark.parametrize(
    "origin",
    ["unknown", "", " ", "planner"],
)
def test_research_task_invalid_origin(origin):
    """Reject unsupported task origins."""

    with pytest.raises(ValidationError):
        ResearchTask(
            query="Hydrogen storage",
            objective="Understand storage safety",
            task_origin=origin,
        )

@pytest.mark.parametrize(
    "status",
    ["adequate", "partially_adequate", "inadequate"],
)
def test_objective_assessment_valid_status(status):
    assessment = ObjectiveAssessment(
        task_id="task-1",
        status=status,
        supporting_source_ids=["source-1"],
        reasoning="Evidence was assessed.",
    )

    assert assessment.status == status


@pytest.mark.parametrize(
    "status",
    ["unknown", "completed", "", "supported"],
)
def test_objective_assessment_invalid_status(status):
    with pytest.raises(ValidationError):
        ObjectiveAssessment(
            task_id="task-1",
            status=status,
            supporting_source_ids=["source-1"],
            reasoning="Evidence was assessed.",
        )


@pytest.mark.parametrize(
    "field",
    ["task_id", "reasoning"],
)
def test_objective_assessment_empty_field(field):
    data = {
        "task_id": "task-1",
        "status": "adequate",
        "supporting_source_ids": ["source-1"],
        "reasoning": "Evidence supports the objective.",
    }

    data[field] = " "

    with pytest.raises(ValidationError):
        ObjectiveAssessment(**data)


def test_objective_assessment_without_sources():
    assessment = ObjectiveAssessment(
        task_id="task-1",
        status="inadequate",
        supporting_source_ids=[],
        reasoning="No supporting evidence found.",
    )

    assert assessment.supporting_source_ids == []

def test_raw_evaluation_result_valid():
    result = RawEvaluationResult(
        objective_assessments=[
            ObjectiveAssessment(
                task_id="task-1",
                status="adequate",
                supporting_source_ids=["source-1"],
                reasoning="Evidence covers the objective.",
            )
        ],
        is_sufficient=True,
        missing_information=[],
        critical_missing_information=[],
        conflicting_information=[],
        suggested_queries=[],
        reasoning="All objectives are covered.",
    )

    assert result.is_sufficient is True
    assert len(result.objective_assessments) == 1
    assert result.objective_assessments[0].task_id == "task-1"


def test_raw_evaluation_result_missing_assessments():
    with pytest.raises(ValidationError):
        RawEvaluationResult(
            is_sufficient=True,
            missing_information=[],
            critical_missing_information=[],
            conflicting_information=[],
            suggested_queries=[],
            reasoning="All objectives are covered.",
        )


def test_evaluation_result_default_assessments():
    result = EvaluationResult(
        is_sufficient=False,
        coverage_score=0.5,
        missing_information=["Safety risks"],
        conflicting_information=[],
        suggested_queries=["Investigate safety risks"],
        reasoning="More evidence is required.",
    )

    assert result.objective_assessments == []

# Critical-gap resolution tests

def test_critical_gap_resolution_valid():
    resolution = CriticalGapResolution(
        gap="Patient safety risks",
        supporting_source_ids=["source-1", "source-2"],
        reasoning="Evidence addresses patient safety risks.",
    )

    assert resolution.gap == "Patient safety risks"
    assert len(resolution.supporting_source_ids) == 2


@pytest.mark.parametrize(
    "field",
    ["gap", "reasoning"],
)
@pytest.mark.parametrize("value", ["", " ", "   "])
def test_critical_gap_resolution_invalid_fields(field, value):
    data = {
        "gap": "Patient safety risks",
        "supporting_source_ids": ["source-1"],
        "reasoning": "Evidence resolves the gap.",
    }

    data[field] = value

    with pytest.raises(ValidationError):
        CriticalGapResolution(**data)


@pytest.mark.parametrize(
    "source_ids",
    [[], [""], [" "], ["source-1", ""]],
)
def test_critical_gap_resolution_invalid_sources(source_ids):
    with pytest.raises(ValidationError):
        CriticalGapResolution(
            gap="Patient safety risks",
            supporting_source_ids=source_ids,
            reasoning="Evidence resolves the gap.",
        )


@pytest.fixture
def raw_evaluation_data():
    return {
        "objective_assessments": [],
        "is_sufficient": False,
        "missing_information": [],
        "critical_missing_information": [],
        "conflicting_information": [],
        "suggested_queries": [],
        "reasoning": "Evaluation completed.",
    }


def test_raw_evaluation_default_resolved_gaps(
    raw_evaluation_data,
):
    result = RawEvaluationResult(**raw_evaluation_data)

    assert result.resolved_critical_gaps == []


def test_raw_evaluation_with_resolved_gaps(
    raw_evaluation_data,
):
    resolution = CriticalGapResolution(
        gap="Patient safety risks",
        supporting_source_ids=["source-1"],
        reasoning="Evidence resolves the gap.",
    )

    result = RawEvaluationResult(
        **raw_evaluation_data,
        resolved_critical_gaps=[resolution],
    )

    assert len(result.resolved_critical_gaps) == 1
    assert result.resolved_critical_gaps[0] == resolution


def test_raw_evaluation_independent_resolution_lists(
    raw_evaluation_data,
):
    first = RawEvaluationResult(**raw_evaluation_data)
    second = RawEvaluationResult(**raw_evaluation_data)

    first.resolved_critical_gaps.append(
        CriticalGapResolution(
            gap="Patient safety risks",
            supporting_source_ids=["source-1"],
            reasoning="Evidence resolves the gap.",
        )
    )

    assert len(first.resolved_critical_gaps) == 1
    assert second.resolved_critical_gaps == []