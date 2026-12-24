import pytest
import json

from research_agent.models import (
    ResearchReport,
    ReportFinding,
    FindingGroundingAssessment,
    GroundednessAssessment,
)

from research_agent.models import Evidence
from research_agent.utils.groundedness import (
    prepare_groundedness_context,
)

from research_agent.utils.groundedness import (
    calculate_groundedness,
)

from unittest.mock import patch

from langchain_core.messages import SystemMessage, HumanMessage

from research_agent.utils.groundedness import (
    assess_groundedness,
    GROUNDEDNESS_PROMPT,
)


def create_report(total_findings: int) -> ResearchReport:
    """Create a sample research report for testing."""

    return ResearchReport(
        title="Sample Research",
        executive_summary="Sample research summary.",
        findings=[
            ReportFinding(
                heading=f"Finding {index + 1}",
                content="Sample research finding.",
                source_ids=["source-1"],
            )
            for index in range(total_findings)
        ],
        limitations=[],
        conclusion="Sample research conclusion.",
    )


@pytest.mark.parametrize(
    "statuses, expected",
    [
        (["supported"], 1.0),
        (["supported", "supported"], 1.0),
        (["partially_supported", "partially_supported"], 0.5),
        (["unsupported", "unsupported"], 0.0),
        (["contradicted", "contradicted"], 0.0),
        (
            ["supported", "partially_supported", "unsupported"],
            0.5,
        ),
        (
            ["supported", "partially_supported", "contradicted",
             "supported"],
            0.625,
        ),
    ],
)
def test_calculate_groundedness(statuses, expected):
    """Verify groundedness scores for different assessments."""

    report = create_report(len(statuses))

    assessment = GroundednessAssessment(
        assessments=[
            FindingGroundingAssessment(
                finding_index=index,
                status=status,
                reasoning="Sample assessment reasoning.",
            )
            for index, status in enumerate(statuses)
        ]
    )

    result = calculate_groundedness(report, assessment)

    assert result == pytest.approx(expected)

def create_assessment(indexes: list[int]) -> GroundednessAssessment:
    """Create sample assessments for the given finding indexes."""

    return GroundednessAssessment(
        assessments=[
            FindingGroundingAssessment(
                finding_index=index,
                status="supported",
                reasoning="Sample assessment reasoning.",
            )
            for index in indexes
        ]
    )


def test_duplicate_finding_assessment():
    report = create_report(2)
    assessment = create_assessment([0, 0])

    with pytest.raises(
        ValueError,
        match="Duplicate finding assessment",
    ):
        calculate_groundedness(report, assessment)


def test_missing_finding_assessment():
    report = create_report(3)
    assessment = create_assessment([0, 1])

    with pytest.raises(
        ValueError,
        match="Not all report findings were assessed",
    ):
        calculate_groundedness(report, assessment)


def test_invalid_finding_index():
    report = create_report(2)
    assessment = create_assessment([0, 2])

    with pytest.raises(
        ValueError,
        match="Invalid finding index",
    ):
        calculate_groundedness(report, assessment)


def test_unordered_finding_assessments():
    report = create_report(3)
    assessment = create_assessment([2, 0, 1])

    result = calculate_groundedness(report, assessment)

    assert result == pytest.approx(1.0)

def create_evidence(source_id: str) -> Evidence:
    """Create sample evidence for testing."""

    return Evidence(
        source_id=source_id,
        title=f"Source {source_id}",
        url=f"https://example.com/{source_id}",
        content=f"Evidence content for {source_id}.",
        search_query="Sample research query",
    )


def test_groundedness_context_only_cited_evidence():
    report = create_report(1)

    evidence = [
        create_evidence("source-1"),
        create_evidence("source-2"),
    ]

    context = json.loads(
        prepare_groundedness_context(report, evidence)
    )

    assert set(context["cited_evidence"]) == {"source-1"}


def test_groundedness_context_deduplicates_sources():
    report = create_report(3)
    evidence = [create_evidence("source-1")]

    context = json.loads(
        prepare_groundedness_context(report, evidence)
    )

    assert len(context["findings"]) == 3
    assert len(context["cited_evidence"]) == 1


def test_groundedness_context_preserves_findings():
    report = create_report(2)
    evidence = [create_evidence("source-1")]

    context = json.loads(
        prepare_groundedness_context(report, evidence)
    )

    for index, finding in enumerate(report.findings):
        result = context["findings"][index]

        assert result["finding_index"] == index
        assert result["heading"] == finding.heading
        assert result["content"] == finding.content
        assert result["source_ids"] == finding.source_ids


def test_groundedness_context_preserves_evidence():
    report = create_report(1)
    source = create_evidence("source-1")

    context = json.loads(
        prepare_groundedness_context(report, [source])
    )

    result = context["cited_evidence"]["source-1"]

    assert result["title"] == source.title
    assert result["url"] == str(source.url)
    assert result["content"] == source.content


def test_groundedness_context_rejects_unknown_citation():
    report = create_report(1)
    evidence = [create_evidence("source-2")]

    with pytest.raises(ValueError, match="Unknown source ID"):
        prepare_groundedness_context(report, evidence)


def test_groundedness_context_rejects_duplicate_source_ids():
    report = create_report(1)

    evidence = [
        create_evidence("source-1"),
        create_evidence("source-1"),
    ]

    with pytest.raises(ValueError, match="Duplicate source ID"):
        prepare_groundedness_context(report, evidence)

@patch("research_agent.utils.groundedness.get_llm")
def test_assess_groundedness_success(mock_get_llm):
    report = create_report(2)
    evidence = [create_evidence("source-1")]

    expected = create_assessment([0, 1])

    mock_llm = mock_get_llm.return_value
    mock_structured_llm = mock_llm.with_structured_output.return_value
    mock_structured_llm.invoke.return_value = expected

    result = assess_groundedness(report, evidence)

    assert result == expected

    mock_get_llm.assert_called_once()

    mock_llm.with_structured_output.assert_called_once_with(
        GroundednessAssessment,
        method="json_schema",
        strict=True,
    )

    mock_structured_llm.invoke.assert_called_once()

    messages = mock_structured_llm.invoke.call_args.args[0]

    assert len(messages) == 2
    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[1], HumanMessage)
    assert messages[0].content == GROUNDEDNESS_PROMPT

    context = json.loads(messages[1].content)

    assert len(context["findings"]) == 2
    assert set(context["cited_evidence"]) == {"source-1"}


@patch("research_agent.utils.groundedness.get_llm")
def test_assess_groundedness_invalid_response(mock_get_llm):
    report = create_report(1)
    evidence = [create_evidence("source-1")]

    mock_llm = mock_get_llm.return_value
    mock_structured_llm = mock_llm.with_structured_output.return_value
    mock_structured_llm.invoke.return_value = None

    with pytest.raises(
        ValueError,
        match="Invalid groundedness assessment response",
    ):
        assess_groundedness(report, evidence)


@patch("research_agent.utils.groundedness.get_llm")
def test_assess_groundedness_incomplete_response(mock_get_llm):
    report = create_report(2)
    evidence = [create_evidence("source-1")]

    mock_llm = mock_get_llm.return_value
    mock_structured_llm = mock_llm.with_structured_output.return_value
    mock_structured_llm.invoke.return_value = create_assessment([0])

    with pytest.raises(
        ValueError,
        match="Not all report findings were assessed",
    ):
        assess_groundedness(report, evidence)


@patch("research_agent.utils.groundedness.get_llm")
def test_assess_groundedness_invalid_citation(mock_get_llm):
    report = create_report(1)
    evidence = [create_evidence("source-2")]

    with pytest.raises(ValueError, match="Unknown source ID"):
        assess_groundedness(report, evidence)

    mock_get_llm.assert_not_called()


@patch("research_agent.utils.groundedness.get_llm")
def test_assess_groundedness_llm_failure(mock_get_llm):
    report = create_report(1)
    evidence = [create_evidence("source-1")]

    mock_llm = mock_get_llm.return_value
    mock_structured_llm = mock_llm.with_structured_output.return_value

    mock_structured_llm.invoke.side_effect = RuntimeError(
        "LLM request failed"
    )

    with pytest.raises(RuntimeError, match="LLM request failed"):
        assess_groundedness(report, evidence)