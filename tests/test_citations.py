import pytest

from research_agent.models import (
    Evidence,
    ReportFinding,
    ResearchReport,
)

from research_agent.utils.citations import (
    build_evidence_map,
    validate_citations,
    build_citation_map,
    build_references,
    calculate_citation_validity,
)


def test_build_evidence_map_valid():
    evidence = Evidence(
        source_id="source-1",
        title="Research Paper",
        url="https://example.com/paper",
        content="Sample research content.",
        search_query="Agentic AI",
    )

    result = build_evidence_map([evidence])

    assert len(result) == 1
    assert result["source-1"] == evidence


def test_build_evidence_map_empty():
    result = build_evidence_map([])

    assert result == {}


def test_build_evidence_map_duplicate_ids():
    evidence1 = Evidence(
        source_id="source-1",
        title="Paper 1",
        url="https://example.com/paper1",
        content="First research content.",
        search_query="Agentic AI",
    )

    evidence2 = Evidence(
        source_id="source-1",
        title="Paper 2",
        url="https://example.com/paper2",
        content="Second research content.",
        search_query="Agentic AI",
    )

    with pytest.raises(ValueError, match="Duplicate source ID"):
        build_evidence_map([evidence1, evidence2])

def test_validate_citations_valid():
    evidence = Evidence(
        source_id="source-1",
        title="Research Paper",
        url="https://example.com/paper",
        content="Sample research content.",
        search_query="Agentic AI",
    )

    report = ResearchReport(
        title="Agentic AI Research",
        executive_summary="Research summary.",
        findings=[
            ReportFinding(
                heading="Benefits",
                content="Agentic AI supports automation.",
                source_ids=["source-1"],
            )
        ],
        limitations=[],
        conclusion="Agentic AI has potential benefits.",
    )

    evidence_map = build_evidence_map([evidence])

    assert validate_citations(report, evidence_map) is None


def test_validate_citations_unknown_source():
    report = ResearchReport(
        title="Agentic AI Research",
        executive_summary="Research summary.",
        findings=[
            ReportFinding(
                heading="Benefits",
                content="Agentic AI supports automation.",
                source_ids=["source-99"],
            )
        ],
        limitations=[],
        conclusion="Agentic AI has potential benefits.",
    )

    with pytest.raises(ValueError, match="Unknown source ID"):
        validate_citations(report, {})

def test_build_citation_map():
    report = ResearchReport(
        title="Agentic AI Research",
        executive_summary="Research summary.",
        findings=[
            ReportFinding(
                heading="Benefits",
                content="Agentic AI supports automation.",
                source_ids=["source-2", "source-1"],
            ),
            ReportFinding(
                heading="Risks",
                content="Agentic AI introduces security risks.",
                source_ids=["source-1", "source-3"],
            ),
        ],
        limitations=[],
        conclusion="Agentic AI has benefits and risks.",
    )

    result = build_citation_map(report)

    assert result == {
        "source-2": 1,
        "source-1": 2,
        "source-3": 3,
    }

    assert list(result.keys()) == [
        "source-2",
        "source-1",
        "source-3",
    ]

def test_build_references_valid():
    evidence1 = Evidence(
        source_id="source-1",
        title="AI Research Paper",
        url="https://example.com/paper1",
        content="First research content.",
        search_query="Agentic AI",
    )

    evidence2 = Evidence(
        source_id="source-2",
        title="AI Security Paper",
        url="https://example.com/paper2",
        content="Second research content.",
        search_query="AI Security",
    )

    evidence_map = build_evidence_map([evidence1, evidence2])

    citation_map = {
        "source-2": 1,
        "source-1": 2,
    }

    result = build_references(citation_map, evidence_map)

    assert result == [
        "[1] AI Security Paper — https://example.com/paper2",
        "[2] AI Research Paper — https://example.com/paper1",
    ]


def test_build_references_empty():
    result = build_references({}, {})

    assert result == []

@pytest.mark.parametrize(
    "citation_groups, available_ids, expected",
    [
        (
            [["source-1", "source-2"]],
            ["source-1", "source-2"],
            1.0,
        ),
        (
            [["source-3", "source-4"]],
            ["source-1", "source-2"],
            0.0,
        ),
        (
            [["source-1", "source-2", "source-3", "source-4"]],
            ["source-1", "source-2"],
            0.5,
        ),
        (
            [["source-1"], ["source-1"]],
            ["source-1"],
            1.0,
        ),
        (
            [["source-1", "source-2"], ["source-1"]],
            ["source-1"],
            2 / 3,
        ),
        (
            [["source-1"]],
            [],
            0.0,
        ),
    ],
)
def test_calculate_citation_validity(
    citation_groups, available_ids, expected
):
    """Verify citation validity across different reports."""

    # Create the available evidence.
    evidence = [
        Evidence(
            source_id=source_id,
            title="Research Paper",
            url=f"https://example.com/{source_id}",
            content="Sample research content.",
            search_query="Agentic AI",
        )
        for source_id in available_ids
    ]

    # Create findings with the specified citations.
    findings = [
        ReportFinding(
            heading=f"Finding {index + 1}",
            content="Sample research finding.",
            source_ids=source_ids,
        )
        for index, source_ids in enumerate(citation_groups)
    ]

    # Create the research report.
    report = ResearchReport(
        title="Agentic AI Research",
        executive_summary="Research summary.",
        findings=findings,
        limitations=[],
        conclusion="Research conclusion.",
    )

    evidence_map = build_evidence_map(evidence)

    result = calculate_citation_validity(
        report,
        evidence_map,
    )

    assert result == pytest.approx(expected)