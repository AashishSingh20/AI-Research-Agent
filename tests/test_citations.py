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
    extend_citation_map,
    format_source_ids,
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


@pytest.mark.parametrize(
    "initial_map, source_ids, available_ids, expected",
    [
        # Add a new valid source.
        (
            {"source-1": 1},
            ["source-2"],
            ["source-1", "source-2"],
            {"source-1": 1, "source-2": 2},
        ),

        # Preserve existing citation numbers.
        (
            {"source-1": 1, "source-2": 2},
            ["source-3", "source-1"],
            ["source-1", "source-2", "source-3"],
            {"source-1": 1, "source-2": 2, "source-3": 3},
        ),

        # Ignore duplicate source IDs.
        (
            {"source-1": 1},
            ["source-2", "source-2"],
            ["source-1", "source-2"],
            {"source-1": 1, "source-2": 2},
        ),

        # Ignore unknown source IDs.
        (
            {"source-1": 1},
            ["unknown-source"],
            ["source-1"],
            {"source-1": 1},
        ),

        # Start numbering from an empty map.
        (
            {},
            ["source-1", "source-2"],
            ["source-1", "source-2"],
            {"source-1": 1, "source-2": 2},
        ),

        # Handle empty source IDs.
        (
            {"source-1": 1},
            [],
            ["source-1"],
            {"source-1": 1},
        ),

        # Handle empty evidence.
        (
            {},
            ["source-1"],
            [],
            {},
        ),

        # Continue from the highest citation number.
        (
            {"source-1": 5},
            ["source-2"],
            ["source-1", "source-2"],
            {"source-1": 5, "source-2": 6},
        ),
    ],
)
def test_extend_citation_map(
    initial_map,
    source_ids,
    available_ids,
    expected,
):
    """Verify safe extension of citation numbering."""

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

    evidence_map = build_evidence_map(evidence)

    original_map = initial_map.copy()

    result = extend_citation_map(
        initial_map,
        source_ids,
        evidence_map,
    )

    assert result == expected

    # Ensure the original dictionary remains unchanged.
    assert initial_map == original_map

    # Ensure a separate dictionary is returned.
    assert result is not initial_map


@pytest.mark.parametrize(
    "text, citation_map, expected",
    [
        # Single source ID.
        (
            "Supported by source-1.",
            {"source-1": 1},
            "Supported by [1].",
        ),

        # Multiple source IDs.
        (
            "Sources source-1 and source-2 agree.",
            {"source-1": 1, "source-2": 2},
            "Sources [1] and [2] agree.",
        ),

        # Repeated source ID.
        (
            "source-1 supports the claim in source-1.",
            {"source-1": 1},
            "[1] supports the claim in [1].",
        ),

        # Unknown source ID.
        (
            "Supported by source-99.",
            {"source-1": 1},
            "Supported by source-99.",
        ),

        # Prevent partial replacement.
        (
            "Sources source-1 and source-10.",
            {"source-1": 1},
            "Sources [1] and source-10.",
        ),

        # Overlapping source IDs.
        (
            "Sources source-1 and source-10.",
            {"source-1": 1, "source-10": 2},
            "Sources [1] and [2].",
        ),

        # Empty citation map.
        (
            "Supported by source-1.",
            {},
            "Supported by source-1.",
        ),

        # Empty text.
        (
            "",
            {"source-1": 1},
            "",
        ),

        # Hexadecimal source IDs.
        (
            "Sources 0a419459 and 5ab6a414 agree.",
            {"0a419459": 1, "5ab6a414": 2},
            "Sources [1] and [2] agree.",
        ),

        # Special regex characters.
        (
            "Sources source.1 and sourceX1.",
            {"source.1": 1},
            "Sources [1] and sourceX1.",
        ),

        # Already-bracketed source ID.
        (
            "Supported by [source-1].",
            {"source-1": 1},
            "Supported by [1].",
        ),

        # Preserve existing numbered citations.
        (
            "Supported by [1] and source-2.",
            {"source-2": 2},
            "Supported by [1] and [2].",
        ),
    ],
)
def test_format_source_ids(
    text,
    citation_map,
    expected,
):
    """Verify correct formatting of internal source IDs."""

    result = format_source_ids(
        text,
        citation_map,
    )

    assert result == expected
