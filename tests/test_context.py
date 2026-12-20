import pytest

from research_agent.models import Evidence
from research_agent.utils.context import prepare_evidence_context


@pytest.fixture
def sample_evidence():
    return Evidence(
        title="Test Source",
        url="https://example.com",
        content="A" * 1500,
        search_query="Agentic AI",
    )


def test_long_content(sample_evidence):
    result = prepare_evidence_context([sample_evidence])

    assert len(result[0]["content"]) == 800


def test_short_content(sample_evidence):
    sample_evidence.content = "Short content"

    result = prepare_evidence_context([sample_evidence])

    assert result[0]["content"] == "Short content"


def test_empty_evidence():
    assert prepare_evidence_context([]) == []


def test_custom_content_limit(sample_evidence):
    result = prepare_evidence_context(
        [sample_evidence],
        max_content_length=500,
    )

    assert len(result[0]["content"]) == 500


@pytest.mark.parametrize("limit", [0, -1, -100])
def test_invalid_content_limit(sample_evidence, limit):
    with pytest.raises(ValueError):
        prepare_evidence_context(
            [sample_evidence],
            max_content_length=limit,
        )


def test_source_id_preserved(sample_evidence):
    result = prepare_evidence_context([sample_evidence])

    assert result[0]["source_id"] == sample_evidence.source_id


def test_original_evidence_unchanged(sample_evidence):
    original = sample_evidence.model_dump()

    prepare_evidence_context([sample_evidence])

    assert sample_evidence.model_dump() == original


def test_multiple_evidence_entries(sample_evidence):
    second_evidence = Evidence(
        title="Second Source",
        url="https://example.org",
        content="B" * 1200,
        search_query="AI security",
    )

    result = prepare_evidence_context(
        [sample_evidence, second_evidence]
    )

    assert len(result) == 2
    assert len(result[0]["content"]) == 800
    assert len(result[1]["content"]) == 800
    assert result[0]["source_id"] == sample_evidence.source_id
    assert result[1]["source_id"] == second_evidence.source_id


# Tests for aggregate context optimization.

from research_agent.models import ResearchTask
from research_agent.utils.context import (
    optimize_evidence_context,
    prioritize_evidence,
    serialize_evidence,
)


def create_evidence(
    source_id: str,
    query: str = "Agentic AI",
    score: float | None = 0.8,
    content: str = "Example research evidence.",
) -> Evidence:
    """Create reusable evidence for context optimization tests."""

    return Evidence(
        source_id=source_id,
        title="Test Source",
        url=f"https://example.com/{source_id}",
        content=content,
        search_query=query,
        relevance_score=score,
    )


def test_aggregate_context_limit():
    evidence = [
        create_evidence(str(i), content="A" * 1500)
        for i in range(10)
    ]

    result = optimize_evidence_context(
        evidence,
        research_tasks=[],
        max_context_chars=2500,
    )

    assert result.character_count <= 2500
    assert 0 < result.included_count < 10
    assert result.omitted_count > 0


def test_serialized_character_count():
    # Include characters that require JSON escaping.
    evidence = [
        create_evidence("1", content='AI "research"\nExample'),
        create_evidence("2", content="研究 evidence"),
    ]

    result = optimize_evidence_context(evidence, [])

    assert result.character_count == len(
        serialize_evidence(result.evidence)
    )


def test_critical_query_coverage():
    evidence = [
        create_evidence("A", "Query 1", 0.98),
        create_evidence("B", "Query 1", 0.95),
        create_evidence("C", "Query 2", 0.70),
        create_evidence("D", "Optional", 0.99),
    ]

    tasks = [
        ResearchTask(
            query="Query 1",
            objective="Research first critical requirement",
            is_critical=True,
        ),
        ResearchTask(
            query="Query 2",
            objective="Research second critical requirement",
            is_critical=True,
        ),
    ]

    result = prioritize_evidence(evidence, tasks)

    assert [item.source_id for item in result] == [
        "A", "C", "D", "B"
    ]


def test_relevance_ordering():
    evidence = [
        create_evidence("low", score=0.3),
        create_evidence("high", score=0.9),
        create_evidence("medium", score=0.6),
    ]

    result = prioritize_evidence(evidence, [])

    assert [item.source_id for item in result] == [
        "high", "medium", "low"
    ]


def test_missing_relevance_score():
    evidence = [
        create_evidence("unknown", score=None),
        create_evidence("known", score=0.0),
    ]

    result = prioritize_evidence(evidence, [])

    assert result[0].source_id == "known"
    assert result[1].source_id == "unknown"


def test_oversized_evidence_is_skipped():
    evidence = [
        create_evidence(
            "large",
            score=0.9,
            content="A" * 1500,
        ),
        create_evidence(
            "small",
            score=0.5,
            content="Short content",
        ),
    ]

    result = optimize_evidence_context(
        evidence,
        research_tasks=[],
        max_context_chars=300,
    )

    assert result.included_count == 1
    assert result.omitted_count == 1
    assert result.evidence[0]["source_id"] == "small"


def test_empty_optimized_context():
    result = optimize_evidence_context([], [])

    assert result.evidence == []
    assert result.total_count == 0
    assert result.included_count == 0
    assert result.omitted_count == 0
    assert result.truncated_count == 0
    assert result.character_count == 2


def test_context_statistics():
    evidence = [
        create_evidence("1", content="A" * 1500),
        create_evidence("2", content="Short content"),
    ]

    result = optimize_evidence_context(evidence, [])

    assert result.total_count == 2
    assert result.included_count == 2
    assert result.omitted_count == 0
    assert result.truncated_count == 1

    assert len(result.evidence[0]["content"]) == 800


def test_optimization_preserves_original_evidence():
    evidence = [
        create_evidence("1", score=0.2),
        create_evidence(
            "2",
            score=0.9,
            content="A" * 1500,
        ),
    ]

    # Store a snapshot of the original evidence.
    original = [item.model_dump() for item in evidence]

    optimize_evidence_context(evidence, [])

    # Verify that neither content nor order has changed.
    assert [item.model_dump() for item in evidence] == original


def test_minimum_aggregate_limit():
    evidence = [create_evidence("1")]

    result = optimize_evidence_context(
        evidence,
        research_tasks=[],
        max_context_chars=2,
    )

    assert result.evidence == []
    assert result.character_count == 2
    assert result.omitted_count == 1


@pytest.mark.parametrize("limit", [1, 0, -100])
def test_invalid_aggregate_limit(limit):
    with pytest.raises(
        ValueError,
        match="Maximum context length must be at least 2",
    ):
        optimize_evidence_context(
            [],
            research_tasks=[],
            max_context_chars=limit,
        )


def test_exact_context_boundary():
    evidence = [create_evidence("1")]

    # Determine the exact serialized size.
    initial = optimize_evidence_context(evidence, [])

    exact_limit = initial.character_count

    # Evidence should fit when the limit is exactly equal.
    result = optimize_evidence_context(
        evidence,
        [],
        max_context_chars=exact_limit,
    )

    assert result.included_count == 1
    assert result.character_count == exact_limit

    # Evidence should not fit with one character less.
    result = optimize_evidence_context(
        evidence,
        [],
        max_context_chars=exact_limit - 1,
    )

    assert result.included_count == 0
    assert result.omitted_count == 1

def test_prepare_evidence_context_preserves_source_quality():
    """Verify that source quality metadata survives context preparation."""

    evidence = Evidence(
        title="Transformer Research",
        url="https://arxiv.org/abs/1706.03762",
        content="Sample research content",
        search_query="Transformer architecture",
        relevance_score=0.92,
        source_domain="arxiv.org",
        source_type="academic",
        credibility_score=0.85,
    )

    result = prepare_evidence_context([evidence])

    assert len(result) == 1

    prepared = result[0]

    assert prepared["relevance_score"] == 0.92
    assert prepared["source_domain"] == "arxiv.org"
    assert prepared["source_type"] == "academic"
    assert prepared["credibility_score"] == 0.85
    assert prepared["source_id"] == evidence.source_id

def test_follow_up_evidence_prioritized():
    """Verify that follow-up evidence receives context priority."""

    evidence = [
        create_evidence("A", "Critical", 0.98),
        create_evidence("B", "Critical", 0.95),
        create_evidence("C", "Follow-up", 0.80),
        create_evidence("D", "Optional", 0.90),
    ]

    tasks = [
        ResearchTask(
            query="Critical",
            objective="Research critical requirement",
            is_critical=True,
        ),
        ResearchTask(
            query="Optional",
            objective="Research additional information",
            is_critical=False,
        ),
        ResearchTask(
            query="Follow-up",
            objective="Investigate missing information",
            is_critical=False,
            task_origin="follow_up",
        ),
    ]

    result = prioritize_evidence(evidence, tasks)

    assert [item.source_id for item in result] == [
        "A", "C", "D", "B"
    ]