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