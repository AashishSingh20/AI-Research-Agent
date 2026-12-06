import pytest
from pydantic import ValidationError

from research_agent.models import (
    ResearchTask,
    TaskStatus,
    Evidence,
    EvaluationResult,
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