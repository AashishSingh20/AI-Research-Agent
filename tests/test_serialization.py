import json

from frontend.serialization import (
    STORAGE_SCHEMA_VERSION,
    serialize_research_result,
    deserialize_research_result,
)

from research_agent.models import (
    Evidence,
    EvaluationResult,
    ExecutionMetrics,
    ReportFinding,
    ResearchReport,
    ResearchTask,
    TaskStatus,
)
from research_agent.state import initialize_state
import pytest

from pydantic import ValidationError


def create_test_metrics() -> ExecutionMetrics:
    """Create execution metrics without calling external APIs."""

    return ExecutionMetrics(
        duration_seconds=18.91,
        total_tasks=0,
        completed_tasks=0,
        failed_tasks=0,
        pending_tasks=0,
        evidence_count=0,
        iteration_count=0,
        llm_call_count=0,
        search_call_count=0,
        time_budget_used_percent=6.3,
        iteration_budget_used_percent=0.0,
        llm_budget_used_percent=0.0,
        search_budget_used_percent=0.0,
        coverage_score=None,
        termination_reason="search_budget_exhausted",
        error_count=0,
        report_generated=True,
        report_saved=False,
    )


def test_serialize_research_result_is_json_compatible():
    """Verify that serialized records can be converted into JSON."""

    result = initialize_state("What is Edge AI?")

    result["final_report"] = "# Test Research Report"
    result["termination_reason"] = "search_budget_exhausted"

    metrics = create_test_metrics()

    record = serialize_research_result(result, metrics)

    # Verify that JSON encoding and decoding succeeds.
    encoded = json.dumps(record, allow_nan=False)
    decoded = json.loads(encoded)

    assert decoded == record

    assert record["schema_version"] == STORAGE_SCHEMA_VERSION
    assert record["report_id"]
    assert record["created_at"]

    assert record["result"]["question"] == "What is Edge AI?"

    assert "start_time" not in record["result"]
    assert "report_path" not in record["result"]

    assert record["metrics"]["duration_seconds"] == 18.91


def test_research_result_round_trip():
    """Verify that serialization and restoration preserve data."""

    result = initialize_state("What is Edge AI?")

    result["final_report"] = "# Test Research Report"
    result["termination_reason"] = "search_budget_exhausted"

    metrics = create_test_metrics()

    record = serialize_research_result(result, metrics)

    # Simulate conversion through JSON storage.
    record = json.loads(json.dumps(record, allow_nan=False))

    restored_result, restored_metrics = (
        deserialize_research_result(record)
    )

    for key, value in result.items():

        if key not in {
            "start_time",
            "report_path",
            "persist_report",
        }:
            assert restored_result[key] == value

    for key, value in result.items():

        if key not in {
            "start_time",
            "report_path",
            "persist_report",
        }:
            assert restored_result[key] == value

    assert restored_result["report_path"] is None

    assert restored_metrics == metrics

    assert restored_metrics.duration_seconds == 18.91


def test_structured_research_result_round_trip():
    """Verify that nested research models survive restoration."""

    result = initialize_state("What is Edge AI?")

    task = ResearchTask(
        task_id="task-1",
        query="Edge AI applications",
        objective="Understand Edge AI applications",
        status=TaskStatus.COMPLETED,
        is_critical=True,
    )

    evidence = Evidence(
        source_id="source-1",
        title="Edge AI Research",
        url="https://example.com/edge-ai",
        content="Edge AI processes data near its source.",
        search_query="Edge AI applications",
        relevance_score=0.95,
        credibility_score=0.85,
        source_domain="example.com",
        source_type="unknown",
    )

    evaluation = EvaluationResult(
        is_sufficient=True,
        coverage_score=0.95,
        missing_information=[],
        critical_missing_information=[],
        conflicting_information=[],
        suggested_queries=[],
        reasoning="The research objective is covered.",
    )

    report = ResearchReport(
        title="Edge AI Research Report",
        executive_summary="An overview of Edge AI.",
        findings=[
            ReportFinding(
                heading="Local processing",
                content="Edge AI processes data near its source.",
                source_ids=["source-1"],
            )
        ],
        limitations=[],
        conclusion="Edge AI enables local processing.",
    )

    result["research_tasks"] = [task]
    result["evidence"] = [evidence]
    result["report_evidence"] = [evidence]
    result["evaluation"] = evaluation
    result["last_successful_evaluation"] = evaluation
    result["structured_report"] = report

    result["iteration_count"] = 1
    result["search_call_count"] = 1
    result["llm_call_count"] = 3

    result["termination_reason"] = "evidence_sufficient"
    result["final_report"] = "# Edge AI Research Report"
    result["report_path"] = "reports/test_report.md"

    metrics = create_test_metrics().model_copy(
        update={
            "total_tasks": 1,
            "completed_tasks": 1,
            "evidence_count": 1,
            "iteration_count": 1,
            "search_call_count": 1,
            "llm_call_count": 3,
            "iteration_budget_used_percent": 100 / 3,
            "search_budget_used_percent": 100 / 15,
            "llm_budget_used_percent": 15.0,
            "coverage_score": 0.95,
            "termination_reason": "evidence_sufficient",
            "report_saved": True,
        }
    )

    record = serialize_research_result(result, metrics)

    record = json.loads(json.dumps(record, allow_nan=False))

    restored_result, restored_metrics = (
        deserialize_research_result(record)
    )

    for key, value in result.items():

        if key not in {
            "start_time",
            "report_path",
            "persist_report",
        }:
            assert restored_result[key] == value

    assert restored_result["persist_report"] is False

    # Verify that Python models were reconstructed.
    assert isinstance(
        restored_result["research_tasks"][0],
        ResearchTask,
    )

    assert isinstance(
        restored_result["evidence"][0],
        Evidence,
    )

    assert isinstance(
        restored_result["evaluation"],
        EvaluationResult,
    )

    assert isinstance(
        restored_result["structured_report"],
        ResearchReport,
    )

    # Verify that citations remain connected to evidence.
    assert (
        restored_result["structured_report"].findings[0].source_ids
        == [restored_result["evidence"][0].source_id]
    )

    assert restored_result["report_path"] is None
    assert restored_metrics == metrics


@pytest.mark.parametrize("version", [0, 2, 999, None])
def test_deserialize_rejects_unsupported_schema(version):
    """Verify that unsupported storage versions are rejected."""

    result = initialize_state("What is Edge AI?")

    record = serialize_research_result(
        result,
        create_test_metrics(),
    )

    record["schema_version"] = version

    with pytest.raises(
        ValueError,
        match="Unsupported storage schema version",
    ):
        deserialize_research_result(record)


def test_deserialize_rejects_invalid_evidence():
    """Verify that corrupted evidence fails validation."""

    result = initialize_state("What is Edge AI?")

    record = serialize_research_result(
        result,
        create_test_metrics(),
    )

    record["result"]["evidence"] = [
        {
            "source_id": "source-1",
            "title": "Test source",
            "url": "https://example.com",
            "content": "Test evidence content.",
            "search_query": "Edge AI",
            "credibility_score": 1.5,
        }
    ]

    with pytest.raises(ValidationError):
        deserialize_research_result(record)


def test_deserialize_rejects_invalid_metrics():
    """Verify that corrupted execution metrics fail validation."""

    result = initialize_state("What is Edge AI?")

    record = serialize_research_result(
        result,
        create_test_metrics(),
    )

    record["metrics"]["duration_seconds"] = -10.0

    with pytest.raises(ValidationError):
        deserialize_research_result(record)


def test_deserialize_rejects_missing_result():
    """Verify that incomplete storage records are rejected."""

    result = initialize_state("What is Edge AI?")

    record = serialize_research_result(
        result,
        create_test_metrics(),
    )

    del record["result"]

    with pytest.raises(ValidationError):
        deserialize_research_result(record)


@pytest.mark.parametrize(
    "field, invalid_value",
    [
        ("question", ""),
        ("question", "a" * 1001),
        ("question", 123),
        ("iteration_count", -1),
        ("iteration_count", "3"),
        ("search_call_count", -1),
        ("search_call_count", 2.5),
        ("llm_call_count", -1),
        ("llm_call_count", True),
        ("errors", "Invalid error list"),
        ("final_report", None),
    ],
)
def test_deserialize_rejects_invalid_state_fields(
    field,
    invalid_value,
):
    """Verify that invalid research state fields are rejected."""

    result = initialize_state("What is Edge AI?")

    record = serialize_research_result(
        result,
        create_test_metrics(),
    )

    record["result"][field] = invalid_value

    with pytest.raises(ValidationError):
        deserialize_research_result(record)


@pytest.mark.parametrize(
    "field, invalid_value",
    [
        ("report_id", "invalid-uuid"),
        ("report_id", None),
        ("created_at", "invalid-date"),
        ("created_at", "2026-12-21T10:00:00"),
        ("created_at", None),
    ],
)
def test_deserialize_rejects_invalid_metadata(
    field,
    invalid_value,
):
    """Verify that invalid storage metadata is rejected."""

    result = initialize_state("What is Edge AI?")

    record = serialize_research_result(
        result,
        create_test_metrics(),
    )

    record[field] = invalid_value

    with pytest.raises(ValidationError):
        deserialize_research_result(record)
