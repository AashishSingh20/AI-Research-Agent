import json
from unittest.mock import patch

import pytest

from pathlib import Path
from research_agent.models import (
    Evidence,
    EvaluationResult,
    ReportFinding,
    ResearchReport,
    ResearchTask,
    ObjectiveAssessment,
)

from research_agent.state import initialize_state
from research_agent.config import Settings
from research_agent.utils.budget import BudgetExceededError

from research_agent.nodes.reporter import (
    prepare_report_context,
    get_report_blocking_reason,
    can_generate_report,
    is_research_complete,
    format_report,
    generate_fallback_report,
    save_report,
    reporter_node,
)


@pytest.fixture
def sample_state():
    """Create a reusable research state for testing."""

    state = initialize_state("What is RAG?")

    state["evidence"] = [
        Evidence(
            source_id="source-1",
            title="RAG Architecture",
            url="https://example.com/rag",
            content="RAG combines retrieval and generation.",
            search_query="RAG architecture",
            relevance_score=0.9,
        )
    ]

    state["evaluation"] = EvaluationResult(
        is_sufficient=True,
        coverage_score=0.95,
        missing_information=[],
        critical_missing_information=[],
        conflicting_information=[],
        suggested_queries=[],
        reasoning="Sufficient evidence was collected.",
    )

    state["termination_reason"] = "evidence_sufficient"

    return state


@pytest.fixture
def sample_report():
    """Create a reusable structured research report."""

    return ResearchReport(
        title="Understanding RAG",
        executive_summary="RAG combines retrieval and generation.",
        findings=[
            ReportFinding(
                heading="RAG Architecture",
                content="RAG retrieves information before generation.",
                source_ids=["source-1"],
            )
        ],
        limitations=["Limited number of sources."],
        conclusion="RAG combines retrieval with generation.",
    )

def test_prepare_report_context(sample_state):
    """Verify that research data is correctly prepared."""

    context = prepare_report_context(sample_state)

    data = json.loads(context)

    assert data["question"] == "What is RAG?"
    assert data["research_status"] == "Complete"
    assert len(data["evidence"]) == 1
    assert data["evidence"][0]["source_id"] == "source-1"
    assert data["evaluation"]["is_sufficient"] is True
    assert data["termination_reason"] == "evidence_sufficient"


def test_prepare_report_context_without_evaluation():
    """Verify context preparation when evaluation is missing."""

    state = initialize_state("What is RAG?")

    context = prepare_report_context(state)

    data = json.loads(context)

    assert data["question"] == "What is RAG?"
    assert data["research_status"] == "Incomplete"
    assert data["evidence"] == []
    assert data["evaluation"] is None
    assert data["termination_reason"] is None

def test_can_generate_report(sample_state):
    """Verify generation is allowed under normal conditions."""

    assert can_generate_report(sample_state) is True
    assert get_report_blocking_reason(sample_state) is None


def test_report_blocked_without_evidence():
    """Verify generation is blocked when evidence is missing."""

    state = initialize_state("What is RAG?")

    assert can_generate_report(state) is False
    assert get_report_blocking_reason(state) == (
        "No evidence was collected."
    )


def test_report_blocked_by_llm_budget(sample_state):
    """Verify that the LLM call limit is respected."""

    with patch(
        "research_agent.utils.budget.get_settings"
    ) as fake_settings:

        fake_settings.return_value.max_llm_calls = 20

        sample_state["llm_call_count"] = 20

        assert can_generate_report(sample_state) is False
        assert get_report_blocking_reason(sample_state) == (
            "LLM call budget exhausted."
        )


def test_report_blocked_by_execution_time(sample_state):
    """Verify that the execution time limit is respected."""

    with patch(
        "research_agent.utils.budget.get_settings"
    ) as fake_settings, patch(
        "research_agent.utils.budget.monotonic"
    ) as fake_time:

        fake_settings.return_value.max_llm_calls = 20
        fake_settings.return_value.max_execution_time = 300

        sample_state["start_time"] = 100
        fake_time.return_value = 400

        assert can_generate_report(sample_state) is False
        assert get_report_blocking_reason(sample_state) == (
            "Execution time limit reached."
        )

def test_research_complete(sample_state):
    """Verify that sufficient research is marked complete."""

    assert is_research_complete(sample_state) is True


def test_research_incomplete_without_evidence(sample_state):
    """Verify that research without evidence is incomplete."""

    sample_state["evidence"] = []

    assert is_research_complete(sample_state) is False


def test_research_incomplete_without_evaluation(sample_state):
    """Verify that missing evaluation prevents completion."""

    sample_state["evaluation"] = None

    assert is_research_complete(sample_state) is False


def test_research_incomplete_with_insufficient_evidence(sample_state):
    """Verify that insufficient evidence prevents completion."""

    sample_state["evaluation"].is_sufficient = False

    assert is_research_complete(sample_state) is False


def test_research_incomplete_with_critical_gaps(sample_state):
    """Verify that unresolved critical gaps prevent completion."""

    sample_state["evaluation"].critical_missing_information = [
        "Security risks"
    ]

    assert is_research_complete(sample_state) is False


def test_research_incomplete_with_iteration_limit(sample_state):
    """Verify that reaching the iteration limit prevents completion."""

    sample_state["termination_reason"] = "iteration_limit_reached"

    assert is_research_complete(sample_state) is False

def test_format_report(sample_report, sample_state):
    """Verify that the report is correctly formatted."""

    result = format_report(sample_report, sample_state)

    assert "# Understanding RAG" in result
    assert "**Status:** Complete" in result
    assert "## Executive Summary" in result
    assert "## Research Findings" in result
    assert "## Evidence Evaluation" in result
    assert "## Limitations" in result
    assert "## Conclusion" in result
    assert "## References" in result

    assert "[1]" in result
    assert "https://example.com/rag" in result

    # Complete research should not contain incomplete warnings.
    assert "Research is incomplete." not in result

    assert "Evidence evaluation was unavailable." not in result

    # Original limitations should still be displayed.
    assert "Limited number of sources." in result


def test_format_incomplete_report(sample_report, sample_state):
    """Verify that incomplete research is clearly identified."""

    sample_state["evaluation"].is_sufficient = False
    sample_state["termination_reason"] = "iteration_limit_reached"

    original_limitations = list(sample_report.limitations)

    result = format_report(sample_report, sample_state)

    assert "**Status:** Incomplete" in result
    assert "iteration_limit_reached" in result

    # Verify mandatory incomplete research disclosure.
    assert "Research is incomplete." in result
    assert "comprehensive answer" in result

    # Evaluation exists, so an unavailable evaluation
    # warning should not appear.
    assert "Evidence evaluation was unavailable." not in result

    # Verify that the original report was not modified.
    assert sample_report.limitations == original_limitations


def test_format_report_with_invalid_citation(
    sample_report, sample_state
):
    """Verify that unknown source IDs are rejected."""

    sample_report.findings[0].source_ids = ["unknown-source"]

    with pytest.raises(ValueError, match="Unknown source ID"):
        format_report(sample_report, sample_state)


def test_format_report_with_repeated_citation(
    sample_report, sample_state
):
    """Verify that repeated citations are not duplicated."""

    sample_report.findings[0].source_ids = [
        "source-1",
        "source-1",
    ]

    result = format_report(sample_report, sample_state)

    assert "[1] [1]" not in result
    assert result.count("https://example.com/rag") == 1

def test_fallback_report_without_evidence():
    """Verify fallback generation when no evidence exists."""

    state = initialize_state("What is RAG?")

    result = generate_fallback_report(
        state,
        "No evidence was collected.",
    )

    assert "# Partial Research Report" in result
    assert "What is RAG?" in result
    assert "**Status:** Incomplete" in result
    assert "**Status:** Fallback report" in result
    assert "No evidence was collected." in result
    assert "Evidence evaluation is unavailable." in result


def test_fallback_report_with_evidence(sample_state):
    """Verify that collected evidence is preserved."""

    result = generate_fallback_report(
        sample_state,
        "LLM call budget exhausted.",
    )

    assert "RAG Architecture" in result
    assert "https://example.com/rag" in result
    assert "RAG combines retrieval and generation." in result
    assert "LLM call budget exhausted." in result
    assert "**Status:** Complete" in result
    assert "**Status:** Fallback report" in result


def test_fallback_report_with_missing_information(sample_state):
    """Verify that unresolved research gaps are preserved."""

    sample_state["evaluation"].is_sufficient = False

    sample_state["evaluation"].critical_missing_information = [
        "Security risks"
    ]

    sample_state["termination_reason"] = "iteration_limit_reached"

    result = generate_fallback_report(
        sample_state,
        "Structured report generation failed.",
    )

    assert "**Status:** Incomplete" in result
    assert "Security risks" in result
    assert "iteration_limit_reached" in result
    assert "Structured report generation failed." in result

def test_save_report(tmp_path):
    """Verify that a Markdown report is saved correctly."""

    report = "# Test Research Report"

    with patch(
        "research_agent.nodes.reporter.PROJECT_ROOT",
        tmp_path,
    ):
        result = save_report(report)

    report_path = Path(result)

    assert report_path.is_file()
    assert report_path.suffix == ".md"
    assert report_path.parent == tmp_path / "reports"
    assert report_path.read_text(encoding="utf-8") == report


def test_save_report_unique_filenames(tmp_path):
    """Verify that previous reports are not overwritten."""

    with patch(
        "research_agent.nodes.reporter.PROJECT_ROOT",
        tmp_path,
    ):
        first_path = save_report("# First Report")
        second_path = save_report("# Second Report")

    assert first_path != second_path

    assert Path(first_path).is_file()
    assert Path(second_path).is_file()

    assert Path(first_path).read_text(
        encoding="utf-8"
    ) == "# First Report"

    assert Path(second_path).read_text(
        encoding="utf-8"
    ) == "# Second Report"

def test_reporter_node_success(
    sample_state, sample_report, tmp_path
):
    """Verify successful report generation and storage."""

    sample_state["llm_call_count"] = 2

    with patch(
        "research_agent.nodes.reporter.get_report_generator"
    ) as fake_generator, patch(
        "research_agent.nodes.reporter.PROJECT_ROOT",
        tmp_path,
    ):

        fake_generator.return_value.invoke.return_value = (
            sample_report
        )

        result = reporter_node(sample_state)

    fake_generator.assert_called_once()

    fake_generator.return_value.invoke.assert_called_once()

    assert result["llm_call_count"] == 3
    assert result["errors"] == []

    # Verify preserved report data for benchmark evaluation.
    assert result["structured_report"] == sample_report
    assert result["report_evidence"] == sample_state["evidence"]

    assert "# Understanding RAG" in result["final_report"]
    assert "**Status:** Complete" in result["final_report"]

    assert result["report_path"] is not None

    report_path = Path(result["report_path"])

    assert report_path.is_file()

    assert report_path.read_text(
        encoding="utf-8"
    ) == result["final_report"]

def test_reporter_node_llm_failure(sample_state, tmp_path):
    """Verify fallback generation when the LLM fails."""

    sample_state["llm_call_count"] = 2

    with patch(
        "research_agent.nodes.reporter.get_report_generator"
    ) as fake_generator, patch(
        "research_agent.nodes.reporter.PROJECT_ROOT",
        tmp_path,
    ):

        fake_generator.return_value.invoke.side_effect = (
            RuntimeError("LLM request failed")
        )

        result = reporter_node(sample_state)

    assert result["llm_call_count"] == 3
    assert "Reporter failed: RuntimeError" in result["errors"]

    # Fallback reports do not contain synthesized findings.
    assert result["structured_report"] is None
    assert result["report_evidence"] == []

    assert "# Partial Research Report" in result["final_report"]
    assert "Structured report generation failed." in result["final_report"]

    assert Path(result["report_path"]).is_file()


def test_reporter_node_budget_exhausted(sample_state, tmp_path):
    """Verify that exhausted budgets prevent LLM calls."""

    sample_state["llm_call_count"] = 20

    with patch(
        "research_agent.nodes.reporter.get_report_generator"
    ) as fake_generator, patch(
        "research_agent.nodes.reporter.PROJECT_ROOT",
        tmp_path,
    ), patch(
        "research_agent.utils.budget.get_settings"
    ) as fake_settings:

        fake_settings.return_value.max_llm_calls = 20

        result = reporter_node(sample_state)

    fake_generator.assert_not_called()

    assert result["llm_call_count"] == 20
    assert result["errors"] == []

    assert "LLM call budget exhausted." in result["final_report"]

    assert Path(result["report_path"]).is_file()

def test_reporter_node_invalid_citation(
    sample_state, sample_report, tmp_path
):
    """Verify fallback generation when citations are invalid."""

    sample_report.findings[0].source_ids = ["unknown-source"]

    with patch(
        "research_agent.nodes.reporter.get_report_generator"
    ) as fake_generator, patch(
        "research_agent.nodes.reporter.PROJECT_ROOT",
        tmp_path,
    ):

        fake_generator.return_value.invoke.return_value = (
            sample_report
        )

        result = reporter_node(sample_state)

    assert result["llm_call_count"] == 1
    assert "Reporter failed: ValueError" in result["errors"]
    assert "# Partial Research Report" in result["final_report"]
    assert Path(result["report_path"]).is_file()


def test_reporter_node_storage_failure(
    sample_state, sample_report
):
    """Verify that the report is preserved if storage fails."""

    with patch(
        "research_agent.nodes.reporter.get_report_generator"
    ) as fake_generator, patch(
        "research_agent.nodes.reporter.save_report"
    ) as fake_storage:

        fake_generator.return_value.invoke.return_value = (
            sample_report
        )

        fake_storage.side_effect = PermissionError(
            "Permission denied"
        )

        result = reporter_node(sample_state)

    fake_storage.assert_called_once()

    assert result["report_path"] is None
    assert "# Understanding RAG" in result["final_report"]
    assert "Report storage failed: PermissionError" in result["errors"]
    assert result["llm_call_count"] == 1

def test_reporter_recovers_from_rate_limit(
    sample_state,
    sample_report,
    tmp_path,
):
    error = Exception("Please try again in 2s")
    error.status_code = 429

    sample_state["llm_call_count"] = 2

    with (
        patch(
            "research_agent.nodes.reporter.get_report_generator"
        ) as mock_generator,
        patch(
            "research_agent.utils.retry.sleep"
        ) as mock_sleep,
        patch(
            "research_agent.nodes.reporter.PROJECT_ROOT",
            tmp_path,
        ),
    ):
        generator = mock_generator.return_value

        generator.invoke.side_effect = [
            error,
            sample_report,
        ]

        result = reporter_node(sample_state)

    assert result["llm_call_count"] == 4
    assert result["errors"] == []
    assert generator.invoke.call_count == 2
    assert sample_report.title in result["final_report"]
    assert result["report_path"] is not None
    assert Path(result["report_path"]).exists()

    mock_sleep.assert_called_once_with(3.0)

def test_reporter_handles_budget_exception(
    sample_state, tmp_path
):
    """Verify budget exhaustion does not record a false API failure."""

    sample_state["llm_call_count"] = 5

    with (
        patch(
            "research_agent.nodes.reporter.get_report_generator"
        ) as fake_generator,
        patch(
            "research_agent.nodes.reporter.invoke_with_retry",
            return_value=(
                None,
                5,
                BudgetExceededError("execution_time_exceeded"),
            ),
        ),
        patch(
            "research_agent.nodes.reporter.PROJECT_ROOT",
            tmp_path,
        ),
    ):
        result = reporter_node(sample_state)

    # No additional API request was made.
    fake_generator.return_value.invoke.assert_not_called()

    # Budget exhaustion must not increase the call count.
    assert result["llm_call_count"] == 5

    # Controlled termination is not an API failure.
    assert result["errors"] == []

    # Verify fallback generation and evidence preservation.
    assert "# Partial Research Report" in result["final_report"]
    assert "execution_time_exceeded" in result["final_report"]
    assert "https://example.com/rag" in result["final_report"]

    # Verify the original research termination reason is preserved.
    assert "evidence_sufficient" in result["final_report"]

    # Verify the fallback report was saved.
    assert Path(result["report_path"]).is_file()


def test_reporter_uses_reserved_resources(
    sample_state, sample_report, tmp_path
):
    """Verify the reporter can consume reserved resources."""

    settings = Settings(
        _env_file=None,
        groq_api_key="test-api-key",
        max_llm_calls=20,
        max_execution_time=300,
        report_time_reserve=30,
        report_llm_reserve=1,
        llm_timeout=30.0,
    )

    sample_state["start_time"] = 0
    sample_state["llm_call_count"] = 19

    with (
        patch(
            "research_agent.utils.budget.get_settings",
            return_value=settings,
        ),
        patch(
            "research_agent.utils.retry.get_settings",
            return_value=settings,
        ),
        patch(
            "research_agent.utils.budget.monotonic",
            return_value=285,
        ),
        patch(
            "research_agent.nodes.reporter.get_report_generator"
        ) as fake_generator,
        patch(
            "research_agent.nodes.reporter.PROJECT_ROOT",
            tmp_path,
        ),
    ):
        fake_generator.return_value.invoke.return_value = (
            sample_report
        )

        result = reporter_node(sample_state)

    # Verify the final reserved LLM call was consumed.
    assert result["llm_call_count"] == 20
    assert result["errors"] == []

    # Verify successful structured report generation.
    assert "# Understanding RAG" in result["final_report"]
    assert "**Status:** Complete" in result["final_report"]

    # Verify the request respected the remaining execution time.
    fake_generator.return_value.invoke.assert_called_once()

    assert (
        fake_generator.return_value.invoke.call_args.kwargs["timeout"]
        == 15.0
    )

    assert Path(result["report_path"]).is_file()


from research_agent.utils.context import optimize_evidence_context


def test_reporter_context_exhaustion(sample_state, tmp_path):
    """Generate a fallback report when no evidence fits."""

    settings = Settings(
        _env_file=None,
        groq_api_key="test-api-key",
        max_evidence_context_chars=2,
    )

    with (
        patch(
            "research_agent.nodes.reporter.get_settings",
            return_value=settings,
        ),
        patch(
            "research_agent.nodes.reporter.get_report_generator"
        ) as mock_generator,
        patch(
            "research_agent.nodes.reporter.PROJECT_ROOT",
            tmp_path,
        ),
    ):
        result = reporter_node(sample_state)

    # No LLM initialization or request should occur.
    mock_generator.assert_not_called()

    # Verify that no LLM budget was consumed.
    assert result["llm_call_count"] == 0

    # Verify fallback report generation.
    assert "# Partial Research Report" in result["final_report"]

    # Verify that original evidence is preserved.
    assert "https://example.com/rag" in result["final_report"]

    # Verify that the report was saved.
    assert Path(result["report_path"]).is_file()


def test_reporter_rejects_omitted_source(
    sample_state, sample_report
):
    """Reject citations to evidence not supplied to the LLM."""

    # The source exists in the original state but cannot
    # fit inside the restricted context.
    context = optimize_evidence_context(
        evidence=sample_state["evidence"],
        research_tasks=sample_state["research_tasks"],
        max_context_chars=2,
    )

    assert context.included_count == 0
    assert context.omitted_count == 1

    # Reject the citation even though the original source exists.
    with pytest.raises(ValueError, match="Unknown source ID"):
        format_report(
            sample_report,
            sample_state,
            context,
        )


def test_reporter_discloses_context_limitations(
    sample_state, sample_report
):
    """Verify that shortened evidence is disclosed."""

    context = optimize_evidence_context(
        evidence=sample_state["evidence"],
        research_tasks=sample_state["research_tasks"],
        max_content_length=10,
    )

    assert context.truncated_count == 1

    result = format_report(
        sample_report,
        sample_state,
        context,
    )

    # Verify context limitation disclosure.
    assert "shortened" in result.lower()

    # Verify coverage score clarification.
    assert "independently verified factual accuracy" in result

    # Verify evaluation reasoning is displayed.
    assert "### Evaluation Reasoning" in result
    assert sample_state["evaluation"].reasoning in result

def test_format_report_without_evaluation(
    sample_report, sample_state
):
    """Verify disclosure when evidence evaluation is unavailable."""

    sample_state["evaluation"] = None
    sample_state["termination_reason"] = "evaluation_failed"

    result = format_report(sample_report, sample_state)

    assert "**Status:** Incomplete" in result
    assert "evaluation_failed" in result

    assert "Evidence evaluation is unavailable." in result
    assert "Evidence evaluation was unavailable." in result

    assert "Research is incomplete." in result
    assert "could not be established" in result

    # Do not display a coverage score that was never calculated.
    assert "**Estimated coverage:**" not in result

    # Verify that supported findings and references are preserved.
    assert "## Research Findings" in result
    assert "https://example.com/rag" in result

def test_format_report_objective_assessments(
    sample_report, sample_state
):
    """Verify that individual objective assessments are displayed."""

    task = ResearchTask(
        query="RAG architecture",
        objective="Understand RAG architecture",
        is_critical=True,
    )

    sample_state["research_tasks"] = [task]

    sample_state["evaluation"].objective_assessments = [
        ObjectiveAssessment(
            task_id=task.task_id,
            status="adequate",
            supporting_source_ids=["source-1"],
            reasoning="The evidence explains RAG architecture.",
        )
    ]

    result = format_report(sample_report, sample_state)

    assert "### Objective Assessments" in result
    assert "#### Understand RAG architecture" in result
    assert "**Priority:** Critical" in result
    assert "**Coverage:** Adequate" in result
    assert "**Reasoning:** The evidence explains RAG architecture." in result

def test_format_report_excludes_follow_up_assessments(
    sample_report, sample_state
):
    """Verify that follow-up tasks are excluded from objective reporting."""

    initial_task = ResearchTask(
        query="RAG limitations",
        objective="Understand RAG limitations",
        is_critical=False,
    )

    follow_up_task = ResearchTask(
        query="RAG retrieval errors",
        objective="Investigate retrieval errors",
        is_critical=False,
        task_origin="follow_up",
    )

    sample_state["research_tasks"] = [
        initial_task,
        follow_up_task,
    ]

    sample_state["evaluation"].objective_assessments = [
        ObjectiveAssessment(
            task_id=initial_task.task_id,
            status="partially_adequate",
            supporting_source_ids=["source-1"],
            reasoning="Some limitations are covered.",
        ),
        ObjectiveAssessment(
            task_id=follow_up_task.task_id,
            status="adequate",
            supporting_source_ids=["source-1"],
            reasoning="Follow-up evidence was collected.",
        ),
    ]

    result = format_report(sample_report, sample_state)

    # Verify initial objective formatting.
    assert "#### Understand RAG limitations" in result
    assert "**Priority:** Optional" in result
    assert "**Coverage:** Partially Adequate" in result

    # Verify follow-up assessment exclusion.
    assert "#### Investigate retrieval errors" not in result
    assert "Follow-up evidence was collected." not in result

def test_report_context_preserves_previous_critical_gaps(
    sample_state,
):
    previous_evaluation = sample_state["evaluation"].model_copy(
        update={
            "is_sufficient": False,
            "critical_missing_information": [
                "Security risks remain unknown."
            ],
        }
    )

    sample_state["last_successful_evaluation"] = previous_evaluation
    sample_state["evaluation"] = None
    sample_state["termination_reason"] = "evaluation_failed"

    context = json.loads(
        prepare_report_context(sample_state)
    )

    assert context["evaluation"] is None

    assert context["previously_identified_critical_gaps"] == [
        "Security risks remain unknown."
    ]

    assert context["research_status"] == "Incomplete"

def test_fallback_report_preserves_previous_critical_gaps(
    sample_state,
):
    previous_evaluation = sample_state["evaluation"].model_copy(
        update={
            "is_sufficient": False,
            "critical_missing_information": [
                "Security risks remain unknown."
            ],
        }
    )

    sample_state["last_successful_evaluation"] = previous_evaluation
    sample_state["evaluation"] = None
    sample_state["termination_reason"] = "evaluation_failed"

    report = generate_fallback_report(
        sample_state,
        "Evaluation failed.",
    )

    assert "Evidence evaluation is unavailable." in report
    assert "### Previous Evaluation" in report
    assert "### Previously Identified Critical Gaps" in report
    assert "Security risks remain unknown." in report
    assert "**Status:** Incomplete" in report
    assert "**Estimated coverage:**" not in report


def test_reporter_preserves_shortened_evidence(
    sample_state, sample_report, tmp_path
):
    """Verify that benchmark evaluation uses the exact report evidence."""

    with (
        patch(
            "research_agent.nodes.reporter.get_report_generator"
        ) as fake_generator,
        patch(
            "research_agent.nodes.reporter.PROJECT_ROOT",
            tmp_path,
        ),
        patch(
            "research_agent.nodes.reporter.get_settings"
        ) as mock_settings,
    ):
        mock_settings.return_value.max_evidence_content_length = 10
        mock_settings.return_value.max_evidence_context_chars = 24000

        fake_generator.return_value.invoke.return_value = sample_report

        result = reporter_node(sample_state)

    assert result["structured_report"] == sample_report
    assert len(result["report_evidence"]) == 1

    preserved = result["report_evidence"][0]
    original = sample_state["evidence"][0]

    assert preserved.source_id == original.source_id
    assert len(preserved.content) <= 10
    assert preserved.content != original.content


@pytest.fixture
def evaluation_citation_state(sample_state):
    """Create evidence and assessments for citation testing."""

    sample_state["evidence"].append(
        Evidence(
            source_id="source-2",
            title="RAG Limitations",
            url="https://example.com/limitations",
            content="RAG depends on retrieval quality.",
            search_query="RAG limitations",
            relevance_score=0.9,
        )
    )

    task = ResearchTask(
        query="RAG architecture and limitations",
        objective="Understand RAG architecture and limitations",
        is_critical=True,
    )

    sample_state["research_tasks"] = [task]

    sample_state["evaluation"].objective_assessments = [
        ObjectiveAssessment(
            task_id=task.task_id,
            status="adequate",
            supporting_source_ids=["source-1", "source-2"],
            reasoning="Sources source-1 and [source-2] support this objective.",
        )
    ]

    sample_state["evaluation"].reasoning = (
        "Sources source-1 and source-2 provide sufficient evidence."
    )

    return sample_state


def test_report_reuses_finding_citation(
    sample_report,
    evaluation_citation_state,
):
    """Verify consistent numbering across findings and assessments."""

    result = format_report(
        sample_report,
        evaluation_citation_state,
    )

    assert "RAG retrieves information before generation. [1]" in result

    assert (
        "**Reasoning:** Sources [1] and [2] support this objective."
        in result
    )

    assert "**Supporting sources:** [1] [2]" in result

    assert result.count("https://example.com/rag") == 1


def test_report_includes_evaluator_only_source(
    sample_report,
    evaluation_citation_state,
):
    """Verify that evaluator-only sources appear in references."""

    result = format_report(
        sample_report,
        evaluation_citation_state,
    )

    references = result.split("## References", 1)[1]

    assert "[2]" in references
    assert "RAG Limitations" in references
    assert "https://example.com/limitations" in references


def test_report_formats_overall_evaluation_reasoning(
    sample_report,
    evaluation_citation_state,
):
    """Verify citation formatting in overall evaluation reasoning."""

    result = format_report(
        sample_report,
        evaluation_citation_state,
    )

    assert (
        "Sources [1] and [2] provide sufficient evidence."
        in result
    )


def test_report_preserves_unknown_evaluation_source(
    sample_report,
    evaluation_citation_state,
):
    """Verify that unknown source IDs are not assigned citations."""

    assessment = (
        evaluation_citation_state["evaluation"]
        .objective_assessments[0]
    )

    assessment.supporting_source_ids.append("unknown-source")

    assessment.reasoning = (
        "Sources source-1 and unknown-source were mentioned."
    )

    result = format_report(
        sample_report,
        evaluation_citation_state,
    )

    assert (
        "Sources [1] and unknown-source were mentioned."
        in result
    )

    assert "[3]" not in result

    references = result.split("## References", 1)[1]

    assert "unknown-source" not in references


def test_fallback_report_preserves_evidence_numbering(
    evaluation_citation_state,
):
    """Verify that fallback citations match evidence numbering."""

    result = generate_fallback_report(
        evaluation_citation_state,
        reason="Simulated report generation failure",
    )

    assert "### Source 1:" in result
    assert "### Source 2: RAG Limitations" in result

    assert (
        "Sources [1] and [2] provide sufficient evidence."
        in result
    )

    assert (
        "**Supporting sources:** [1] [2]"
        in result
    )


def test_objective_citations_use_only_supporting_sources(
    sample_report,
    evaluation_citation_state,
):
    """Prevent citations outside an objective's supporting sources."""

    assessment = (
        evaluation_citation_state["evaluation"]
        .objective_assessments[0]
    )

    assessment.supporting_source_ids = ["source-1"]

    assessment.reasoning = (
        "Source source-1 supports this objective, "
        "while source-2 was also mentioned."
    )

    result = format_report(
        sample_report,
        evaluation_citation_state,
    )

    assert (
        "Source [1] supports this objective, "
        "while source-2 was also mentioned."
        in result
    )

    assert "**Supporting sources:** [1]" in result
    assert "**Supporting sources:** [1] [2]" not in result


def test_report_formats_evaluation_gap_citations(
    sample_report,
    evaluation_citation_state,
):
    """Verify citation formatting across evaluation gap categories."""

    evaluation = evaluation_citation_state["evaluation"]

    evaluation.missing_information = [
        "Source source-1 lacks implementation details."
    ]

    evaluation.critical_missing_information = [
        "Source source-2 lacks performance measurements."
    ]

    evaluation.conflicting_information = [
        "Sources source-1 and source-2 disagree.",
        "Source unknown-source could not be verified.",
    ]

    result = format_report(
        sample_report,
        evaluation_citation_state,
    )

    assert "Source [1] lacks implementation details." in result

    assert "Source [2] lacks performance measurements." in result

    assert "Sources [1] and [2] disagree." in result

    assert "Source unknown-source could not be verified." in result


def test_evaluator_reference_outside_reporter_context(
    sample_report,
    evaluation_citation_state,
):
    """Allow evaluator references outside the reporter context."""

    context = optimize_evidence_context(
        evidence=evaluation_citation_state["evidence"][:1],
        research_tasks=evaluation_citation_state["research_tasks"],
        max_context_chars=12000,
    )

    assert context.included_count == 1

    result = format_report(
        sample_report,
        evaluation_citation_state,
        context,
    )

    assert "**Supporting sources:** [1] [2]" in result

    references = result.split("## References", 1)[1]

    assert "https://example.com/limitations" in references


def test_evaluator_reference_does_not_bypass_finding_validation(
    sample_report,
    evaluation_citation_state,
):
    """Reject finding citations outside the reporter context."""

    context = optimize_evidence_context(
        evidence=evaluation_citation_state["evidence"][:1],
        research_tasks=evaluation_citation_state["research_tasks"],
        max_context_chars=12000,
    )

    assert context.included_count == 1

    sample_report.findings[0].source_ids = ["source-2"]

    with pytest.raises(ValueError, match="Unknown source ID"):
        format_report(
            sample_report,
            evaluation_citation_state,
            context,
        )

def test_reporter_node_storage_disabled(
    sample_state,
    sample_report,
):
    """Verify that disabling persistence prevents filesystem storage."""

    sample_state["persist_report"] = False

    with patch(
        "research_agent.nodes.reporter.get_report_generator"
    ) as fake_generator, patch(
        "research_agent.nodes.reporter.save_report"
    ) as fake_storage:

        fake_generator.return_value.invoke.return_value = (
            sample_report
        )

        result = reporter_node(sample_state)

    # Verify that report generation still occurs.
    fake_generator.return_value.invoke.assert_called_once()

    # Verify that filesystem storage is never attempted.
    fake_storage.assert_not_called()

    # Verify that the generated report is preserved.
    assert result["final_report"]
    assert result["structured_report"] == sample_report
    assert result["report_path"] is None
    assert result["errors"] == []

def test_reporter_fallback_storage_disabled(sample_state):
    """Verify that fallback reports are not saved when persistence is disabled."""

    sample_state["persist_report"] = False

    with patch(
        "research_agent.nodes.reporter.get_report_generator"
    ) as fake_generator, patch(
        "research_agent.nodes.reporter.save_report"
    ) as fake_storage:

        fake_generator.return_value.invoke.side_effect = (
            RuntimeError("LLM request failed")
        )

        result = reporter_node(sample_state)

    # Verify that structured report generation was attempted.
    fake_generator.return_value.invoke.assert_called_once()

    # Verify that filesystem storage was never attempted.
    fake_storage.assert_not_called()

    # Verify that the fallback report is preserved.
    assert result["final_report"]
    assert result["structured_report"] is None
    assert result["report_path"] is None
    assert "Reporter failed: RuntimeError" in result["errors"]