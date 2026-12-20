import pytest

from research_agent.models import (
    Evidence,
    ObjectiveAssessment,
    RawEvaluationResult,
    ResearchTask,
    CriticalGapResolution,
)

from research_agent.utils.evaluation import (
    get_initial_tasks,
    create_inadequate_assessment,
    group_assessments_by_task,
    validate_objective_assessment,
    validate_objective_assessments,
    calculate_coverage_score,
    identify_critical_gaps,
    identify_missing_objectives,
    merge_information_gaps,
    determine_sufficiency,
    build_evaluation_reasoning,
    build_follow_up_queries,
    process_evaluation,
    preserve_unresolved_critical_gaps,
)


@pytest.fixture
def research_task():
    return ResearchTask(
        task_id="task-1",
        query="Hydrogen storage safety",
        objective="Understand storage safety",
        is_critical=True,
    )


@pytest.fixture
def evidence():
    return Evidence(
        source_id="source-1",
        title="Hydrogen storage study",
        url="https://example.com/study",
        content="Example evidence about storage safety.",
        search_query="Hydrogen storage safety",
    )


@pytest.fixture
def assessment():
    return ObjectiveAssessment(
        task_id="task-1",
        status="adequate",
        supporting_source_ids=["source-1"],
        reasoning="The evidence covers storage safety.",
    )

def test_get_initial_tasks(research_task):
    follow_up_task = ResearchTask(
        task_id="task-2",
        query="Hydrogen leakage risks",
        objective="Investigate leakage risks",
        task_origin="follow_up",
        is_critical=False,
    )

    result = get_initial_tasks(
        [research_task, follow_up_task]
    )

    assert result == [research_task]


def test_get_initial_tasks_empty():
    assert get_initial_tasks([]) == []


def test_create_inadequate_assessment(research_task):
    result = create_inadequate_assessment(
        task=research_task,
        reasoning="Missing assessment.",
    )

    assert result.task_id == research_task.task_id
    assert result.status == "inadequate"
    assert result.supporting_source_ids == []
    assert result.reasoning == "Missing assessment."


def test_group_assessments_by_task(assessment):
    duplicate = assessment.model_copy(
        update={"status": "partially_adequate"}
    )

    another = assessment.model_copy(
        update={"task_id": "task-2"}
    )

    result = group_assessments_by_task(
        [assessment, duplicate, another]
    )

    assert result == {
        "task-1": [assessment, duplicate],
        "task-2": [another],
    }


def test_group_assessments_empty():
    assert group_assessments_by_task([]) == {}

def test_validate_valid_assessment(research_task, assessment):
    result = validate_objective_assessment(
        task=research_task,
        assessments=[assessment],
        valid_source_ids={"source-1"},
    )

    assert result == assessment


@pytest.mark.parametrize(
    "scenario",
    [
        "missing",
        "duplicate",
        "wrong_task_id",
        "unknown_source",
        "no_supporting_sources",
        "partial_without_sources",
    ],
)
def test_validate_invalid_assessment(
    research_task,
    assessment,
    scenario,
):
    assessments = [assessment]

    if scenario == "missing":
        assessments = []

    elif scenario == "duplicate":
        assessments = [assessment, assessment]

    elif scenario == "wrong_task_id":
        assessments = [
            assessment.model_copy(
                update={"task_id": "unknown-task"}
            )
        ]

    elif scenario == "unknown_source":
        assessments = [
            assessment.model_copy(
                update={
                    "supporting_source_ids": [
                        "source-1",
                        "unknown-source",
                    ]
                }
            )
        ]

    elif scenario == "no_supporting_sources":
        assessments = [
            assessment.model_copy(
                update={"supporting_source_ids": []}
            )
        ]

    elif scenario == "partial_without_sources":
        assessments = [
            assessment.model_copy(
                update={
                    "status": "partially_adequate",
                    "supporting_source_ids": [],
                }
            )
        ]

    result = validate_objective_assessment(
        task=research_task,
        assessments=assessments,
        valid_source_ids={"source-1"},
    )

    assert result.status == "inadequate"
    assert result.task_id == research_task.task_id
    assert result.supporting_source_ids == []


def test_validate_inadequate_without_sources(
    research_task,
    assessment,
):
    inadequate = assessment.model_copy(
        update={
            "status": "inadequate",
            "supporting_source_ids": [],
        }
    )

    result = validate_objective_assessment(
        task=research_task,
        assessments=[inadequate],
        valid_source_ids=set(),
    )

    assert result == inadequate

def test_validate_all_objective_assessments(
    research_task,
    assessment,
    evidence,
):
    second_task = ResearchTask(
        task_id="task-2",
        query="Hydrogen storage costs",
        objective="Understand storage costs",
        is_critical=False,
    )

    follow_up_task = ResearchTask(
        task_id="task-3",
        query="Hydrogen leakage risks",
        objective="Investigate leakage risks",
        task_origin="follow_up",
        is_critical=False,
    )

    unknown_assessment = assessment.model_copy(
        update={"task_id": "unknown-task"}
    )

    follow_up_assessment = assessment.model_copy(
        update={"task_id": "task-3"}
    )

    result = validate_objective_assessments(
        research_tasks=[
            research_task,
            second_task,
            follow_up_task,
        ],
        assessments=[
            assessment,
            unknown_assessment,
            follow_up_assessment,
        ],
        evidence=[evidence],
    )

    assert len(result) == 2
    assert result[0] == assessment
    assert result[1].task_id == "task-2"
    assert result[1].status == "inadequate"


def test_validate_objectives_without_tasks(
    assessment,
    evidence,
):
    result = validate_objective_assessments(
        research_tasks=[],
        assessments=[assessment],
        evidence=[evidence],
    )

    assert result == []


def test_validate_objectives_without_evidence(
    research_task,
    assessment,
):
    result = validate_objective_assessments(
        research_tasks=[research_task],
        assessments=[assessment],
        evidence=[],
    )

    assert len(result) == 1
    assert result[0].status == "inadequate"
    assert result[0].supporting_source_ids == []

@pytest.mark.parametrize(
    "status, expected_score",
    [
        ("adequate", 1.0),
        ("partially_adequate", 0.5),
        ("inadequate", 0.0),
    ],
)
def test_calculate_single_objective_coverage(
    assessment,
    status,
    expected_score,
):
    updated = assessment.model_copy(
        update={"status": status}
    )

    result = calculate_coverage_score([updated])

    assert result == expected_score


def test_calculate_mixed_objective_coverage(assessment):
    partial = assessment.model_copy(
        update={
            "task_id": "task-2",
            "status": "partially_adequate",
        }
    )

    inadequate = assessment.model_copy(
        update={
            "task_id": "task-3",
            "status": "inadequate",
        }
    )

    result = calculate_coverage_score(
        [assessment, partial, inadequate]
    )

    assert result == pytest.approx(0.5)


def test_calculate_coverage_without_assessments():
    assert calculate_coverage_score([]) == 0.0

@pytest.mark.parametrize(
    "status, expected_gap",
    [
        ("adequate", False),
        ("partially_adequate", True),
        ("inadequate", True),
    ],
)
def test_identify_critical_gaps(
    research_task,
    assessment,
    status,
    expected_gap,
):
    updated = assessment.model_copy(
        update={"status": status}
    )

    result = identify_critical_gaps(
        [research_task],
        [updated],
    )

    expected = (
        [research_task.objective]
        if expected_gap
        else []
    )

    assert result == expected


def test_critical_gap_without_assessment(research_task):
    result = identify_critical_gaps(
        [research_task],
        [],
    )

    assert result == [research_task.objective]


def test_optional_objective_is_not_critical(
    research_task,
):
    optional_task = research_task.model_copy(
        update={"is_critical": False}
    )

    result = identify_critical_gaps(
        [optional_task],
        [],
    )

    assert result == []


def test_identify_missing_optional_objective(
    research_task,
):
    optional_task = research_task.model_copy(
        update={"is_critical": False}
    )

    result = identify_missing_objectives(
        [optional_task],
        [],
    )

    assert result == [optional_task.objective]


def test_adequate_objective_is_not_missing(
    research_task,
    assessment,
):
    result = identify_missing_objectives(
        [research_task],
        [assessment],
    )

    assert result == []


def test_follow_up_excluded_from_gaps(research_task):
    follow_up = research_task.model_copy(
        update={"task_origin": "follow_up"}
    )

    assert identify_critical_gaps([follow_up], []) == []
    assert identify_missing_objectives([follow_up], []) == []

def test_merge_information_gaps():
    result = merge_information_gaps(
        ["Storage safety", "Storage costs"],
        ["storage safety", "Leakage risks"],
        ["  STORAGE COSTS  ", ""],
    )

    assert result == [
        "Storage safety",
        "Storage costs",
        "Leakage risks",
    ]


def test_merge_empty_information_gaps():
    assert merge_information_gaps([], []) == []


@pytest.mark.parametrize(
    "raw_sufficient, status, critical_gaps, expected",
    [
        (True, "adequate", [], True),
        (False, "adequate", [], False),
        (True, "adequate", ["Missing safety data"], False),
        (True, "partially_adequate", [], False),
        (True, "inadequate", [], False),
    ],
)
def test_determine_sufficiency(
    assessment,
    raw_sufficient,
    status,
    critical_gaps,
    expected,
):
    updated = assessment.model_copy(
        update={"status": status}
    )

    result = determine_sufficiency(
        raw_is_sufficient=raw_sufficient,
        assessments=[updated],
        critical_gaps=critical_gaps,
    )

    assert result == expected


def test_sufficiency_without_assessments():
    result = determine_sufficiency(
        raw_is_sufficient=True,
        assessments=[],
        critical_gaps=[],
    )

    assert result is False

def test_build_evaluation_reasoning():
    result = build_evaluation_reasoning(
        raw_reasoning="The evidence is sufficient.",
        coverage_score=0.5,
        is_sufficient=False,
        critical_gaps=["Missing safety information"],
    )

    assert "Validated coverage: 50.0%" in result
    assert "Final evidence decision: insufficient" in result
    assert "Unresolved critical gaps: 1" in result
    assert "Original LLM reasoning:" in result
    assert "The evidence is sufficient." in result


def test_follow_up_queries_when_sufficient():
    result = build_follow_up_queries(
        is_sufficient=True,
        suggested_queries=["Storage costs"],
        critical_gaps=[],
        missing_information=[],
    )

    assert result == []


def test_follow_up_queries_use_llm_suggestions():
    result = build_follow_up_queries(
        is_sufficient=False,
        suggested_queries=["Storage safety", "storage safety"],
        critical_gaps=["Missing safety information"],
        missing_information=["Missing costs"],
    )

    assert result == ["Storage safety"]


def test_follow_up_queries_fallback():
    result = build_follow_up_queries(
        is_sufficient=False,
        suggested_queries=[],
        critical_gaps=["Storage safety"],
        missing_information=["Storage safety", "Storage costs"],
    )

    assert result == [
        "Storage safety",
        "Storage costs",
    ]


def test_follow_up_queries_without_information():
    result = build_follow_up_queries(
        is_sufficient=False,
        suggested_queries=[],
        critical_gaps=[],
        missing_information=[],
    )

    assert result == []

@pytest.fixture
def raw_evaluation(assessment):
    return RawEvaluationResult(
        objective_assessments=[assessment],
        is_sufficient=True,
        missing_information=[],
        critical_missing_information=[],
        conflicting_information=[],
        suggested_queries=[],
        reasoning="The evidence is sufficient.",
    )


def test_process_sufficient_evaluation(
    raw_evaluation,
    research_task,
    evidence,
):
    result = process_evaluation(
        raw_evaluation,
        [research_task],
        [evidence],
    )

    assert result.is_sufficient is True
    assert result.coverage_score == 1.0
    assert result.critical_missing_information == []
    assert result.missing_information == []
    assert result.suggested_queries == []


def test_process_missing_critical_assessment(
    raw_evaluation,
    research_task,
    evidence,
):
    raw = raw_evaluation.model_copy(
        update={"objective_assessments": []}
    )

    result = process_evaluation(
        raw,
        [research_task],
        [evidence],
    )

    assert result.is_sufficient is False
    assert result.coverage_score == 0.0
    assert result.critical_missing_information == [
        research_task.objective
    ]
    assert result.suggested_queries == [
        research_task.objective
    ]

    assert raw.is_sufficient is True


def test_process_additional_critical_gap(
    raw_evaluation,
    research_task,
    evidence,
):
    raw = raw_evaluation.model_copy(
        update={
            "critical_missing_information": [
                "Missing real-world safety data"
            ]
        }
    )

    result = process_evaluation(
        raw,
        [research_task],
        [evidence],
    )

    assert result.coverage_score == 1.0
    assert result.is_sufficient is False
    assert "Missing real-world safety data" in (
        result.critical_missing_information
    )
    assert "Missing real-world safety data" in (
        result.missing_information
    )


def test_process_incomplete_optional_objective(
    raw_evaluation,
    research_task,
    evidence,
):
    optional_task = ResearchTask(
        task_id="task-2",
        query="Hydrogen storage costs",
        objective="Understand storage costs",
        is_critical=False,
    )

    result = process_evaluation(
        raw_evaluation,
        [research_task, optional_task],
        [evidence],
    )

    assert result.coverage_score == 0.5
    assert result.is_sufficient is True
    assert result.critical_missing_information == []
    assert result.missing_information == [
        optional_task.objective
    ]


def test_process_without_initial_tasks(
    raw_evaluation,
    evidence,
):
    result = process_evaluation(
        raw_evaluation,
        [],
        [evidence],
    )

    assert result.is_sufficient is False
    assert result.coverage_score == 0.0
    assert result.objective_assessments == []


def test_process_invalid_evidence_reference(
    raw_evaluation,
    research_task,
):
    result = process_evaluation(
        raw_evaluation,
        [research_task],
        [],
    )

    assert result.is_sufficient is False
    assert result.coverage_score == 0.0
    assert result.objective_assessments[0].status == (
        "inadequate"
    )
    assert result.critical_missing_information == [
        research_task.objective
    ]

# Critical-gap persistence tests

@pytest.fixture
def gap_resolution():
    return CriticalGapResolution(
        gap="Storage safety risks",
        supporting_source_ids=["source-1"],
        reasoning="The evidence addresses storage safety risks.",
    )


def test_preserve_without_previous_gaps(evidence):
    result = preserve_unresolved_critical_gaps(
        previous_gaps=[],
        current_gaps=["Leakage risks"],
        resolutions=[],
        evidence=[evidence],
    )

    assert result == ["Leakage risks"]


def test_preserve_forgotten_critical_gap(evidence):
    result = preserve_unresolved_critical_gaps(
        previous_gaps=["Storage safety risks"],
        current_gaps=[],
        resolutions=[],
        evidence=[evidence],
    )

    assert result == ["Storage safety risks"]


def test_remove_validly_resolved_gap(
    evidence,
    gap_resolution,
):
    result = preserve_unresolved_critical_gaps(
        previous_gaps=["Storage safety risks"],
        current_gaps=[],
        resolutions=[gap_resolution],
        evidence=[evidence],
    )

    assert result == []


@pytest.mark.parametrize(
    "source_ids",
    [
        [],
        ["unknown-source"],
        ["source-1", "unknown-source"],
    ],
)
def test_preserve_gap_with_invalid_sources(
    evidence,
    gap_resolution,
    source_ids,
):
    invalid_resolution = gap_resolution.model_copy(
        update={"supporting_source_ids": source_ids}
    )

    result = preserve_unresolved_critical_gaps(
        previous_gaps=["Storage safety risks"],
        current_gaps=[],
        resolutions=[invalid_resolution],
        evidence=[evidence],
    )

    assert result == ["Storage safety risks"]


def test_preserve_gap_with_duplicate_resolutions(
    evidence,
    gap_resolution,
):
    result = preserve_unresolved_critical_gaps(
        previous_gaps=["Storage safety risks"],
        current_gaps=[],
        resolutions=[gap_resolution, gap_resolution],
        evidence=[evidence],
    )

    assert result == ["Storage safety risks"]


def test_preserve_gap_with_conflicting_resolution(
    evidence,
    gap_resolution,
):
    result = preserve_unresolved_critical_gaps(
        previous_gaps=["Storage safety risks"],
        current_gaps=["storage safety risks"],
        resolutions=[gap_resolution],
        evidence=[evidence],
    )

    assert result == ["Storage safety risks"]


def test_gap_resolution_case_insensitive(
    evidence,
    gap_resolution,
):
    result = preserve_unresolved_critical_gaps(
        previous_gaps=["  STORAGE SAFETY RISKS  "],
        current_gaps=[],
        resolutions=[gap_resolution],
        evidence=[evidence],
    )

    assert result == []


def test_ignore_unrelated_gap_resolution(
    evidence,
    gap_resolution,
):
    result = preserve_unresolved_critical_gaps(
        previous_gaps=["Storage costs"],
        current_gaps=[],
        resolutions=[gap_resolution],
        evidence=[evidence],
    )

    assert result == ["Storage costs"]


def test_validate_multiple_critical_gaps(
    evidence,
    gap_resolution,
):
    result = preserve_unresolved_critical_gaps(
        previous_gaps=[
            "Storage safety risks",
            "Storage costs",
        ],
        current_gaps=["Leakage risks"],
        resolutions=[gap_resolution],
        evidence=[evidence],
    )

    assert result == [
        "Storage costs",
        "Leakage risks",
    ]


def test_preserve_gap_without_evidence(
    gap_resolution,
):
    result = preserve_unresolved_critical_gaps(
        previous_gaps=["Storage safety risks"],
        current_gaps=[],
        resolutions=[gap_resolution],
        evidence=[],
    )

    assert result == ["Storage safety risks"]


def test_preserve_critical_gaps_without_mutation(
    evidence,
):
    previous_gaps = ["Storage safety risks"]
    current_gaps = ["Leakage risks"]

    result = preserve_unresolved_critical_gaps(
        previous_gaps=previous_gaps,
        current_gaps=current_gaps,
        resolutions=[],
        evidence=[evidence],
    )

    assert result == [
        "Storage safety risks",
        "Leakage risks",
    ]

    assert previous_gaps == ["Storage safety risks"]
    assert current_gaps == ["Leakage risks"]

def test_process_preserves_previous_critical_gap(
    raw_evaluation,
    research_task,
    evidence,
):
    previous_raw = raw_evaluation.model_copy(
        update={
            "critical_missing_information": [
                "Storage leakage risks"
            ]
        }
    )

    previous = process_evaluation(
        previous_raw,
        [research_task],
        [evidence],
    )

    current = process_evaluation(
        raw_evaluation,
        [research_task],
        [evidence],
        previous_evaluation=previous,
    )

    assert current.coverage_score == 1.0
    assert current.is_sufficient is False
    assert current.critical_missing_information == [
        "Storage leakage risks"
    ]
    assert current.missing_information == [
        "Storage leakage risks"
    ]
    assert current.suggested_queries == [
        "Storage leakage risks"
    ]


def test_process_removes_resolved_critical_gap(
    raw_evaluation,
    research_task,
    evidence,
    gap_resolution,
):
    previous_raw = raw_evaluation.model_copy(
        update={
            "critical_missing_information": [
                gap_resolution.gap
            ]
        }
    )

    previous = process_evaluation(
        previous_raw,
        [research_task],
        [evidence],
    )

    current_raw = raw_evaluation.model_copy(
        update={
            "resolved_critical_gaps": [gap_resolution]
        }
    )

    current = process_evaluation(
        current_raw,
        [research_task],
        [evidence],
        previous_evaluation=previous,
    )

    assert current.is_sufficient is True
    assert current.critical_missing_information == []
    assert current.missing_information == []


def test_process_reassesses_initial_critical_objective(
    raw_evaluation,
    research_task,
    evidence,
):
    previous_raw = raw_evaluation.model_copy(
        update={"objective_assessments": []}
    )

    previous = process_evaluation(
        previous_raw,
        [research_task],
        [evidence],
    )

    assert previous.is_sufficient is False
    assert previous.critical_missing_information == [
        research_task.objective
    ]

    current = process_evaluation(
        raw_evaluation,
        [research_task],
        [evidence],
        previous_evaluation=previous,
    )

    assert current.is_sufficient is True
    assert current.coverage_score == 1.0
    assert current.critical_missing_information == []