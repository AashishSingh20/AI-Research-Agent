from research_agent.models import (
    Evidence,
    EvaluationResult,
    ObjectiveAssessment,
    ObjectiveAssessmentStatus,
    RawEvaluationResult,
    ResearchTask,
    CriticalGapResolution,
)


# Numerical scores assigned to objective assessment statuses.
OBJECTIVE_STATUS_SCORES: dict[
    ObjectiveAssessmentStatus, float
] = {
    "adequate": 1.0,
    "partially_adequate": 0.5,
    "inadequate": 0.0,
}

def get_initial_tasks(
    research_tasks: list[ResearchTask],
) -> list[ResearchTask]:
    """Return only tasks belonging to the initial research plan."""

    return [
        task
        for task in research_tasks
        if task.task_origin == "initial"
    ]

def create_inadequate_assessment(
    task: ResearchTask,
    reasoning: str,
) -> ObjectiveAssessment:
    """Create a conservative assessment for an unverified objective."""

    return ObjectiveAssessment(
        task_id=task.task_id,
        status="inadequate",
        supporting_source_ids=[],
        reasoning=reasoning,
    )

def group_assessments_by_task(
    assessments: list[ObjectiveAssessment],
) -> dict[str, list[ObjectiveAssessment]]:
    """Group objective assessments by their research task IDs."""

    grouped: dict[str, list[ObjectiveAssessment]] = {}

    for assessment in assessments:
        grouped.setdefault(
            assessment.task_id, []
        ).append(assessment)

    return grouped

def validate_objective_assessment(
    task: ResearchTask,
    assessments: list[ObjectiveAssessment],
    valid_source_ids: set[str],
) -> ObjectiveAssessment:
    """Validate the assessment of a single research objective."""

    if not assessments:
        return create_inadequate_assessment(
            task,
            "No assessment was provided for this objective.",
        )

    if len(assessments) > 1:
        return create_inadequate_assessment(
            task,
            "Multiple assessments were provided for this objective.",
        )

    assessment = assessments[0]

    if assessment.task_id != task.task_id:
        return create_inadequate_assessment(
            task,
            "Assessment references an incorrect task ID.",
        )

    if any(
        source_id not in valid_source_ids
        for source_id in assessment.supporting_source_ids
    ):
        return create_inadequate_assessment(
            task,
            "Assessment references unknown evidence sources.",
        )

    if (
        assessment.status in ("adequate", "partially_adequate")
        and not assessment.supporting_source_ids
    ):
        return create_inadequate_assessment(
            task,
            "Positive coverage was claimed without supporting evidence.",
        )

    return assessment

def validate_objective_assessments(
    research_tasks: list[ResearchTask],
    assessments: list[ObjectiveAssessment],
    evidence: list[Evidence],
) -> list[ObjectiveAssessment]:
    """Return validated assessments for all initial objectives."""

    initial_tasks = get_initial_tasks(research_tasks)

    grouped_assessments = group_assessments_by_task(
        assessments
    )

    valid_source_ids = {
        source.source_id
        for source in evidence
    }

    validated_assessments: list[ObjectiveAssessment] = []

    for task in initial_tasks:
        task_assessments = grouped_assessments.get(
            task.task_id, []
        )

        validated_assessment = validate_objective_assessment(
            task=task,
            assessments=task_assessments,
            valid_source_ids=valid_source_ids,
        )

        validated_assessments.append(validated_assessment)

    return validated_assessments

def calculate_coverage_score(
    assessments: list[ObjectiveAssessment],
) -> float:
    """Calculate coverage from validated objective assessments."""

    if not assessments:
        return 0.0

    total_score = sum(
        OBJECTIVE_STATUS_SCORES[assessment.status]
        for assessment in assessments
    )

    return total_score / len(assessments)

def identify_critical_gaps(
    research_tasks: list[ResearchTask],
    assessments: list[ObjectiveAssessment],
) -> list[str]:
    """Identify critical objectives that are not adequately covered."""

    assessment_map = {
        assessment.task_id: assessment
        for assessment in assessments
    }

    critical_gaps: list[str] = []

    for task in get_initial_tasks(research_tasks):
        if not task.is_critical:
            continue

        assessment = assessment_map.get(task.task_id)

        if assessment is None or assessment.status != "adequate":
            critical_gaps.append(task.objective)

    return critical_gaps

def identify_missing_objectives(
    research_tasks: list[ResearchTask],
    assessments: list[ObjectiveAssessment],
) -> list[str]:
    """Identify all objectives that are not adequately covered."""

    assessment_map = {
        assessment.task_id: assessment
        for assessment in assessments
    }

    missing_objectives: list[str] = []

    for task in get_initial_tasks(research_tasks):
        assessment = assessment_map.get(task.task_id)

        if assessment is None or assessment.status != "adequate":
            missing_objectives.append(task.objective)

    return missing_objectives

def merge_information_gaps(
    *gap_lists: list[str],
) -> list[str]:
    """Merge information gaps while preserving order."""

    merged: list[str] = []
    seen: set[str] = set()

    for gaps in gap_lists:
        for gap in gaps:
            normalized_gap = gap.strip().casefold()

            if not normalized_gap or normalized_gap in seen:
                continue

            seen.add(normalized_gap)
            merged.append(gap.strip())

    return merged

def preserve_unresolved_critical_gaps(
    previous_gaps: list[str],
    current_gaps: list[str],
    resolutions: list[CriticalGapResolution],
    evidence: list[Evidence],
) -> list[str]:
    """Preserve previous critical gaps without valid resolutions."""

    valid_source_ids = {
        source.source_id
        for source in evidence
    }

    current_gap_keys = {
        gap.strip().casefold()
        for gap in current_gaps
    }

    grouped_resolutions: dict[
        str, list[CriticalGapResolution]
    ] = {}

    for resolution in resolutions:
        gap_key = resolution.gap.strip().casefold()

        grouped_resolutions.setdefault(
            gap_key, []
        ).append(resolution)

    unresolved_gaps: list[str] = []

    for gap in previous_gaps:
        gap_key = gap.strip().casefold()

        matching_resolutions = grouped_resolutions.get(
            gap_key, []
        )

        # A currently reported gap cannot be considered resolved.
        if gap_key in current_gap_keys:
            unresolved_gaps.append(gap)
            continue

        # Reject missing or duplicate resolutions.
        if len(matching_resolutions) != 1:
            unresolved_gaps.append(gap)
            continue

        resolution = matching_resolutions[0]

        # Reject resolutions without valid supporting evidence.
        if (
            not resolution.supporting_source_ids
            or any(
                source_id not in valid_source_ids
                for source_id in resolution.supporting_source_ids
            )
        ):
            unresolved_gaps.append(gap)

    return merge_information_gaps(
        unresolved_gaps,
        current_gaps,
    )

def determine_sufficiency(
    raw_is_sufficient: bool,
    assessments: list[ObjectiveAssessment],
    critical_gaps: list[str],
) -> bool:
    """Determine whether research can safely be declared sufficient."""

    if not assessments:
        return False

    if critical_gaps:
        return False

    if not raw_is_sufficient:
        return False

    return any(
        assessment.status == "adequate"
        for assessment in assessments
    )

def build_evaluation_reasoning(
    raw_reasoning: str,
    coverage_score: float,
    is_sufficient: bool,
    critical_gaps: list[str],
) -> str:
    """Add the validated evaluation outcome to the LLM reasoning."""

    decision = "sufficient" if is_sufficient else "insufficient"

    validation_summary = (
        f"Validated coverage: {coverage_score:.1%}. "
        f"Final evidence decision: {decision}. "
        f"Unresolved critical gaps: {len(critical_gaps)}."
    )

    return (
        f"{validation_summary}\n\n"
        f"Original LLM reasoning: {raw_reasoning}"
    )

def process_evaluation(
    raw_evaluation: RawEvaluationResult,
    research_tasks: list[ResearchTask],
    evidence: list[Evidence],
    previous_evaluation: EvaluationResult | None = None,
) -> EvaluationResult:
    """Convert an unverified LLM evaluation into a validated result."""

    assessments = validate_objective_assessments(
        research_tasks=research_tasks,
        assessments=raw_evaluation.objective_assessments,
        evidence=evidence,
    )

    coverage_score = calculate_coverage_score(assessments)

    current_critical_gaps = merge_information_gaps(
        identify_critical_gaps(research_tasks, assessments),
        raw_evaluation.critical_missing_information,
    )

    initial_critical_objectives = {
        task.objective.strip().casefold()
        for task in get_initial_tasks(research_tasks)
        if task.is_critical
    }

    previous_gaps: list[str] = []

    if previous_evaluation is not None:
        previous_gaps = [
            gap
            for gap in previous_evaluation.critical_missing_information
            if gap.strip().casefold()
            not in initial_critical_objectives
        ]

    preserved_gaps = preserve_unresolved_critical_gaps(
        previous_gaps=previous_gaps,
        current_gaps=current_critical_gaps,
        resolutions=raw_evaluation.resolved_critical_gaps,
        evidence=evidence,
    )

    critical_gaps = merge_information_gaps(
        current_critical_gaps,
        preserved_gaps,
    )

    missing_information = merge_information_gaps(
        identify_missing_objectives(research_tasks, assessments),
        raw_evaluation.missing_information,
        critical_gaps,
    )

    is_sufficient = determine_sufficiency(
        raw_is_sufficient=raw_evaluation.is_sufficient,
        assessments=assessments,
        critical_gaps=critical_gaps,
    )

    return EvaluationResult(
        is_sufficient=is_sufficient,
        coverage_score=coverage_score,
        objective_assessments=assessments,
        missing_information=missing_information,
        critical_missing_information=critical_gaps,
        conflicting_information=raw_evaluation.conflicting_information,
        suggested_queries=build_follow_up_queries(
            is_sufficient=is_sufficient,
            suggested_queries=raw_evaluation.suggested_queries,
            critical_gaps=critical_gaps,
            missing_information=missing_information,
        ),
        reasoning=build_evaluation_reasoning(
            raw_reasoning=raw_evaluation.reasoning,
            coverage_score=coverage_score,
            is_sufficient=is_sufficient,
            critical_gaps=critical_gaps,
        ),
    )

def build_follow_up_queries(
    is_sufficient: bool,
    suggested_queries: list[str],
    critical_gaps: list[str],
    missing_information: list[str],
) -> list[str]:
    """Provide fallback research queries when evidence is insufficient."""

    if is_sufficient:
        return []

    if suggested_queries:
        return merge_information_gaps(suggested_queries)

    return merge_information_gaps(
        critical_gaps,
        missing_information,
    )