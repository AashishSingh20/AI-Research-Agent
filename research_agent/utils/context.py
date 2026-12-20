
import json
from dataclasses import dataclass

from research_agent.models import Evidence, ResearchTask


@dataclass
class EvidenceContext:
    """Store optimized evidence and context preparation statistics."""

    evidence: list[dict]
    total_count: int
    included_count: int
    omitted_count: int
    truncated_count: int
    character_count: int


def prepare_evidence_context(
    evidence: list[Evidence],
    max_content_length: int = 800,
) -> list[dict]:
    """Prepare compact evidence for LLM consumption."""

    if max_content_length <= 0:
        raise ValueError(
            "Maximum content length must be positive."
        )

    return [
        {
            "source_id": item.source_id,
            "title": item.title,
            "url": str(item.url),
            "content": item.content[:max_content_length],
            "search_query": item.search_query,
            "relevance_score": item.relevance_score,
            "source_domain": item.source_domain,
            "source_type": item.source_type,
            "credibility_score": item.credibility_score,
        }
        for item in evidence
    ]


def serialize_evidence(evidence: list[dict]) -> str:
    """Convert evidence into compact JSON."""

    return json.dumps(
        evidence,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def get_relevance_score(evidence: Evidence) -> float:
    """Return a sortable relevance score."""

    # Missing scores are ranked below known scores.
    if evidence.relevance_score is None:
        return -1.0

    return evidence.relevance_score


def prioritize_evidence(
    evidence: list[Evidence],
    research_tasks: list[ResearchTask],
) -> list[Evidence]:
    """Prioritize query coverage and evidence relevance."""

    # Sort evidence by relevance, highest first.
    ranked_evidence = sorted(
        evidence,
        key=get_relevance_score,
        reverse=True,
    )

    # Identify critical research queries.
    critical_queries = [
        task.query
        for task in research_tasks
        if task.is_critical
    ]

    # Identify follow-up research queries.
    follow_up_queries = [
        task.query
        for task in research_tasks
        if task.task_origin == "follow_up"
    ]

    # Identify remaining research queries.
    remaining_queries = [
        task.query
        for task in research_tasks
    ]

    # Combine queries in priority order and remove duplicates.
    prioritized_queries = list(dict.fromkeys(
        critical_queries
        + follow_up_queries
        + remaining_queries
    ))

    prioritized = []
    selected_ids: set[str] = set()

    # Select the best available source for each query.
    for query in prioritized_queries:
        for item in ranked_evidence:
            if (
                item.search_query == query
                and item.source_id not in selected_ids
            ):
                prioritized.append(item)
                selected_ids.add(item.source_id)
                break

    # Fill the remaining context with relevant evidence.
    for item in ranked_evidence:
        if item.source_id not in selected_ids:
            prioritized.append(item)
            selected_ids.add(item.source_id)

    return prioritized


def optimize_evidence_context(
    evidence: list[Evidence],
    research_tasks: list[ResearchTask],
    max_content_length: int = 800,
    max_context_chars: int = 24000,
) -> EvidenceContext:
    """Prepare prioritized evidence within configured character limits."""

    # Validate individual and aggregate limits.
    if max_content_length <= 0:
        raise ValueError(
            "Maximum content length must be positive."
        )

    if max_context_chars < 2:
        raise ValueError(
            "Maximum context length must be at least 2."
        )

    # Prioritize evidence without modifying the original list.
    ranked_evidence = prioritize_evidence(
        evidence,
        research_tasks,
    )

    selected_evidence: list[dict] = []
    truncated_count = 0

    # An empty JSON list contains two characters: [].
    character_count = 2

    for item in ranked_evidence:

        # Reuse the existing individual truncation logic.
        prepared = prepare_evidence_context(
            [item],
            max_content_length=max_content_length,
        )[0]

        # Measure the exact size of the serialized evidence object.
        item_size = len(json.dumps(
            prepared,
            separators=(",", ":"),
            ensure_ascii=False,
        ))

        # Additional evidence items require a separating comma.
        separator_size = 1 if selected_evidence else 0

        required_size = item_size + separator_size

        # Skip evidence that cannot fit within the remaining budget.
        # Continue checking because a smaller source may still fit.
        if character_count + required_size > max_context_chars:
            continue

        selected_evidence.append(prepared)
        character_count += required_size

        # Track content shortened by the individual limit.
        if len(item.content) > len(prepared["content"]):
            truncated_count += 1

    # Return optimized evidence together with its statistics.
    return EvidenceContext(
        evidence=selected_evidence,
        total_count=len(evidence),
        included_count=len(selected_evidence),
        omitted_count=len(evidence) - len(selected_evidence),
        truncated_count=truncated_count,
        character_count=character_count,
    )
