from research_agent.models import Evidence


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
        }
        for item in evidence
    ]