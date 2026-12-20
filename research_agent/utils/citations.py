from research_agent.models import Evidence, ResearchReport


def build_evidence_map(
    evidence: list[Evidence],
) -> dict[str, Evidence]:
    """Map unique source IDs to their evidence objects."""

    evidence_map: dict[str, Evidence] = {}

    for item in evidence:
        if item.source_id in evidence_map:
            raise ValueError(
                f"Duplicate source ID: {item.source_id}"
            )

        evidence_map[item.source_id] = item

    return evidence_map

def validate_citations(
    report: ResearchReport,
    evidence_map: dict[str, Evidence],
) -> None:
    """Ensure every cited source ID exists in collected evidence."""

    for finding in report.findings:
        for source_id in finding.source_ids:
            if source_id not in evidence_map:
                raise ValueError(
                    f"Unknown source ID: {source_id}"
                )

def build_citation_map(
    report: ResearchReport,
) -> dict[str, int]:
    """Assign citation numbers in order of first appearance."""

    citation_map: dict[str, int] = {}

    for finding in report.findings:
        for source_id in finding.source_ids:
            if source_id not in citation_map:
                citation_map[source_id] = len(citation_map) + 1

    return citation_map

def build_references(
    citation_map: dict[str, int],
    evidence_map: dict[str, Evidence],
) -> list[str]:
    """Generate references from the original collected evidence."""

    references: list[str] = []

    for source_id, number in citation_map.items():
        evidence = evidence_map[source_id]

        reference = f"[{number}] {evidence.title} — {evidence.url}"

        references.append(reference)

    return references

def calculate_citation_validity(
    report: ResearchReport,
    evidence_map: dict[str, Evidence],
) -> float:
    """Calculate the proportion of valid citation occurrences."""

    total_citations = 0
    valid_citations = 0

    # Examine every citation in every finding.
    for finding in report.findings:
        for source_id in finding.source_ids:

            total_citations += 1

            # Check whether the cited source exists.
            if source_id in evidence_map:
                valid_citations += 1

    # Prevent division by zero.
    if total_citations == 0:
        return 0.0

    return valid_citations / total_citations