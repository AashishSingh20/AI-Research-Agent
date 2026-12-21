from research_agent.models import Evidence, ResearchReport
import re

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


def extend_citation_map(
    citation_map: dict[str, int],
    source_ids: list[str],
    evidence_map: dict[str, Evidence],
) -> dict[str, int]:
    """Extend citation numbering using known evidence sources."""

    extended_map = citation_map.copy()

    next_number = max(
        extended_map.values(),
        default=0,
    ) + 1

    for source_id in source_ids:

        if source_id not in evidence_map:
            continue

        if source_id in extended_map:
            continue

        extended_map[source_id] = next_number

        next_number += 1

    return extended_map



def format_source_ids(
    text: str,
    citation_map: dict[str, int],
) -> str:
    """Replace known source IDs with numbered citations."""

    if not text or not citation_map:
        return text

    source_ids = sorted(
        citation_map,
        key=len,
        reverse=True,
    )

    alternatives = "|".join(
        re.escape(source_id)
        for source_id in source_ids
    )

    pattern = (
        rf"\[(?P<bracketed>{alternatives})\]"
        rf"|(?<![\w-])(?P<bare>{alternatives})(?![\w-])"
    )

    return re.sub(
        pattern,
        lambda match: (
            f"[{citation_map[match.group('bracketed') or match.group('bare')]}]"
        ),
        text,
    )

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