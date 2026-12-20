from urllib.parse import urlparse
from research_agent.models import Evidence

def extract_domain(url: str) -> str:
    """Extract a normalized hostname from a source URL."""

    # Parse the URL into its individual components.
    parsed_url = urlparse(url)

    # Extract the hostname.
    domain = parsed_url.hostname

    # Reject URLs without a valid hostname or HTTP scheme.
    if not domain or parsed_url.scheme not in ("http", "https"):
        raise ValueError("Invalid source URL")

    # Normalize the hostname.
    domain = domain.lower().rstrip(".")

    # Remove the common www prefix.
    if domain.startswith("www."):
        domain = domain[4:]

    return domain

SOURCE_DOMAINS = {
    "academic": (
        "arxiv.org",
        "acm.org",
        "ieee.org",
        "springer.com",
        "nature.com",
        "sciencedirect.com",
        "aclanthology.org",
    ),
    "government": (
        "gov",
        "gov.in",
        "gov.uk",
        "nic.in",
    ),
    "educational": (
        "edu",
        "edu.in",
        "ac.in",
        "ac.uk",
    ),
    "official_documentation": (
        "docs.python.org",
        "docs.pytorch.org",
        "pytorch.org",
        "tensorflow.org",
        "docs.langchain.com",
        "docs.tavily.com",
        "learn.microsoft.com",
    ),
    "news": (
        "reuters.com",
        "apnews.com",
        "bbc.com",
        "bbc.co.uk",
    ),
    "publishing_platform": (
        "medium.com",
        "dev.to",
        "hashnode.com",
        "substack.com",
    ),
    "community": (
        "reddit.com",
        "stackoverflow.com",
        "quora.com",
    ),
}


def classify_source(domain: str) -> str:
    """Classify a normalized hostname using predefined rules."""

    for source_type, known_domains in SOURCE_DOMAINS.items():

        for known_domain in known_domains:

            if (
                domain == known_domain
                or domain.endswith("." + known_domain)
            ):
                return source_type

    return "unknown"

SOURCE_CREDIBILITY_SCORES = {
    "government": 0.90,
    "official_documentation": 0.90,
    "academic": 0.85,
    "educational": 0.80,
    "news": 0.75,
    "publishing_platform": 0.50,
    "community": 0.40,
    "unknown": 0.50,
}


def estimate_credibility(source_type: str) -> float:
    """Estimate source credibility using its classification."""

    return SOURCE_CREDIBILITY_SCORES.get(
        source_type,
        SOURCE_CREDIBILITY_SCORES["unknown"],
    )

def assess_source_quality(url: str) -> dict:
    """Assess source quality using domain-based heuristics."""

    domain = extract_domain(url)

    source_type = classify_source(domain)

    credibility_score = estimate_credibility(source_type)

    return {
        "source_domain": domain,
        "source_type": source_type,
        "credibility_score": credibility_score,
    }

def calculate_source_diversity(
    evidence: list[Evidence],
) -> float:
    """Calculate the ratio of unique hostnames to total sources."""

    # Avoid division by zero when no evidence exists.
    if not evidence:
        return 0.0

    # Collect unique normalized hostnames.
    unique_domains = {
        extract_domain(str(item.url))
        for item in evidence
    }

    # Calculate the source diversity ratio.
    return len(unique_domains) / len(evidence)