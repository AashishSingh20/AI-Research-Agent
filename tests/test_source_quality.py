import pytest
from research_agent.models import Evidence

from research_agent.utils.source_quality import (
    extract_domain,
    classify_source,
    estimate_credibility,
    assess_source_quality,
    calculate_source_diversity,
)

@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://arxiv.org/abs/1706.03762", "arxiv.org"),
        ("https://www.arxiv.org/paper", "arxiv.org"),
        ("https://NASA.GOV/research", "nasa.gov"),
        ("https://docs.python.org/3/", "docs.python.org"),
        ("https://example.com:8080/page", "example.com"),
        ("https://example.com./page", "example.com"),
        ("http://example.com", "example.com"),
    ],
)
def test_extract_domain_valid_urls(url, expected):
    """Verify hostname extraction and normalization."""

    assert extract_domain(url) == expected


@pytest.mark.parametrize(
    "url",
    [
        "",
        "invalid-url",
        "https://",
        "ftp://example.com",
        "example.com",
        "https:///paper",
    ],
)
def test_extract_domain_invalid_urls(url):
    """Reject URLs without a hostname or supported scheme."""

    with pytest.raises(ValueError):
        extract_domain(url)

@pytest.mark.parametrize(
    "domain, expected",
    [
        ("arxiv.org", "academic"),
        ("export.arxiv.org", "academic"),
        ("ieee.org", "academic"),
        ("nasa.gov", "government"),
        ("india.gov.in", "government"),
        ("mit.edu", "educational"),
        ("iitb.ac.in", "educational"),
        ("docs.python.org", "official_documentation"),
        ("learn.microsoft.com", "official_documentation"),
        ("reuters.com", "news"),
        ("bbc.co.uk", "news"),
        ("medium.com", "publishing_platform"),
        ("dev.to", "publishing_platform"),
        ("reddit.com", "community"),
        ("stackoverflow.com", "community"),
        ("example.com", "unknown"),
    ],
)
def test_classify_source(domain, expected):
    """Verify correct source classification."""

    assert classify_source(domain) == expected


@pytest.mark.parametrize(
    "domain",
    [
        "fakearxiv.org",
        "arxiv.org.fake.com",
        "fakegov.in",
        "nasa.gov.fake.com",
        "notreddit.com",
        "fake.edu.com",
    ],
)
def test_classify_source_misleading_domains(domain):
    """Prevent incorrect classification of misleading domains."""

    assert classify_source(domain) == "unknown"

@pytest.mark.parametrize(
    "source_type, expected",
    [
        ("government", 0.90),
        ("official_documentation", 0.90),
        ("academic", 0.85),
        ("educational", 0.80),
        ("news", 0.75),
        ("publishing_platform", 0.50),
        ("community", 0.40),
        ("unknown", 0.50),
        ("unrecognized", 0.50),
        ("", 0.50),
    ],
)
def test_estimate_credibility(source_type, expected):
    """Verify predefined credibility scores."""

    score = estimate_credibility(source_type)

    assert score == expected
    assert 0.0 <= score <= 1.0

@pytest.mark.parametrize(
    "url, domain, source_type, score",
    [
        (
            "https://www.arxiv.org/abs/1706.03762",
            "arxiv.org",
            "academic",
            0.85,
        ),
        (
            "https://NASA.GOV/research",
            "nasa.gov",
            "government",
            0.90,
        ),
        (
            "https://medium.com/article",
            "medium.com",
            "publishing_platform",
            0.50,
        ),
        (
            "https://example.com/article",
            "example.com",
            "unknown",
            0.50,
        ),
        (
            "https://arxiv.org.fake.com/paper",
            "arxiv.org.fake.com",
            "unknown",
            0.50,
        ),
    ],
)
def test_assess_source_quality(url, domain, source_type, score):
    """Verify the complete source quality assessment."""

    result = assess_source_quality(url)

    assert result == {
        "source_domain": domain,
        "source_type": source_type,
        "credibility_score": score,
    }


def test_assess_source_quality_invalid_url():
    """Verify that invalid URLs raise an error."""

    with pytest.raises(ValueError):
        assess_source_quality("invalid-url")

@pytest.mark.parametrize(
    "urls, expected",
    [
        ([], 0.0),
        (["https://arxiv.org/paper1"], 1.0),
        (
            [
                "https://arxiv.org/paper1",
                "https://arxiv.org/paper2",
            ],
            0.5,
        ),
        (
            [
                "https://arxiv.org/paper1",
                "https://nasa.gov/research",
            ],
            1.0,
        ),
        (
            [
                "https://www.arxiv.org/paper1",
                "https://arxiv.org/paper2",
            ],
            0.5,
        ),
        (
            [
                "https://arxiv.org/paper1",
                "https://arxiv.org/paper2",
                "https://nasa.gov/research",
            ],
            2 / 3,
        ),
    ],
)
def test_calculate_source_diversity(urls, expected):
    """Verify source diversity across different evidence collections."""

    evidence = [
        Evidence(
            title="Sample Research",
            url=url,
            content="Sample research content",
            search_query="Sample query",
        )
        for url in urls
    ]

    result = calculate_source_diversity(evidence)

    assert result == pytest.approx(expected)