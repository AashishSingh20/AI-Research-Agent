from research_agent.models import Evidence
from research_agent.tools.search import result_to_evidence
from research_agent.tools.search import process_search_response
from research_agent.tools.search import deduplicate_evidence

from unittest.mock import patch
from pydantic import SecretStr
from research_agent.tools.search import get_search_client

from research_agent.tools.search import search_web

import pytest
from pydantic import ValidationError

def test_result_to_evidence():
    # Create a sample Tavily search result.
    result = {
        "title": "Agentic AI",
        "url": "https://example.com",
        "content": "Agentic AI performs tasks autonomously.",
        "score": 0.9,
    }

    query = "What is Agentic AI?"

    # Convert the dictionary into an Evidence object.
    evidence = result_to_evidence(result, query)

    # Verify the object type.
    assert isinstance(evidence, Evidence)

    # Verify that all fields were converted correctly.
    assert evidence.title == result["title"]
    assert str(evidence.url) == "https://example.com/"
    assert evidence.content == result["content"]
    assert evidence.relevance_score == 0.9
    assert evidence.search_query == query

    # Verify that a source ID was generated.
    assert evidence.source_id

def test_invalid_search_result():
    # Create an invalid search result.
    result = {
        "title": "",
        "url": "invalid-url",
        "content": "Agentic AI performs tasks autonomously.",
        "score": 1.5,
    }

    # Verify that Pydantic rejects invalid evidence.
    with pytest.raises(ValidationError):
        result_to_evidence(
            result,
            "What is Agentic AI?",
        )

def test_process_search_response():
    # Create a response containing valid and invalid results.
    response = {
        "results": [
            {
                "title": "Agentic AI",
                "url": "https://example.com",
                "content": "Agentic AI performs tasks autonomously.",
                "score": 0.9,
            },
            {
                "title": "",
                "url": "invalid-url",
                "content": "Invalid evidence.",
                "score": 1.5,
            },
            "Invalid result format",
        ]
    }

    # Process all search results.
    evidence, errors = process_search_response(
        response,
        "What is Agentic AI?",
    )

    # Verify that only valid evidence is collected.
    assert len(evidence) == 1
    assert evidence[0].title == "Agentic AI"

    # Verify that both errors are recorded.
    assert len(errors) == 2
    assert errors[0] == "Result 2: Invalid evidence"
    assert errors[1] == "Result 3: Invalid format"

@pytest.mark.parametrize(
    "response",
    [
        None,
        [],
        {},
        {"results": None},
        {"results": "invalid"},
        {"results": {}},
    ],
)
def test_malformed_search_response(response):
    # Verify that incorrectly structured responses are rejected.
    with pytest.raises(ValueError):
        process_search_response(
            response,
            "What is Agentic AI?",
        )

def test_deduplicate_evidence():
    # Create evidence that already exists.
    existing = Evidence(
        title="Source A",
        url="https://example.com",
        content="Existing information.",
        search_query="Agentic AI",
    )

    # Create a new unique source.
    new = Evidence(
        title="Source B",
        url="https://example.org",
        content="New information.",
        search_query="Agentic AI applications",
    )

    # Create lists containing duplicate evidence.
    existing_evidence = [existing]
    new_evidence = [existing, new, new]

    # Remove duplicate sources.
    result = deduplicate_evidence(
        existing_evidence,
        new_evidence,
    )

    # Verify that only the new unique source is returned.
    assert len(result) == 1
    assert result[0] == new

    # Verify that the original lists remain unchanged.
    assert len(existing_evidence) == 1
    assert len(new_evidence) == 3

def test_get_search_client():
    # Clear any previously cached client.
    get_search_client.cache_clear()

    try:
        with patch(
            "research_agent.tools.search.get_settings"
        ) as mock_settings, patch(
            "research_agent.tools.search.TavilyClient"
        ) as mock_client:

            # Provide a fake API key.
            mock_settings.return_value.tavily_api_key = (
                SecretStr("fake-api-key")
            )

            # Request the client twice.
            client1 = get_search_client()
            client2 = get_search_client()

            # Verify that both are the same object.
            assert client1 is client2

            # Verify that the client was created only once.
            mock_client.assert_called_once_with(
                api_key="fake-api-key"
            )

    finally:
        # Remove the fake client from the cache.
        get_search_client.cache_clear()

def test_search_web():
    # Create a fake API response.
    fake_response = {"results": []}

    with patch(
        "research_agent.tools.search.get_settings"
    ) as mock_settings, patch(
        "research_agent.tools.search.get_search_client"
    ) as mock_client:

        # Provide fake configuration values.
        mock_settings.return_value.max_results_per_search = 5
        mock_settings.return_value.search_timeout = 30

        # Configure the fake client's search response.
        mock_client.return_value.search.return_value = fake_response

        # Execute our search function.
        response = search_web("What is Agentic AI?")

        # Verify the arguments passed to Tavily.
        mock_client.return_value.search.assert_called_once_with(
            query="What is Agentic AI?",
            search_depth="basic",
            max_results=5,
            timeout=30,
            include_answer=False,
            include_raw_content=False,
        )

        # Verify that the response is returned correctly.
        assert response == fake_response

@pytest.mark.parametrize("query", ["", "   ", "\n"])
def test_empty_search_query(query):

    with patch(
        "research_agent.tools.search.get_search_client"
    ) as mock_client:

        # Verify that empty queries are rejected.
        with pytest.raises(
            ValueError,
            match="Search query must not be empty",
        ):
            search_web(query)

        # Verify that no search client is requested.
        mock_client.assert_not_called()


@pytest.mark.parametrize("timeout", [15.0, 5.0, 0.5])
def test_search_web_custom_timeout(timeout):
    """Verify that a custom timeout overrides the default timeout."""

    fake_response = {"results": []}

    with (
        patch(
            "research_agent.tools.search.get_settings"
        ) as mock_settings,
        patch(
            "research_agent.tools.search.get_search_client"
        ) as mock_client,
    ):
        # Configure the default search settings.
        mock_settings.return_value.max_results_per_search = 5
        mock_settings.return_value.search_timeout = 30

        # Simulate a successful Tavily response.
        mock_client.return_value.search.return_value = fake_response

        # Execute the search with a custom timeout.
        response = search_web(
            "What is Agentic AI?",
            timeout=timeout,
        )

        # Verify that Tavily receives the custom timeout.
        mock_client.return_value.search.assert_called_once_with(
            query="What is Agentic AI?",
            search_depth="basic",
            max_results=5,
            timeout=timeout,
            include_answer=False,
            include_raw_content=False,
        )

        # Verify that the response is preserved.
        assert response == fake_response

@pytest.mark.parametrize(
    "url, domain, source_type, credibility",
    [
        (
            "https://arxiv.org/abs/1706.03762",
            "arxiv.org",
            "academic",
            0.85,
        ),
        (
            "https://www.nasa.gov/research",
            "nasa.gov",
            "government",
            0.90,
        ),
        (
            "https://example.com/article",
            "example.com",
            "unknown",
            0.50,
        ),
    ],
)
def test_result_to_evidence_source_quality(
    url, domain, source_type, credibility
):
    """Verify automatic source quality enrichment."""

    result = {
        "title": "Sample Research",
        "url": url,
        "content": "Sample research content",
        "score": 0.92,
    }

    evidence = result_to_evidence(
        result,
        "Sample research query",
    )

    # Verify new source metadata.
    assert evidence.source_domain == domain
    assert evidence.source_type == source_type
    assert evidence.credibility_score == credibility

    # Verify original evidence remains unchanged.
    assert evidence.relevance_score == 0.92
    assert evidence.title == "Sample Research"
    assert evidence.content == "Sample research content"
    assert evidence.search_query == "Sample research query"