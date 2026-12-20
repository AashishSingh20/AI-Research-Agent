from functools import lru_cache
from pydantic import ValidationError

# Import the client used to communicate with Tavily.
from tavily import TavilyClient

# Import our centralized application settings.
from research_agent.config import get_settings

from research_agent.utils.source_quality import assess_source_quality

# Import our evidence model for structured data validation.
from research_agent.models import Evidence

# Cache the client so we can reuse it across multiple searches.
@lru_cache(maxsize=1)
def get_search_client() -> TavilyClient:
    """Return a reusable Tavily search client."""

    # Load our application configuration.
    settings = get_settings()

    # Check whether the Tavily API key is available.
    if settings.tavily_api_key is None:
        raise ValueError("TAVILY_API_KEY is required for web search")

    # Extract the actual API key from the SecretStr object.
    api_key = settings.tavily_api_key.get_secret_value()

    # Reject empty or whitespace-only API keys.
    if not api_key.strip():
        raise ValueError("TAVILY_API_KEY must not be empty")

    # Create and return the Tavily client.
    return TavilyClient(api_key=api_key)

def search_web(query: str, timeout: float | None = None):
    """Search the web using Tavily and return the response."""

    # Reject empty or whitespace-only search queries.
    if not query.strip():
        raise ValueError("Search query must not be empty")

    # Load our configured search limits and timeout.
    settings = get_settings()

    # Retrieve the cached Tavily client.
    client = get_search_client()

    # Send the search request to Tavily.
    response = client.search(
        query=query,
        search_depth="basic",
        max_results=settings.max_results_per_search,
        timeout=settings.search_timeout if timeout is None else timeout,
        include_answer=False,
        include_raw_content=False,
    )

    # Return the search response for further processing.
    return response

def result_to_evidence(result: dict, query: str) -> Evidence:
    """Convert a Tavily result into validated evidence with source metadata."""

    # Validate the original search result.
    evidence = Evidence(
        title=result.get("title"),
        url=result.get("url"),
        content=result.get("content"),
        search_query=query,
        relevance_score=result.get("score"),
    )

    # Assess the quality of the validated source.
    source_quality = assess_source_quality(str(evidence.url))

    # Return evidence with additional source metadata.
    return evidence.model_copy(update=source_quality)

def process_search_response(
    response: dict,
    query: str,
) -> tuple[list[Evidence], list[str]]:
    """Convert valid search results into evidence and collect errors."""

    # Store successfully validated evidence.
    evidence_list = []

    # Store errors encountered during processing.
    errors = []

    # Check whether the response has the expected structure.
    if not isinstance(response, dict):
        raise ValueError("Search response must be a dictionary")

    results = response.get("results")

    # Search results must be provided as a list.
    if not isinstance(results, list):
        raise ValueError("Search results must be a list")

    # Process each search result individually.
    for index, result in enumerate(results):

        # Skip results that are not dictionaries.
        if not isinstance(result, dict):
            errors.append(f"Result {index + 1}: Invalid format")
            continue

        try:
            # Convert and validate the search result.
            evidence = result_to_evidence(result, query)

            # Store valid evidence.
            evidence_list.append(evidence)

        except ValidationError:
            # Record the error without stopping the loop.
            errors.append(f"Result {index + 1}: Invalid evidence")

    # Return both valid evidence and collected errors.
    return evidence_list, errors

def deduplicate_evidence(
    existing_evidence: list[Evidence],
    new_evidence: list[Evidence],
) -> list[Evidence]:
    """Return unique new evidence based on source URLs."""

    # Collect URLs that are already stored in our research state.
    seen_urls = {
        str(evidence.url) for evidence in existing_evidence
    }

    # Store only new, unique evidence.
    unique_evidence = []

    # Check each newly collected source.
    for evidence in new_evidence:

        # Convert Pydantic's HttpUrl object into a string.
        url = str(evidence.url)

        # Skip the source if its URL already exists.
        if url in seen_urls:
            continue

        # Store the unique evidence.
        unique_evidence.append(evidence)

        # Remember this URL to prevent further duplicates.
        seen_urls.add(url)

    # Return only the newly collected unique evidence.
    return unique_evidence