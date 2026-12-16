from functools import lru_cache
from langchain_groq import ChatGroq
from research_agent.config import get_settings

@lru_cache(maxsize=1)
def get_llm() -> ChatGroq:
    """Create and return the configured Groq LLM client."""

    settings = get_settings()

    return ChatGroq(
        model=settings.groq_model,
        api_key=settings.groq_api_key,
        temperature=0.0,
        timeout=settings.llm_timeout,
        max_retries=0,
    )