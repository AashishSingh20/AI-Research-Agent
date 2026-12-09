from functools import lru_cache
from pathlib import Path

# Field is used to define default values and validation rules.
from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Centralized application configuration."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # API credentials
    groq_api_key: SecretStr
    tavily_api_key: SecretStr | None = None
    google_api_key: SecretStr | None = None

    # LLM configuration
    groq_model: str = "openai/gpt-oss-20b"

    # Search configuration

    # Maximum number of search API attempts in one research session.
    # ge=1 ensures that the value cannot be zero or negative.
    max_search_calls: int = Field(default=15, ge=1)

    # Maximum number of results requested from Tavily per search.
    # ge=1 sets the minimum and le=20 sets the maximum.
    max_results_per_search: int = Field(default=5, ge=1, le=20)

    # Timeout for an individual search request in seconds.
    # ge=1 ensures that the timeout is always positive.
    search_timeout: int = Field(default=30, ge=1)

    # Research execution limits

    # Maximum number of LLM calls per research session.
    max_llm_calls: int = Field(default=20, ge=1)
    
    # Maximum number of research iterations.
    max_iterations: int = Field(default=3, ge=1)
    
    # Maximum execution time in seconds.
    max_execution_time: int = Field(default=300, ge=1)

    @field_validator("groq_api_key")
    @classmethod
    def validate_groq_api_key(cls, value: SecretStr) -> SecretStr:
        """Reject empty or whitespace-only Groq API keys."""
        if not value.get_secret_value().strip():
            raise ValueError("GROQ_API_KEY must not be empty")

        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached instance of application settings."""
    return Settings()
