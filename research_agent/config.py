from functools import lru_cache
from pathlib import Path
from typing import Literal

# Field is used to define default values and validation rules.
from pydantic import Field, SecretStr, field_validator, model_validator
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
    
    # Logging configuration
    log_level: Literal[
        "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"
    ] = "INFO"

    # API credentials
    groq_api_key: SecretStr
    tavily_api_key: SecretStr | None = None

    # LLM configuration
    groq_model: str = "openai/gpt-oss-20b"

    # Maximum timeout for an individual LLM request.
    llm_timeout: float = Field(default=30.0, gt=0, allow_inf_nan=False)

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

    # Evidence context configuration

    # Maximum characters retained from each evidence content.
    max_evidence_content_length: int = Field(
        default=800,
        ge=1,
    )

    # Maximum combined characters in serialized evidence context,
    # including evidence metadata and JSON formatting.
    max_evidence_context_chars: int = Field(
        default=12000,
        ge=2,
    )

    # Retry configuration

    # Maximum retries after the initial API attempt.
    max_retries: int = Field(default=2, ge=0, le=5)

    # Initial waiting time for temporary failures.
    retry_base_delay: float = Field(default=1.0, gt=0)

    # Maximum exponential backoff delay in seconds.
    retry_max_delay: float = Field(default=60.0, gt=0)

    # Maximum random delay added to exponential backoff.
    retry_jitter: float = Field(default=1.0, ge=0)
    
    # Research execution limits

    # Maximum number of LLM calls per research session.
    max_llm_calls: int = Field(default=20, ge=1)
    
    # Maximum number of research iterations.
    max_iterations: int = Field(default=3, ge=1)
    
    # Maximum execution time in seconds.
    max_execution_time: int = Field(default=300, ge=1)

    # Time reserved for final report generation.
    report_time_reserve: int = Field(default=30, ge=0)

    # LLM calls reserved for final report generation.
    report_llm_reserve: int = Field(default=1, ge=0)

    # Application-wide research usage limits

    # Maximum research executions allowed per UTC calendar day
    # within a single application process.
    max_daily_research_runs: int = Field(default=10, ge=1)

    # Minimum waiting time after a research execution finishes.
    research_cooldown_seconds: int = Field(default=60, ge=0)

    @field_validator("groq_api_key")
    @classmethod
    def validate_groq_api_key(cls, value: SecretStr) -> SecretStr:
        """Reject empty or whitespace-only Groq API keys."""
        if not value.get_secret_value().strip():
            raise ValueError("GROQ_API_KEY must not be empty")

        return value

    @model_validator(mode="after")
    def validate_retry_settings(self) -> "Settings":
        """Ensure retry configuration values are consistent."""

        if self.retry_base_delay > self.retry_max_delay:
            raise ValueError(
                "retry_base_delay must not exceed retry_max_delay"
            )

        return self

    @model_validator(mode="after")
    def validate_execution_budget(self) -> "Settings":
        """Ensure reserved resources leave room for research."""
    
        if self.report_time_reserve >= self.max_execution_time:
            raise ValueError(
                "report_time_reserve must be less than max_execution_time"
            )
    
        if self.report_llm_reserve >= self.max_llm_calls:
            raise ValueError(
                "report_llm_reserve must be less than max_llm_calls"
            )
    
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached instance of application settings."""
    return Settings()
