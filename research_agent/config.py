from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr, field_validator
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
