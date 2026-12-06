import pytest
from pydantic import ValidationError

from research_agent.config import Settings


def test_valid_groq_api_key():
    settings = Settings(
        _env_file=None,
        groq_api_key="test-api-key",
    )

    assert settings.groq_api_key.get_secret_value() == "test-api-key"


@pytest.mark.parametrize("api_key", ["", " ", "   "])
def test_empty_groq_api_key(api_key):
    with pytest.raises(
        ValidationError,
        match="GROQ_API_KEY must not be empty",
    ):
        Settings(
            _env_file=None,
            groq_api_key=api_key,
        )


def test_missing_groq_api_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    with pytest.raises(ValidationError) as exc_info:
        Settings(_env_file=None)

    assert any(
        error["loc"] == ("groq_api_key",)
        and error["type"] == "missing"
        for error in exc_info.value.errors()
    )
