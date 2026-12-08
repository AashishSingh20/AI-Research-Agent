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

def test_default_search_settings(monkeypatch):
    # Remove environment variables that could override defaults.
    monkeypatch.delenv("MAX_SEARCH_CALLS", raising=False)
    monkeypatch.delenv("MAX_RESULTS_PER_SEARCH", raising=False)
    monkeypatch.delenv("SEARCH_TIMEOUT", raising=False)

    # Create settings without providing search values.
    settings = Settings(
        _env_file=None,
        groq_api_key="test-api-key",
    )

    # Verify the original default values.
    assert settings.max_search_calls == 15
    assert settings.max_results_per_search == 5
    assert settings.search_timeout == 30


# Run the same test with different invalid settings.
@pytest.mark.parametrize(
    "field, value",
    [
        ("max_search_calls", 0),
        ("max_search_calls", -5),
        ("max_results_per_search", 0),
        ("max_results_per_search", 21),
        ("search_timeout", 0),
        ("search_timeout", -10),
    ],
)
def test_invalid_search_settings(field, value):
    # Expect Pydantic to reject the invalid value.
    with pytest.raises(ValidationError) as exc_info:
        Settings(
            _env_file=None,
            groq_api_key="test-api-key",
            **{field: value},
        )

    # Confirm that the error belongs to the tested field.
    assert any(
        error["loc"] == (field,)
        for error in exc_info.value.errors()
    )


def test_custom_search_settings():
    # Create settings with valid custom values.
    settings = Settings(
        _env_file=None,
        groq_api_key="test-api-key",
        max_search_calls=10,
        max_results_per_search=3,
        search_timeout=20,
    )

    # Verify that custom values are accepted.
    assert settings.max_search_calls == 10
    assert settings.max_results_per_search == 3
    assert settings.search_timeout == 20