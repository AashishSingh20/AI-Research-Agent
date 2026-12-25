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

def test_default_log_level(monkeypatch):
    # Remove any environment variable overriding the default.
    monkeypatch.delenv("LOG_LEVEL", raising=False)

    settings = Settings(
        _env_file=None,
        groq_api_key="test-api-key",
    )

    assert settings.log_level == "INFO"


@pytest.mark.parametrize(
    "level",
    ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
)
def test_valid_log_level(level):
    settings = Settings(
        _env_file=None,
        groq_api_key="test-api-key",
        log_level=level,
    )

    assert settings.log_level == level


@pytest.mark.parametrize(
    "level",
    ["INVALID", "", "debug"],
)
def test_invalid_log_level(level):
    with pytest.raises(ValidationError) as exc_info:
        Settings(
            _env_file=None,
            groq_api_key="test-api-key",
            log_level=level,
        )

    assert any(
        error["loc"] == ("log_level",)
        for error in exc_info.value.errors()
    )

@pytest.mark.parametrize(
    "field, value",
    [
        ("max_retries", -1),
        ("max_retries", 6),
        ("retry_base_delay", 0),
        ("retry_max_delay", 0),
        ("retry_jitter", -1),
    ],
)
def test_invalid_retry_settings(field, value):
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            groq_api_key="test-api-key",
            **{field: value},
        )

@pytest.mark.parametrize(
    "base_delay, max_delay",
    [
        (1.0, 60.0),
        (5.0, 30.0),
        (5.0, 5.0),
    ],
)
def test_valid_retry_delay_configuration(base_delay, max_delay):
    settings = Settings(
        _env_file=None,
        groq_api_key="test-api-key",
        retry_base_delay=base_delay,
        retry_max_delay=max_delay,
    )

    assert settings.retry_base_delay == base_delay
    assert settings.retry_max_delay == max_delay

def test_invalid_retry_delay_configuration():
    with pytest.raises(
        ValidationError,
        match="retry_base_delay must not exceed retry_max_delay",
    ):
        Settings(
            _env_file=None,
            groq_api_key="test-api-key",
            retry_base_delay=10.0,
            retry_max_delay=2.0,
        )

def test_default_retry_settings(monkeypatch):
    # Remove environment variables that could override defaults.
    monkeypatch.delenv("MAX_RETRIES", raising=False)
    monkeypatch.delenv("RETRY_BASE_DELAY", raising=False)
    monkeypatch.delenv("RETRY_MAX_DELAY", raising=False)
    monkeypatch.delenv("RETRY_JITTER", raising=False)

    settings = Settings(
        _env_file=None,
        groq_api_key="test-api-key",
    )

    assert settings.max_retries == 2
    assert settings.retry_base_delay == 1.0
    assert settings.retry_max_delay == 60.0
    assert settings.retry_jitter == 1.0

def test_default_execution_budget_settings(monkeypatch):
    """Verify default execution budget settings."""

    # Remove environment variables that could override defaults.
    for variable in [
        "LLM_TIMEOUT",
        "MAX_LLM_CALLS",
        "MAX_ITERATIONS",
        "MAX_EXECUTION_TIME",
        "REPORT_TIME_RESERVE",
        "REPORT_LLM_RESERVE",
    ]:
        monkeypatch.delenv(variable, raising=False)

    settings = Settings(
        _env_file=None,
        groq_api_key="test-api-key",
    )

    assert settings.llm_timeout == 30.0
    assert settings.max_llm_calls == 20
    assert settings.max_iterations == 3
    assert settings.max_execution_time == 300
    assert settings.report_time_reserve == 30
    assert settings.report_llm_reserve == 1


@pytest.mark.parametrize(
    "field, value",
    [
        ("llm_timeout", 0),
        ("llm_timeout", -1),
        ("llm_timeout", float("inf")),
        ("llm_timeout", float("-inf")),
        ("llm_timeout", float("nan")),
        ("max_llm_calls", 0),
        ("max_iterations", 0),
        ("max_execution_time", 0),
        ("report_time_reserve", -1),
        ("report_llm_reserve", -1),
    ],
)
def test_invalid_execution_budget_settings(field, value):
    """Verify invalid execution budget values are rejected."""

    with pytest.raises(ValidationError) as exc_info:
        Settings(
            _env_file=None,
            groq_api_key="test-api-key",
            **{field: value},
        )

    assert any(
        error["loc"] == (field,)
        for error in exc_info.value.errors()
    )


@pytest.mark.parametrize("reserve", [300, 301])
def test_invalid_report_time_reserve(reserve):
    """Reserved time must be less than total execution time."""

    with pytest.raises(
        ValidationError,
        match="report_time_reserve must be less than max_execution_time",
    ):
        Settings(
            _env_file=None,
            groq_api_key="test-api-key",
            max_execution_time=300,
            report_time_reserve=reserve,
            max_llm_calls=20,
            report_llm_reserve=1,
        )


@pytest.mark.parametrize("reserve", [20, 21])
def test_invalid_report_llm_reserve(reserve):
    """Reserved calls must be less than total LLM calls."""

    with pytest.raises(
        ValidationError,
        match="report_llm_reserve must be less than max_llm_calls",
    ):
        Settings(
            _env_file=None,
            groq_api_key="test-api-key",
            max_execution_time=300,
            report_time_reserve=30,
            max_llm_calls=20,
            report_llm_reserve=reserve,
        )


@pytest.mark.parametrize(
    "time_reserve, llm_reserve",
    [
        (0, 0),
        (30, 1),
        (60, 2),
        (299, 19),
    ],
)
def test_valid_execution_budget_configuration(
    time_reserve, llm_reserve
):
    """Verify valid custom budget configurations are accepted."""

    settings = Settings(
        _env_file=None,
        groq_api_key="test-api-key",
        llm_timeout=15.0,
        max_execution_time=300,
        max_llm_calls=20,
        report_time_reserve=time_reserve,
        report_llm_reserve=llm_reserve,
    )

    assert settings.llm_timeout == 15.0
    assert settings.report_time_reserve == time_reserve
    assert settings.report_llm_reserve == llm_reserve


def test_default_context_settings(monkeypatch):
    """Verify default evidence context limits."""

    # Remove environment variables that could override defaults.
    monkeypatch.delenv(
        "MAX_EVIDENCE_CONTENT_LENGTH",
        raising=False,
    )

    monkeypatch.delenv(
        "MAX_EVIDENCE_CONTEXT_CHARS",
        raising=False,
    )

    settings = Settings(
        _env_file=None,
        groq_api_key="test-api-key",
    )

    assert settings.max_evidence_content_length == 800
    assert settings.max_evidence_context_chars == 12000


def test_custom_context_settings():
    """Verify that custom context limits are accepted."""

    settings = Settings(
        _env_file=None,
        groq_api_key="test-api-key",
        max_evidence_content_length=400,
        max_evidence_context_chars=12000,
    )

    assert settings.max_evidence_content_length == 400
    assert settings.max_evidence_context_chars == 12000


@pytest.mark.parametrize(
    "field, value",
    [
        ("max_evidence_content_length", 0),
        ("max_evidence_content_length", -1),
        ("max_evidence_context_chars", 1),
        ("max_evidence_context_chars", 0),
        ("max_evidence_context_chars", -1),
    ],
)
def test_invalid_context_settings(field, value):
    """Verify that invalid context limits are rejected."""

    with pytest.raises(ValidationError) as exc_info:
        Settings(
            _env_file=None,
            groq_api_key="test-api-key",
            **{field: value},
        )

    # Verify that validation failed for the expected field.
    assert any(
        error["loc"] == (field,)
        for error in exc_info.value.errors()
    )


def test_minimum_context_settings():
    """Verify that minimum valid context limits are accepted."""

    settings = Settings(
        _env_file=None,
        groq_api_key="test-api-key",
        max_evidence_content_length=1,
        max_evidence_context_chars=2,
    )

    assert settings.max_evidence_content_length == 1
    assert settings.max_evidence_context_chars == 2

def test_default_application_usage_limits():
    """Verify default application-wide usage limits."""

    settings = Settings(
        _env_file=None,
        groq_api_key="test-api-key",
    )

    assert settings.max_daily_research_runs == 10
    assert settings.research_cooldown_seconds == 60


@pytest.mark.parametrize("value", [0, -1])
def test_invalid_daily_research_limit(value):
    """Reject zero or negative daily research limits."""

    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            groq_api_key="test-api-key",
            max_daily_research_runs=value,
        )


def test_invalid_research_cooldown():
    """Reject negative research cooldown values."""

    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            groq_api_key="test-api-key",
            research_cooldown_seconds=-1,
        )


def test_custom_application_usage_limits():
    """Verify that administrators can override usage limits."""

    settings = Settings(
        _env_file=None,
        groq_api_key="test-api-key",
        max_daily_research_runs=5,
        research_cooldown_seconds=120,
    )

    assert settings.max_daily_research_runs == 5
    assert settings.research_cooldown_seconds == 120


def test_research_cooldown_can_be_disabled():
    """Verify that zero is a valid cooldown value."""

    settings = Settings(
        _env_file=None,
        groq_api_key="test-api-key",
        research_cooldown_seconds=0,
    )

    assert settings.research_cooldown_seconds == 0