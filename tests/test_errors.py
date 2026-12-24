import pytest
import groq
import httpx
import tavily.errors as tavily_errors
import requests

import groq
import httpx
import pytest

from research_agent.utils.errors import (
    ErrorCategory,
    classify_error,
    is_retryable_category,
)

from pydantic import BaseModel, ValidationError
from langchain_core.exceptions import OutputParserException

from research_agent.utils.errors import (
    ErrorCategory,
    classify_error,
    is_retryable_category,
)


# Test built-in Python exceptions.
@pytest.mark.parametrize(
    "error, expected",
    [
        (TimeoutError(), ErrorCategory.TIMEOUT),
        (ConnectionError(), ErrorCategory.CONNECTION),
        (RuntimeError(), ErrorCategory.UNKNOWN),
        (ValueError(), ErrorCategory.UNKNOWN),
    ],
)
def test_builtin_errors(error, expected):
    assert classify_error(error) == expected


# Test Groq exceptions and inheritance handling.
def test_groq_timeout():
    request = httpx.Request("POST", "https://example.com")
    error = groq.APITimeoutError(request=request)

    assert classify_error(error) == ErrorCategory.TIMEOUT


def test_groq_connection_error():
    request = httpx.Request("POST", "https://example.com")
    error = groq.APIConnectionError(request=request)

    assert classify_error(error) == ErrorCategory.CONNECTION


# Test Tavily-specific exceptions.
@pytest.mark.parametrize(
    "error_class, expected",
    [
        (tavily_errors.TimeoutError, ErrorCategory.TIMEOUT),
        (
            tavily_errors.InvalidAPIKeyError,
            ErrorCategory.AUTHENTICATION,
        ),
        (
            tavily_errors.MissingAPIKeyError,
            ErrorCategory.AUTHENTICATION,
        ),
        (tavily_errors.ForbiddenError, ErrorCategory.PERMISSION),
        (tavily_errors.BadRequestError, ErrorCategory.INVALID_REQUEST),
        (
            tavily_errors.UsageLimitExceededError,
            ErrorCategory.USAGE_LIMIT,
        ),
    ],
)
def test_tavily_errors(error_class, expected):
    # MissingAPIKeyError does not accept a message argument.
    if error_class is tavily_errors.MissingAPIKeyError:
        error = error_class()
    else:
        error = error_class("Simulated API error")

    assert classify_error(error) == expected


# Simulate an exception containing an HTTP status code.
class MockAPIError(Exception):
    def __init__(self, status_code: int):
        super().__init__("Simulated API error")
        self.status_code = status_code


# Test HTTP status code classification.
@pytest.mark.parametrize(
    "status_code, expected",
    [
        (429, ErrorCategory.RATE_LIMIT),
        (401, ErrorCategory.AUTHENTICATION),
        (403, ErrorCategory.PERMISSION),
        (400, ErrorCategory.INVALID_REQUEST),
        (404, ErrorCategory.INVALID_REQUEST),
        (422, ErrorCategory.INVALID_REQUEST),
        (408, ErrorCategory.TIMEOUT),
        (500, ErrorCategory.SERVER_ERROR),
        (502, ErrorCategory.SERVER_ERROR),
        (503, ErrorCategory.SERVER_ERROR),
        (504, ErrorCategory.SERVER_ERROR),
        (418, ErrorCategory.UNKNOWN),
    ],
)
def test_http_status_codes(status_code, expected):
    error = MockAPIError(status_code)

    assert classify_error(error) == expected


# Test Pydantic validation errors.
def test_validation_error():
    class ExampleModel(BaseModel):
        count: int

    with pytest.raises(ValidationError) as exc_info:
        ExampleModel(count="invalid")

    assert classify_error(exc_info.value) == ErrorCategory.VALIDATION

def test_output_parser_error():
    """Verify classification of malformed LLM responses."""

    error = OutputParserException("Missing required fields")

    assert classify_error(error) == ErrorCategory.OUTPUT_PARSING

# Test categories that allow retries.
@pytest.mark.parametrize(
    "category",
    [
        ErrorCategory.RATE_LIMIT,
        ErrorCategory.TIMEOUT,
        ErrorCategory.CONNECTION,
        ErrorCategory.SERVER_ERROR,
        ErrorCategory.OUTPUT_PARSING,
    ],
)
def test_retryable_categories(category):
    assert is_retryable_category(category) is True


# Test categories that do not allow retries.
@pytest.mark.parametrize(
    "category",
    [
        ErrorCategory.AUTHENTICATION,
        ErrorCategory.PERMISSION,
        ErrorCategory.INVALID_REQUEST,
        ErrorCategory.USAGE_LIMIT,
        ErrorCategory.VALIDATION,
        ErrorCategory.UNKNOWN,
    ],
)
def test_non_retryable_categories(category):
    assert is_retryable_category(category) is False

def test_requests_timeout():
    """Verify classification of requests timeout errors."""

    error = requests.exceptions.Timeout("Request timed out")

    assert classify_error(error) == ErrorCategory.TIMEOUT


def test_requests_connection_error():
    """Verify classification of requests connection errors."""

    error = requests.exceptions.ConnectionError(
        "Connection failed"
    )

    assert classify_error(error) == ErrorCategory.CONNECTION


@pytest.mark.parametrize(
    "status_code, expected_category",
    [
        (400, ErrorCategory.INVALID_REQUEST),
        (401, ErrorCategory.AUTHENTICATION),
        (403, ErrorCategory.PERMISSION),
        (404, ErrorCategory.INVALID_REQUEST),
        (408, ErrorCategory.TIMEOUT),
        (429, ErrorCategory.RATE_LIMIT),
        (500, ErrorCategory.SERVER_ERROR),
        (502, ErrorCategory.SERVER_ERROR),
        (503, ErrorCategory.SERVER_ERROR),
        (504, ErrorCategory.SERVER_ERROR),
    ],
)
def test_requests_http_error(status_code, expected_category):
    """Verify HTTP status extraction from response objects."""

    # Create a simulated HTTP response.
    response = requests.Response()
    response.status_code = status_code

    # Attach the response to an HTTP exception.
    error = requests.exceptions.HTTPError(
        response=response
    )

    assert classify_error(error) == expected_category


def test_requests_http_error_without_response():
    """Verify safe handling of missing HTTP responses."""

    error = requests.exceptions.HTTPError(
        "Unknown HTTP error"
    )

    assert classify_error(error) == ErrorCategory.UNKNOWN

@pytest.mark.parametrize(
    "body, expected_category, expected_retryable",
    [
        (
            {"error": {"code": "json_validate_failed"}},
            ErrorCategory.OUTPUT_PARSING,
            True,
        ),
        (
            {"code": "json_validate_failed"},
            ErrorCategory.OUTPUT_PARSING,
            True,
        ),
        (
            {"error": {"code": "invalid_request_error"}},
            ErrorCategory.INVALID_REQUEST,
            False,
        ),
        (
            {"error": {"code": "invalid_api_parameter"}},
            ErrorCategory.INVALID_REQUEST,
            False,
        ),
        (
            {"error": {"message": "Bad request"}},
            ErrorCategory.INVALID_REQUEST,
            False,
        ),
        (
            {"error": "Invalid structure"},
            ErrorCategory.INVALID_REQUEST,
            False,
        ),
        (
            {"error": {"code": 123}},
            ErrorCategory.INVALID_REQUEST,
            False,
        ),
        (
            "Non-JSON response",
            ErrorCategory.INVALID_REQUEST,
            False,
        ),
        (
            None,
            ErrorCategory.INVALID_REQUEST,
            False,
        ),
        (
            {},
            ErrorCategory.INVALID_REQUEST,
            False,
        ),
    ],
)
def test_groq_bad_request_classification(
    body,
    expected_category,
    expected_retryable,
):
    """Only known Groq JSON validation failures allow retries."""

    request = httpx.Request(
        "POST",
        "https://api.groq.com/openai/v1/chat/completions",
    )

    response = httpx.Response(
        status_code=400,
        request=request,
    )

    error = groq.BadRequestError(
        "Simulated bad request",
        response=response,
        body=body,
    )

    category = classify_error(error)

    assert category == expected_category
    assert is_retryable_category(category) is expected_retryable
