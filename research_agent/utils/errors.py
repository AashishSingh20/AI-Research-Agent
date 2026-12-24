from enum import Enum
import groq
import tavily.errors as tavily_errors
import requests

from pydantic import ValidationError
from langchain_core.exceptions import OutputParserException

class ErrorCategory(str, Enum):
    """Supported categories of research agent errors."""

    RATE_LIMIT = "rate_limit"
    TIMEOUT = "timeout"
    CONNECTION = "connection"
    SERVER_ERROR = "server_error"
    AUTHENTICATION = "authentication"
    PERMISSION = "permission"
    INVALID_REQUEST = "invalid_request"
    USAGE_LIMIT = "usage_limit"
    VALIDATION = "validation"
    OUTPUT_PARSING = "output_parsing"
    UNKNOWN = "unknown"

def classify_error(error: Exception) -> ErrorCategory:
    """Classify an exception into a supported error category."""

    # Check timeout before connection errors.
    if isinstance(
        error,
        (
            TimeoutError,
            groq.APITimeoutError,
            tavily_errors.TimeoutError,
            requests.exceptions.Timeout,
        ),
    ):
        return ErrorCategory.TIMEOUT

    # Handle connection failures across different providers.
    if isinstance(
        error,
        (
            ConnectionError,
            groq.APIConnectionError,
            requests.exceptions.ConnectionError,
        ),
    ):
        return ErrorCategory.CONNECTION

    # Handle malformed structured LLM responses.
    if isinstance(error, OutputParserException):
        return ErrorCategory.OUTPUT_PARSING

    # Handle structured data validation failures.
    if isinstance(
        error,
        (ValidationError, groq.APIResponseValidationError),
    ):
        return ErrorCategory.VALIDATION

    # Handle Tavily-specific exceptions.
    if isinstance(
        error,
        (tavily_errors.InvalidAPIKeyError, tavily_errors.MissingAPIKeyError),
    ):
        return ErrorCategory.AUTHENTICATION

    if isinstance(error, tavily_errors.ForbiddenError):
        return ErrorCategory.PERMISSION

    if isinstance(error, tavily_errors.BadRequestError):
        return ErrorCategory.INVALID_REQUEST

    if isinstance(error, tavily_errors.UsageLimitExceededError):
        return ErrorCategory.USAGE_LIMIT

    # Identify errors using HTTP status codes.
    status_code = getattr(error, "status_code", None)

    # Some HTTP libraries store the status code inside the response.
    if status_code is None:
        response = getattr(error, "response", None)

        if response is not None:
            status_code = getattr(response, "status_code", None)

    if status_code == 429:
        return ErrorCategory.RATE_LIMIT

    if status_code == 401:
        return ErrorCategory.AUTHENTICATION

    if status_code == 403:
        return ErrorCategory.PERMISSION

    # Handle Groq structured-output generation failures.
    if status_code == 400 and isinstance(error, groq.BadRequestError):
        body = getattr(error, "body", None)

        if isinstance(body, dict):
            error_details = body.get("error")

            if isinstance(error_details, dict):
                provider_code = error_details.get("code")
            else:
                provider_code = body.get("code")

            if provider_code == "json_validate_failed":
                return ErrorCategory.OUTPUT_PARSING

    # Other invalid requests remain non-retryable.
    if status_code in (400, 404, 422):
        return ErrorCategory.INVALID_REQUEST

    if status_code == 408:
        return ErrorCategory.TIMEOUT

    if status_code in (500, 502, 503, 504):
        return ErrorCategory.SERVER_ERROR

    return ErrorCategory.UNKNOWN

def is_retryable_category(category: ErrorCategory) -> bool:
    """Determine whether an error category allows retrying."""

    return category in {
        ErrorCategory.RATE_LIMIT,
        ErrorCategory.TIMEOUT,
        ErrorCategory.CONNECTION,
        ErrorCategory.SERVER_ERROR,
        ErrorCategory.OUTPUT_PARSING,
    }
