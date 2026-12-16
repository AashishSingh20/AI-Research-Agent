import logging

from research_agent.utils.logger import get_logger
from unittest.mock import patch
from research_agent.utils.logger import configure_logging

def test_get_logger_name():
    """Verify that the logger has the correct name."""

    logger = get_logger("research_agent.test")

    assert logger.name == "research_agent.test"


def test_get_logger_reuse():
    """Verify that the same name returns the same logger."""

    first_logger = get_logger("research_agent.test")
    second_logger = get_logger("research_agent.test")

    assert first_logger is second_logger


def test_info_logging(caplog):
    """Verify that INFO messages are captured."""

    logger = get_logger("research_agent.test")

    with caplog.at_level(logging.INFO):
        logger.info("Research started")

    assert "Research started" in caplog.text


def test_warning_logging(caplog):
    """Verify that WARNING messages are captured."""

    logger = get_logger("research_agent.test")

    with caplog.at_level(logging.WARNING):
        logger.warning("Search budget exhausted")

    assert "Search budget exhausted" in caplog.text


def test_error_logging(caplog):
    """Verify that ERROR messages are captured."""

    logger = get_logger("research_agent.test")

    with caplog.at_level(logging.ERROR):
        logger.error("Research failed")

    assert "Research failed" in caplog.text


def test_debug_filtered_at_info_level(caplog):
    """Verify that DEBUG messages are hidden at INFO level."""

    logger = get_logger("research_agent.test")

    with caplog.at_level(logging.INFO):
        logger.debug("Debug message")
        logger.info("Info message")

    assert "Debug message" not in caplog.text
    assert "Info message" in caplog.text


def test_debug_logging(caplog):
    """Verify that DEBUG messages appear at DEBUG level."""

    logger = get_logger("research_agent.test")

    with caplog.at_level(logging.DEBUG):
        logger.debug("Debug message")

    assert "Debug message" in caplog.text

def test_configure_logging_default_level():
    """Verify that the default logging level is INFO."""

    with patch("research_agent.utils.logger.logging.basicConfig") as mock_config:

        configure_logging()

        mock_config.assert_called_once()

        assert mock_config.call_args.kwargs["level"] == "INFO"


def test_configure_logging_custom_level():
    """Verify that lowercase logging levels are converted to uppercase."""

    with patch("research_agent.utils.logger.logging.basicConfig") as mock_config:

        configure_logging("debug")

        assert mock_config.call_args.kwargs["level"] == "DEBUG"


def test_configure_logging_format():
    """Verify the logging format and timestamp format."""

    with patch("research_agent.utils.logger.logging.basicConfig") as mock_config:

        configure_logging()

        arguments = mock_config.call_args.kwargs

        assert arguments["format"] == (
            "%(asctime)s | "
            "%(levelname)-8s | "
            "%(name)s | "
            "%(message)s"
        )

        assert arguments["datefmt"] == "%Y-%m-%d %H:%M:%S"