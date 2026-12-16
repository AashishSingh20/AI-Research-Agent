from unittest.mock import patch

from main import main
from research_agent.state import initialize_state
import pytest

from pydantic import ValidationError
from research_agent.config import Settings

def test_cli_execution_summary(capsys):
    """Verify that the CLI displays execution metrics correctly."""

    state = initialize_state("What is RAG?")

    # Simulate a completed research execution.
    state["start_time"] = 1000.0
    state["iteration_count"] = 1
    state["llm_call_count"] = 3
    state["search_call_count"] = 5
    state["termination_reason"] = "evidence_sufficient"
    state["final_report"] = "# Research Report"
    state["report_path"] = "reports/test_report.md"

    with (
        patch(
            "builtins.input",
            return_value="What is RAG?",
        ),
        patch(
            "main.execute_research",
            return_value=state,
        ) as mock_execute,
        patch(
            "main.get_settings"
        ) as mock_settings,
        patch(
            "research_agent.utils.metrics.get_settings"
        ) as mock_metrics_settings,
        patch(
            "research_agent.utils.metrics.monotonic",
            return_value=1045.0,
        ),
        patch("main.configure_logging"),
    ):

        # Configure predictable settings.
        settings = mock_settings.return_value

        settings.log_level = "INFO"
        settings.max_execution_time = 300
        settings.max_iterations = 3
        settings.max_llm_calls = 20
        settings.max_search_calls = 15

        # Use the same settings for metrics calculation.
        mock_metrics_settings.return_value = settings

        # Run the actual CLI function.
        main()

    # Capture everything printed to the terminal.
    output = capsys.readouterr().out

    # Verify research execution was requested.
    mock_execute.assert_called_once()

    # Verify report display.
    assert "RESEARCH REPORT" in output
    assert "# Research Report" in output

    # Verify execution metrics.
    assert "EXECUTION SUMMARY" in output
    assert "Execution duration: 45.00s" in output
    assert "Evidence collected: 0" in output
    assert "Estimated coverage: N/A" in output

    # Verify budget utilization.
    assert "Execution time: 45.00/300s (15.0%)" in output
    assert "Research iterations: 1/3 (33.3%)" in output
    assert "Search calls: 5/15 (33.3%)" in output
    assert "LLM calls: 3/20 (15.0%)" in output

    # Verify execution outcome.
    assert "Termination reason: evidence_sufficient" in output
    assert "Report generated: Yes" in output
    assert "Report saved: Yes" in output
    assert "Report path: reports/test_report.md" in output
    assert "Error count: 0" in output
    assert "Errors: None" in output


@pytest.mark.parametrize("question", ["", "   ", "\n", "\t"])
def test_cli_empty_question(question, capsys):
    """Verify that empty questions prevent research execution."""

    with (
        patch(
            "builtins.input",
            return_value=question,
        ),
        patch("main.get_settings") as mock_settings,
        patch("main.execute_research") as mock_execute,
        patch("main.configure_logging") as mock_logging,
    ):
        # Execute the actual CLI function.
        main()

        # Empty input must not trigger configuration loading.
        mock_settings.assert_not_called()

        # Logging and research execution must not start.
        mock_logging.assert_not_called()
        mock_execute.assert_not_called()

    # Capture the terminal output.
    output = capsys.readouterr().out

    # Verify that a helpful validation message is displayed.
    assert "Research question cannot be empty." in output

    # Verify that research did not start.
    assert "Research started" not in output


def test_cli_invalid_configuration(capsys):
    """Verify that invalid settings prevent research execution."""

    # Generate a real Pydantic validation error.
    with pytest.raises(ValidationError) as exc_info:
        Settings(
            _env_file=None,
            groq_api_key="",
        )

    with (
        patch(
            "builtins.input",
            return_value="What is RAG?",
        ),
        patch(
            "main.get_settings",
            side_effect=exc_info.value,
        ),
        patch("main.execute_research") as mock_execute,
        patch("main.configure_logging") as mock_logging,
    ):
        # Execute the CLI with invalid configuration.
        main()

        # Verify that research and logging do not start.
        mock_execute.assert_not_called()
        mock_logging.assert_not_called()

    # Capture terminal output.
    captured = capsys.readouterr()

    # Verify that a helpful error message is displayed.
    assert (
        "Configuration error: Missing or invalid settings."
        in captured.out
    )

    assert "Please check your .env file and API keys." in captured.out

    # Verify that no traceback or raw validation details appear.
    assert "Traceback" not in captured.out
    assert "GROQ_API_KEY must not be empty" not in captured.out
    assert captured.err == ""


def test_cli_failed_execution(capsys):
    """Verify that failed research displays useful information."""

    state = initialize_state("What is RAG?")

    # Simulate a failed research execution.
    state["start_time"] = 1000.0
    state["termination_reason"] = "graph_execution_failed"
    state["errors"] = ["Graph execution failed: RuntimeError"]
    state["final_report"] = "# Partial Research Report"
    state["report_path"] = None

    with (
        patch("builtins.input", return_value="What is RAG?"),
        patch("main.execute_research", return_value=state),
        patch("main.get_settings") as mock_settings,
        patch(
            "research_agent.utils.metrics.get_settings"
        ) as mock_metrics_settings,
        patch(
            "research_agent.utils.metrics.monotonic",
            return_value=1010.0,
        ),
        patch("main.configure_logging"),
    ):
        # Configure predictable execution limits.
        settings = mock_settings.return_value

        settings.log_level = "INFO"
        settings.max_execution_time = 300
        settings.max_iterations = 3
        settings.max_llm_calls = 20
        settings.max_search_calls = 15

        mock_metrics_settings.return_value = settings

        # Run the CLI with the simulated failed execution.
        main()

    # Capture the terminal output.
    output = capsys.readouterr().out

    # Verify that the partial report is displayed.
    assert "# Partial Research Report" in output

    # Verify failure information.
    assert "Termination reason: graph_execution_failed" in output
    assert "Execution duration: 10.00s" in output
    assert "Estimated coverage: N/A" in output

    # Verify report generation and storage status.
    assert "Report generated: Yes" in output
    assert "Report saved: No" in output
    assert "Report path: N/A" in output

    # Verify that the execution error is displayed.
    assert "Error count: 1" in output
    assert "Graph execution failed: RuntimeError" in output
