import argparse
import json
from pathlib import Path
from uuid import uuid4

from research_agent.state import initialize_state
from research_agent.execution import execute_research
from research_agent.utils.metrics import calculate_execution_metrics
from research_agent.config import get_settings
from research_agent.utils.logger import configure_logging

from research_agent.models import Evidence, TaskStatus
from research_agent.nodes.planner import planner_node
from research_agent.nodes.evaluator import evaluator_node
from research_agent.nodes.reporter import reporter_node
from research_agent.state import ResearchState
from research_agent.nodes.reporter import is_research_complete

from research_agent.utils.groundedness import (
    assess_groundedness,
    calculate_groundedness,
    GroundednessValidationError,
)

# Locate the benchmark directory.
BENCHMARK_DIR = Path(__file__).resolve().parent

# Locate the benchmark dataset.
DATASET_PATH = BENCHMARK_DIR / "dataset.json"
RESULTS_DIR = BENCHMARK_DIR / "results"

def load_benchmark_dataset() -> list[dict]:
    """Load benchmark cases from the JSON dataset."""

    with DATASET_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def execute_controlled_case(case: dict) -> ResearchState:
    """Evaluate supplied evidence without performing web searches."""

    state = initialize_state(case["question"])

    # Generate research objectives using the existing planner.
    state.update(planner_node(state))

    # Stop if planning failed.
    if state["termination_reason"] is not None:
        state.update(reporter_node(state))
        return state

    # Inject the supplied synthetic evidence.
    state["evidence"] = [
        Evidence(
            **source,
            search_query=case["question"],
        )
        for source in case["controlled_evidence"]
    ]

    # Mark tasks as completed because evidence collection is simulated.
    state["research_tasks"] = [
        task.model_copy(
            update={"status": TaskStatus.COMPLETED}
        )
        for task in state["research_tasks"]
    ]

    state["iteration_count"] = 1

    # Evaluate the controlled evidence.
    state.update(evaluator_node(state))

    # Stop after evaluating the supplied evidence.
    if state["termination_reason"] is None:
        state["termination_reason"] = "controlled_evidence_exhausted"

    # Generate the final report.
    state.update(reporter_node(state))

    return state


def evaluate_report_groundedness(state: ResearchState) -> dict:
    """Measure whether report findings are supported by evidence."""

    report = state["structured_report"]
    evidence = state["report_evidence"]

    if report is None:
        return {
            "score": None,
            "status": "skipped",
            "reason": "No structured report available.",
        }

    try:
        assessment = assess_groundedness(report, evidence)

        score = calculate_groundedness(report, assessment)

        return {
            "score": score,
            "status": "success",
            "assessments": assessment.model_dump(mode="json"),
        }

    except GroundednessValidationError as exc:
        return {
            "score": None,
            "status": "failed",
            "reason": type(exc).__name__,
            "details": str(exc),
        }

    except Exception as exc:
        return {
            "score": None,
            "status": "failed",
            "reason": type(exc).__name__,
        }


def run_benchmark_case(case: dict) -> dict:
    """Execute a benchmark case and collect performance metrics."""

    settings = get_settings()

    # Preserve the original search budget.
    original_search_budget = settings.max_search_calls

    overrides = case.get("settings_overrides", {})

    try:
        # Apply the benchmark-specific search budget.
        if "max_search_calls" in overrides:
            settings.max_search_calls = overrides["max_search_calls"]

        if "controlled_evidence" in case:
            final_state = execute_controlled_case(case)
        else:
            state = initialize_state(case["question"])
            final_state = execute_research(state)

        metrics = calculate_execution_metrics(final_state)
        groundedness = evaluate_report_groundedness(final_state)

        expected = case["expected_behavior"]

        actual = {
            "research_complete": is_research_complete(final_state),
            "termination_reason": final_state["termination_reason"],
        }

        behavior_checks = {
            "research_complete_matches": (
                actual["research_complete"]
                == expected["research_complete"]
            ),
        }

        if "expected_termination_reason" in expected:
            behavior_checks["termination_reason_matches"] = (
                actual["termination_reason"]
                == expected["expected_termination_reason"]
            )


        return {
            "benchmark_id": case["benchmark_id"],
            "category": case["category"],
            "question": case["question"],
            "execution_mode": (
                "controlled"
                if "controlled_evidence" in case
                else "live"
            ),
            "metrics": metrics.model_dump(mode="json"),
            "groundedness": groundedness,
            "expected_behavior": expected,
            "actual_behavior": actual,
            "behavior_checks": behavior_checks,
            "report_path": final_state["report_path"],
        }

    finally:
        # Restore the original budget even if execution fails.
        settings.max_search_calls = original_search_budget


def save_benchmark_results(results: list[dict]) -> Path:
    """Save benchmark results to a unique JSON file."""

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    file_path = RESULTS_DIR / f"benchmark_{uuid4().hex}.json"

    with file_path.open("w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            indent=2,
            ensure_ascii=False,
        )

    return file_path



def main() -> None:
    """Execute benchmark cases and preserve collected results."""

    configure_logging(get_settings().log_level)

    parser = argparse.ArgumentParser(
        description="Run research agent benchmarks."
    )

    parser.add_argument(
        "--case",
        choices=[
            case["benchmark_id"]
            for case in load_benchmark_dataset()
        ],
        help="Run only the specified benchmark case.",
    )

    args = parser.parse_args()

    cases = load_benchmark_dataset()

    if args.case is not None:
        cases = [
            case for case in cases
            if case["benchmark_id"] == args.case
        ]

    results = []

    try:
        for case in cases:
            print(f"\nRunning benchmark: {case['benchmark_id']}")

            try:
                result = run_benchmark_case(case)
                results.append(result)

                if (
                    result["metrics"]["termination_reason"]
                    == "user_interrupted"
                ):
                    print("Benchmark interrupted by user.")
                    break

                print("Benchmark execution finished.")

            except Exception as exc:
                results.append({
                    "benchmark_id": case["benchmark_id"],
                    "status": "failed",
                    "error": type(exc).__name__,
                })

                print(f"Benchmark failed: {type(exc).__name__}")

    except KeyboardInterrupt:
        print("\nBenchmark interrupted by user.")

    finally:
        if results:
            file_path = save_benchmark_results(results)
            print(f"\nBenchmark results saved to: {file_path}")
        else:
            print("No benchmark results to save.")

if __name__ == "__main__":
    main()
