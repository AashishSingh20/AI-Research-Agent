import json
import sys

from benchmarks import runner

def test_load_benchmark_dataset():
    cases = runner.load_benchmark_dataset()

    assert len(cases) == 6
    assert cases[0]["benchmark_id"] == "BM-01"
    assert cases[-1]["benchmark_id"] == "BM-06"


def test_save_benchmark_results(tmp_path, monkeypatch):
    # Use a temporary directory instead of the real results directory.
    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path)

    results = [
        {
            "benchmark_id": "BM-01",
            "status": "success",
        }
    ]

    file_path = runner.save_benchmark_results(results)

    assert file_path.exists()
    assert file_path.suffix == ".json"

    saved_results = json.loads(
        file_path.read_text(encoding="utf-8")
    )

    assert saved_results == results


def test_benchmark_restores_search_budget(monkeypatch):
    settings = runner.get_settings()
    original_budget = settings.max_search_calls

    case = {
        "benchmark_id": "BM-TEST",
        "category": "incomplete_research",
        "question": "What is RAG?",
        "settings_overrides": {
            "max_search_calls": 1,
        },
        "expected_behavior": {
            "research_complete": False,
        },
    }

    def fake_execute_research(state):
        # Verify the restricted budget during execution.
        assert settings.max_search_calls == 1

        state["termination_reason"] = "search_budget_exhausted"
        state["search_call_count"] = 1

        return state

    monkeypatch.setattr(
        runner,
        "execute_research",
        fake_execute_research,
    )

    result = runner.run_benchmark_case(case)

    assert result["metrics"]["search_call_count"] == 1
    assert result["metrics"]["search_budget_used_percent"] == 100.0

    # Verify that the original budget was restored.
    assert settings.max_search_calls == original_budget


def test_controlled_benchmark_execution(monkeypatch):
    cases = runner.load_benchmark_dataset()

    case = next(
        case for case in cases
        if case["benchmark_id"] == "BM-06"
    )

    def fake_planner(state):
        return {}

    def fake_evaluator(state):
        assert len(state["evidence"]) == 2
        assert state["search_call_count"] == 0

        return {}

    def fake_reporter(state):
        return {
            "final_report": "Controlled benchmark report."
        }

    def forbidden_live_execution(state):
        raise AssertionError("Live research must not execute.")

    monkeypatch.setattr(runner, "planner_node", fake_planner)
    monkeypatch.setattr(runner, "evaluator_node", fake_evaluator)
    monkeypatch.setattr(runner, "reporter_node", fake_reporter)

    monkeypatch.setattr(
        runner,
        "execute_research",
        forbidden_live_execution,
    )

    result = runner.run_benchmark_case(case)

    assert result["execution_mode"] == "controlled"
    assert result["metrics"]["search_call_count"] == 0
    assert result["metrics"]["evidence_count"] == 2

    assert (
        result["metrics"]["termination_reason"]
        == "controlled_evidence_exhausted"
    )


def test_benchmark_stops_after_interruption(
    monkeypatch,
    tmp_path,
):
    executed_cases = []

    def fake_run_benchmark_case(case):
        executed_cases.append(case["benchmark_id"])

        return {
            "benchmark_id": case["benchmark_id"],
            "metrics": {
                "termination_reason": "user_interrupted",
            },
        }

    monkeypatch.setattr(
        runner,
        "run_benchmark_case",
        fake_run_benchmark_case,
    )

    monkeypatch.setattr(
        runner,
        "RESULTS_DIR",
        tmp_path,
    )

    monkeypatch.setattr(sys, "argv", ["runner.py"])

    runner.main()

    # No subsequent benchmark should execute.
    assert executed_cases == ["BM-01"]

    # Verify that collected results were saved.
    saved_files = list(tmp_path.glob("benchmark_*.json"))

    assert len(saved_files) == 1

    results = json.loads(
        saved_files[0].read_text(encoding="utf-8")
    )

    assert len(results) == 1
    assert results[0]["benchmark_id"] == "BM-01"
    assert (
        results[0]["metrics"]["termination_reason"]
        == "user_interrupted"
    )
