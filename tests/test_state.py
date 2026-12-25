
from time import monotonic

import pytest

from research_agent.state import initialize_state, ResearchState


def test_initialize_state_defaults():
    state = initialize_state("What is Agentic AI?")

    assert state.keys() == ResearchState.__required_keys__
    assert state["question"] == "What is Agentic AI?"
    assert state["research_tasks"] == []
    assert state["evidence"] == []
    assert state["evaluation"] is None

    assert state["iteration_count"] == 0
    assert state["search_call_count"] == 0
    assert state["llm_call_count"] == 0

    assert state["errors"] == []
    assert state["termination_reason"] is None
    assert state["final_report"] == ""
    assert state["report_path"] is None
    assert state["persist_report"] is True


@pytest.mark.parametrize("question", ["", " ", "   "])
def test_initialize_state_empty_question(question):
    with pytest.raises(ValueError, match="Research question cannot be empty"):
        initialize_state(question)


def test_initialize_state_strips_whitespace():
    state = initialize_state("  What is RAG?  ")

    assert state["question"] == "What is RAG?"


def test_initialize_state_isolation():
    state1 = initialize_state("Question 1")
    state2 = initialize_state("Question 2")

    assert state1["research_tasks"] is not state2["research_tasks"]
    assert state1["evidence"] is not state2["evidence"]
    assert state1["errors"] is not state2["errors"]

    state1["errors"].append("Sample error")

    assert state2["errors"] == []


def test_initialize_state_start_time():
    before = monotonic()

    state = initialize_state("What is RAG?")

    after = monotonic()

    assert before <= state["start_time"] <= after

@pytest.mark.parametrize("persist_report", [True, False])
def test_initialize_state_report_persistence(persist_report):
    """Verify that report persistence can be configured per execution."""

    state = initialize_state(
        "What is Agentic AI?",
        persist_report=persist_report,
    )

    assert state["persist_report"] is persist_report