from pathlib import Path

import streamlit as st


STORAGE_JS_PATH = Path(__file__).with_name("storage.js")


browser_storage = st.components.v2.component(
    name="research_agent_browser_storage",
    js=STORAGE_JS_PATH.read_text(encoding="utf-8"),
)


def render_browser_storage(
    question: str,
    restore: bool,
) -> str | None:
    """Communicate with browser storage."""

    if restore:
        data = {
            "action": "restore",
        }
    else:
        data = {
            "action": "save",
            "question": question,
        }

    result = browser_storage(
        key="research_browser_storage",
        data=data,
        on_restored_question_change=lambda: None,
    )

    restored_question = result.restored_question

    if restore and isinstance(restored_question, str):
        return restored_question

    return None
