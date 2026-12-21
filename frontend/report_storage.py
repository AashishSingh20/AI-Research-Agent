
from pathlib import Path

import streamlit as st


REPORT_STORAGE_JS_PATH = Path(__file__).with_name(
    "report_storage.js"
)


report_storage_component = st.components.v2.component(
    name="research_agent_report_storage",
    js=REPORT_STORAGE_JS_PATH.read_text(encoding="utf-8"),
)


def render_report_storage(
    request: dict | None,
) -> dict | None:
    """Send a storage request and receive the browser response."""

    result = report_storage_component(
        key="research_report_storage",
        data=request if request is not None else {},
        on_response_change=lambda: None,
    )

    response = result.response

    if isinstance(response, dict):
        return response

    return None
