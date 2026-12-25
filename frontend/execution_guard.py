from threading import Lock

import streamlit as st


@st.cache_resource
def get_execution_lock() -> Lock:
    """Return a shared lock for research execution."""

    return Lock()