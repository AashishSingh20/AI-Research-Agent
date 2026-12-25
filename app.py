from pathlib import Path
from html import escape
from datetime import datetime, timezone, timedelta

import streamlit as st
from pydantic import ValidationError

from research_agent.config import get_settings
from research_agent.state import initialize_state
from research_agent.execution import execute_research
from research_agent.utils.metrics import calculate_execution_metrics
from research_agent.utils.logger import configure_logging, get_logger
from research_agent.nodes.reporter import is_research_complete
from frontend.storage import render_browser_storage

from uuid import uuid4
from time import monotonic

from frontend.report_storage import render_report_storage
from frontend.execution_guard import get_execution_lock
from frontend.usage_limiter import get_usage_limiter

from frontend.serialization import (
    serialize_research_result,
    deserialize_research_result,
)

# Define the project root directory.
PROJECT_ROOT = Path(__file__).resolve().parent

# Predefined research questions for the example cards.
EXAMPLE_PROMPTS = {
    "Edge AI": {
        "icon": ":material/memory:",
        "description": (
            "Latest advances in edge AI for IoT "
            "and real-world applications."
        ),
        "question": (
            "What are the latest advances in edge AI "
            "for IoT and their real-world applications?"
        ),
    },
    "Sustainability": {
        "icon": ":material/eco:",
        "description": (
            "Impact of AI on environmental "
            "sustainability and energy use."
        ),
        "question": (
            "How does artificial intelligence impact "
            "environmental sustainability and energy consumption?"
        ),
    },
    "AI Safety": {
        "icon": ":material/shield:",
        "description": (
            "Current approaches and challenges "
            "in AI safety and alignment."
        ),
        "question": (
            "What are the current approaches and major "
            "challenges in AI safety and alignment?"
        ),
    },
    "Healthcare": {
        "icon": ":material/monitor_heart:",
        "description": (
            "Applications of AI agents in "
            "healthcare research and practice."
        ),
        "question": (
            "How are AI agents being used in healthcare "
            "research and clinical practice?"
        ),
    },
}


# Core capabilities supported by the research backend.
FEATURE_HIGHLIGHTS = [
    (
        ":material/search:",
        "Web Research",
        "Collects and assesses evidence",
    ),
    (
        ":material/layers:",
        "Iterative Analysis",
        "Identifies and fills information gaps",
    ),
    (
        ":material/description:",
        "Structured Reports",
        "Organized findings with citations",
    ),
    (
        ":material/verified_user:",
        "Research Controls",
        "Bounded and traceable execution",
    ),
]

REPORT_STORAGE_TIMEOUT = 10.0

def configure_page() -> None:
    """Configure the Streamlit application."""

    st.set_page_config(
        page_title="Deep Research Agent",
        page_icon="🔬",
        layout="wide",
        initial_sidebar_state="expanded",
    )


def load_styles() -> None:
    """Load the custom CSS stylesheet."""

    css_path = PROJECT_ROOT / "assets" / "styles.css"

    st.html(css_path)



def initialize_session_state() -> None:
    """Initialize persistent frontend session variables."""

    # Map supported URL values to workspace pages.
    valid_pages = {
        "research": "Research",
        "reports": "Reports",
        "examples": "Examples",
        "settings": "Settings",
        "about": "About",
    }

    # Read the requested page from the browser URL.
    requested_page = st.query_params.get(
        "page", "research"
    ).lower()

    # Fall back to Research for invalid page values.
    initial_page = valid_pages.get(
        requested_page, "Research"
    )


    defaults = {
        "research_question": "",
        "research_result": None,
        "research_metrics": None,
        "is_research_running": False,
        "pending_research_question": None,
        "research_error": None,
        "active_page": initial_page,
        "browser_storage_initialized": False,
        "report_storage_initialized": False,
        "report_storage_request": None,
        "report_storage_error": None,
        "saved_reports": [],
        "active_report_id": None,
        "report_storage_request_started_at": None,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_system_status() -> None:
    """Display configuration and research execution status."""

    st.html(
        """
        <div class="section-label">
            System Status
        </div>
        """
    )

    # Check whether the required configuration is available.
    try:
        settings = get_settings()

        tavily_configured = (
            settings.tavily_api_key is not None
            and bool(
                settings.tavily_api_key.get_secret_value().strip()
            )
        )

        if tavily_configured:
            st.success("API configuration available")
        else:
            st.warning("Tavily configuration required")

    except ValidationError:
        st.error("Invalid application configuration")

    # Display the current execution state.
    if st.session_state["is_research_running"]:
        st.info("Research running")

    elif st.session_state["research_error"] is not None:
        st.error("Last research attempt failed")

    else:
        st.caption("Research engine idle")

    st.caption(
        "Configuration status does not verify API connectivity."
    )


def render_navigation() -> None:
    """Display the workspace navigation controls."""

    st.html(
        """
        <div class="section-label">
            Workspace
        </div>
        """
    )

    pages = [
        "Research",
        "Reports",
        "Examples",
        "Settings",
        "About",
    ]

    page_icons = {
        "Research": ":material/search:",
        "Reports": ":material/description:",
        "Examples": ":material/dashboard:",
        "Settings": ":material/settings:",
        "About": ":material/info:",
    }

    st.radio(
        "Workspace navigation",
        options=pages,
        key="active_page",
        format_func=lambda page: (
            f"{page_icons[page]}  {page}"
        ),
        label_visibility="collapsed",
        disabled=st.session_state["is_research_running"],
    )

def render_sidebar_usage() -> None:
    """Display resource usage from the latest stored execution."""

    st.html(
        """
        <div class="section-label">
            Latest Execution Usage
        </div>
        """
    )

    metrics = st.session_state["research_metrics"]

    if metrics is None:
        st.caption("No research execution recorded yet.")
        return

    render_budget_progress(
        "Search budget",
        metrics.search_budget_used_percent,
    )

    render_budget_progress(
        "LLM budget",
        metrics.llm_budget_used_percent,
    )

    render_budget_progress(
        "Iteration budget",
        metrics.iteration_budget_used_percent,
    )

    render_budget_progress(
        "Time budget",
        metrics.time_budget_used_percent,
    )

def render_sidebar() -> None:
    """Display the professional research workspace sidebar."""

    with st.sidebar:

        st.html(
            """
            <div class="sidebar-brand">
                <div class="sidebar-logo">⚗</div>

                <div>
                    <div class="sidebar-brand-name">
                        Deep Research Agent
                    </div>

                    <div class="sidebar-brand-description">
                        Autonomous Research Intelligence
                    </div>
                </div>
            </div>

            <div class="sidebar-divider"></div>

            """
        )

        render_navigation()

        st.html(
            '<div class="sidebar-divider"></div>'
        )

        render_system_status()

        st.html(
            '<div class="sidebar-divider"></div>'
        )

        render_sidebar_usage()

        st.html(
            '<div class="sidebar-divider"></div>'
        )

        st.link_button(
            "View source code",
            "https://github.com/AashishSingh20/AI-Research-Agent",
            icon=":material/code:",
            width="stretch",
        )



def render_header() -> None:
    """Display the research workspace hero section."""

    st.html(
        """
        <div class="hero-section">

            <div class="hero-title">
                Research beyond
                <span class="hero-accent">answers.</span>
            </div>

            <div class="hero-description">
                Explore complex questions with autonomous AI research,
                intelligent evidence collection, iterative evaluation,
                and structured reports backed by sources.
            </div>

        </div>
        """
    )



def render_research_input() -> str | None:
    """Display the research input and validate submission."""

    with st.container(
        border=True,
        key="research_input_panel",
    ):

        st.markdown(
            "#### :material/chat_bubble_outline: "
            "Enter your research question"
        )

        question = st.text_area(
            "Research question",
            placeholder=(
                "e.g., What are the latest advances "
                "in edge AI for IoT and their "
                "real-world applications?"
            ),
            height=120,
            max_chars=1000,
            key="research_question",
            label_visibility="collapsed",
        )

        left, right = st.columns([3, 2])

        with left:
            st.caption(
                "Autonomous, evidence-based research"
            )

        with right:
            storage_busy = (
                st.session_state["report_storage_request"]
                is not None
            )

            submitted = st.button(
                "Start Research",
                icon=":material/play_arrow:",
                key="start_research",
                type="primary",
                width="stretch",
                disabled=(
                    st.session_state["is_research_running"]
                    or storage_busy
                ),
            )

            if storage_busy:
                st.caption("Synchronizing saved research reports...")


        if submitted:

            question = question.strip()

            if not question:
                st.warning(
                    "Please enter a research question."
                )
                return None

            return question

    return None


def render_example_prompts() -> None:
    """Display clickable example research prompts."""

    st.markdown(
        "#### :material/auto_awesome: Example Research Prompts"
    )

    columns = st.columns(4)

    for column, (topic, example) in zip(
        columns,
        EXAMPLE_PROMPTS.items(),
    ):

        with column:
            with st.container(border=True):

                st.button(
                    topic,
                    icon=example["icon"],
                    key=f"example_{topic.replace(' ', '_')}",
                    width="stretch",
                    on_click=select_example,
                    args=(example["question"],),
                )

                st.caption(example["description"])



def select_example(question: str) -> None:
    """Populate the research input and open the research page."""

    st.session_state["research_question"] = question
    st.session_state["active_page"] = "Research"


def render_feature_highlights() -> None:
    """Display the core research agent capabilities."""

    with st.container(key="feature_highlights"):
        columns = st.columns(4, gap="medium")

        for column, feature in zip(columns, FEATURE_HIGHLIGHTS):
            icon, title, description = feature

            with column:
                st.markdown(
                    f"{icon} **{title}**  \n"
                    f":small[:gray[{description}]]"
                )

def run_research(question: str) -> None:
    """Execute scheduled research and preserve its results."""

    logger = get_logger(__name__)
    execution_lock = None
    lock_acquired = False
    usage_limiter = None
    usage_reserved = False

    # Clear errors from previous executions.
    st.session_state["research_error"] = None

    try:
        # Validate application configuration.
        try:
            settings = get_settings()

        except ValidationError:
            st.session_state["research_error"] = (
                "Missing or invalid application configuration."
            )
            return

        # Validate the required search API key.
        if (
            settings.tavily_api_key is None
            or not settings.tavily_api_key.get_secret_value().strip()
        ):
            st.session_state["research_error"] = (
                "Tavily API key is missing. "
                "Please contact the application administrator."
            )
            return

        # Configure logging.
        configure_logging(settings.log_level)

        # Prevent simultaneous research across sessions.
        execution_lock = get_execution_lock()
        lock_acquired = execution_lock.acquire(blocking=False)

        if not lock_acquired:
            st.session_state["research_error"] = (
                "Another research execution is currently running. "
                "Please try again later."
            )
            return

        # Enforce application-wide research usage limits.
        usage_limiter = get_usage_limiter()

        usage_error = usage_limiter.try_reserve(
            max_daily_runs=settings.max_daily_research_runs,
            cooldown_seconds=settings.research_cooldown_seconds,
        )

        if usage_error is not None:
            st.session_state["research_error"] = usage_error
            return

        usage_reserved = True

        # Streamlit reports are persisted through browser storage.
        state = initialize_state(
            question,
            persist_report=False,
        )

        # Execute the existing research workflow.
        with st.spinner(
            "Researching, collecting evidence, and generating your report...",
            show_time=True,
        ):
            result = execute_research(state)


        metrics = calculate_execution_metrics(result)
        
        st.session_state["research_result"] = result
        st.session_state["research_metrics"] = metrics
        
        st.session_state["active_report_id"] = None
        
        if result["final_report"].strip():
        
            try:
                record = serialize_research_result(
                    result,
                    metrics,
                )
        
                queued = queue_report_storage_request(
                    "save",
                    record=record,
                )
        
                if not queued:
                    st.session_state["report_storage_error"] = (
                        "Report could not be saved because another "
                        "storage operation is pending."
                    )
        
            except Exception as exc:
            
                logger.warning(
                    "Report serialization failed. Error type: %s",
                    type(exc).__name__,
                )
        
                st.session_state["report_storage_error"] = (
                    "Research completed, but the report could not "
                    "be prepared for browser storage."
                )


    except Exception as exc:
        logger.error(
            "Frontend research execution failed. Error type: %s",
            type(exc).__name__,
        )

        st.session_state["research_error"] = (
            "An unexpected error occurred during research. "
            "Please check the application logs and try again."
        )

    finally:
        try:
            # Start cooldown only for accepted research executions.
            if usage_reserved and usage_limiter is not None:
                usage_limiter.mark_completed()

        finally:
            # Release the shared lock only if acquired by this execution.
            if lock_acquired and execution_lock is not None:
                execution_lock.release()

            # Always reset the execution flag.
            st.session_state["is_research_running"] = False


def render_research_status(result: dict) -> None:
    """Display research completion and report generation statuses."""

    # Display research completion status.
    if is_research_complete(result):
        st.success(
            "Research complete — evidence sufficiency criteria satisfied."
        )

    else:
        st.warning(
            "Research incomplete — some research requirements "
            "could not be satisfied."
        )

    # Display report generation status.
    if not result["final_report"]:
        st.error("No research report was generated.")

    elif result["structured_report"] is None:
        st.warning(
            "Fallback report — a structured report could not "
            "be generated. Available research evidence is preserved."
        )

    else:
        st.success("Structured research report generated.")

    # Display the reason research stopped.
    termination_reason = result["termination_reason"]

    if termination_reason:
        readable_reason = termination_reason.replace("_", " ").capitalize()

        st.caption(f"Termination reason: {readable_reason}")


def render_report_download(result: dict) -> None:
    """Allow users to download the generated Markdown report."""

    report = result["final_report"]

    if not report:
        return

    st.download_button(
        label="Download Report",
        data=report,
        file_name="research_report.md",
        mime="text/markdown",
        icon=":material/download:",
        key="download_research_report",
        on_click="ignore",
    )


def render_evidence(result: dict) -> None:
    """Display collected evidence and source quality information."""

    evidence_items = result["evidence"]

    # Identify evidence supplied to the report generator.
    report_source_ids = {
        evidence.source_id
        for evidence in result["report_evidence"]
    }

    # Identify sources explicitly cited in report findings.
    structured_report = result["structured_report"]

    cited_source_ids = set()

    if structured_report is not None:
        cited_source_ids = {
            source_id
            for finding in structured_report.findings
            for source_id in finding.source_ids
        }


    st.markdown("### Collected Evidence")

    st.caption(
        f"{len(evidence_items)} sources collected during research."
    )

    if not evidence_items:
        st.info("No research evidence was collected.")
        return

    for index, evidence in enumerate(evidence_items, start=1):

        with st.expander(
            f"{index}. {evidence.title}",
            expanded=False,
        ):     

            if structured_report is not None:
            
                if evidence.source_id in cited_source_ids:
                    st.caption("Cited in final report findings")

                elif evidence.source_id in report_source_ids:
                    st.caption("Included in report context but not cited")

                else:
                    st.caption("Not included in report generation context")


            st.caption("Source URL")
            st.write(str(evidence.url))

            st.caption("Source domain")
            st.text(evidence.source_domain or "Unknown")

            st.caption("Source type")
            st.text(
                evidence.source_type.replace("_", " ").title()
            )

            # Display source quality scores.
            left, right = st.columns(2)

            with left:
                st.metric(
                    "Estimated relevance",
                    (
                        f"{evidence.relevance_score:.0%}"
                        if evidence.relevance_score is not None
                        else "N/A"
                    ),
                )

            with right:
                st.metric(
                    "Estimated credibility",
                    (
                        f"{evidence.credibility_score:.0%}"
                        if evidence.credibility_score is not None
                        else "N/A"
                    ),
                )

            st.caption(
                "Scores are estimated indicators, "
                "not independently verified factual accuracy."
            )

            st.caption("Search query")
            st.write(evidence.search_query)

            st.caption("Collected content")
            st.text(evidence.content)


def render_budget_progress(
    label: str,
    usage_percent: float,
) -> None:
    """Display resource budget utilization safely."""

    # Keep the progress bar within Streamlit's valid range.
    progress_value = min(
        max(usage_percent / 100, 0.0),
        1.0,
    )

    st.progress(
        progress_value,
        text=f"{label}: {usage_percent:.1f}% used",
    )

    if usage_percent > 100:
        st.warning(
            f"{label} exceeded its configured budget."
        )

def render_execution_metrics() -> None:
    """Display metrics from the latest research execution."""

    metrics = st.session_state["research_metrics"]

    if metrics is None:
        return

    st.markdown("### Execution Overview")

    st.caption("Statistics from the latest stored research execution.")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Execution time",
            f"{metrics.duration_seconds:.2f}s",
        )

    with col2:
        st.metric(
            "Evidence collected",
            metrics.evidence_count,
        )

    with col3:
        st.metric(
            "Estimated coverage",
            (
                f"{metrics.coverage_score:.0%}"
                if metrics.coverage_score is not None
                else "N/A"
            ),
        )

    with col4:
        st.metric(
            "Research iterations",
            metrics.iteration_count,
        )

    
    col5, col6, col7, col8 = st.columns(4)

    with col5:
        st.metric(
            "Search calls",
            metrics.search_call_count,
        )

    with col6:
        st.metric(
            "LLM calls",
            metrics.llm_call_count,
        )

    with col7:
        st.metric(
            "Completed tasks",
            f"{metrics.completed_tasks}/{metrics.total_tasks}",
        )

    with col8:
        st.metric(
            "Recorded errors",
            metrics.error_count,
        )


def render_resource_budgets() -> None:
    """Display resource consumption for the stored execution."""

    metrics = st.session_state["research_metrics"]

    if metrics is None:
        return

    st.markdown("### Resource Utilization")

    st.caption(
        "Percentage of configured resource budgets consumed."
    )

    left, right = st.columns(2)

    with left:
        render_budget_progress(
            "Search budget",
            metrics.search_budget_used_percent,
        )

        render_budget_progress(
            "LLM budget",
            metrics.llm_budget_used_percent,
        )

    with right:
        render_budget_progress(
            "Iteration budget",
            metrics.iteration_budget_used_percent,
        )

        render_budget_progress(
            "Execution time budget",
            metrics.time_budget_used_percent,
        )

def render_research_result() -> None:
    """Display the stored research report and collected evidence."""

    result = st.session_state["research_result"]

    if result is None:
        return

    st.divider()

    # Display the heading and download button.
    left, right = st.columns([3, 1])

    with left:
        st.markdown("## Research Report")

    with right:
        render_report_download(result)

    # Display the original research question.
    st.caption("Research question")
    st.write(result["question"])

    # Identify a previous result after a failed execution.
    if st.session_state["research_error"] is not None:
        st.info(
            "The result below is from a previous research execution. "
            "The latest research attempt failed."
        )

    # Display research and report generation statuses.
    render_research_status(result)
    render_execution_metrics()
    render_resource_budgets()

    st.divider()

    # Create separate report and evidence tabs.
    report_tab, evidence_tab = st.tabs([
        "Research Report",
        f"Collected Evidence ({len(result['evidence'])})",
    ])

    with report_tab:
        if result["final_report"]:
            st.markdown(result["final_report"])

    with evidence_tab:
        render_evidence(result)



def render_research_page() -> None:
    """Display and manage the research workspace."""

    render_header()

    question = render_research_input()

    # Schedule a new research execution.
    if (
        question is not None
        and not st.session_state["is_research_running"]
    ):
        st.session_state["pending_research_question"] = question
        st.session_state["is_research_running"] = True

        st.rerun()

    # Execute the scheduled research question.
    pending_question = st.session_state["pending_research_question"]

    if pending_question is not None:
        st.session_state["pending_research_question"] = None

        run_research(pending_question)

        st.rerun()

    # Display persistent execution errors.
    if st.session_state["research_error"] is not None:
        st.error(st.session_state["research_error"])

    render_example_prompts()
    render_feature_highlights()
    render_research_result()


def select_saved_report(report_id: str) -> None:
    """Restore a selected report from research history."""

    for record in st.session_state["saved_reports"]:

        if record["report_id"] != report_id:
            continue

        try:
            result, metrics = deserialize_research_result(
                record
            )

        except (ValueError, TypeError, KeyError):

            st.session_state["report_storage_error"] = (
                "The selected report could not be restored."
            )

            return

        st.session_state["research_result"] = result
        st.session_state["research_metrics"] = metrics
        st.session_state["active_report_id"] = report_id

        st.session_state["research_error"] = None
        st.session_state["report_storage_error"] = None

        return

    st.session_state["report_storage_error"] = (
        "The selected report could not be found."
    )


def request_saved_report_deletion(
    report_id: str,
) -> None:
    """Request deletion of a saved browser report."""

    report_exists = any(
        record["report_id"] == report_id
        for record in st.session_state["saved_reports"]
    )

    if not report_exists:

        st.session_state["report_storage_error"] = (
            "The selected report could not be found."
        )

        return

    queued = queue_report_storage_request(
        "delete",
        report_id=report_id,
    )

    if not queued:

        st.session_state["report_storage_error"] = (
            "Cannot delete the report while another "
            "storage operation is pending."
        )


@st.dialog("Delete Research Report")
def confirm_report_deletion(report_id: str) -> None:
    """Ask the user to confirm report deletion."""

    record = next(
        (
            item
            for item in st.session_state["saved_reports"]
            if item["report_id"] == report_id
        ),
        None,
    )

    if record is None:

        st.error("The selected report could not be found.")

        if st.button("Close", key="close_delete_dialog"):
            st.rerun()

        return

    st.warning(
        "This will permanently remove the report "
        "from this browser's research history."
    )

    st.text(record["result"]["question"])

    st.caption(
        "Previously downloaded reports and server-saved "
        "Markdown files will not be deleted."
    )

    left, right = st.columns(2)

    with left:

        if st.button(
            "Cancel",
            key="cancel_report_deletion",
            width="stretch",
        ):
            st.rerun()

    with right:

        if st.button(
            "Delete Report",
            icon=":material/delete:",
            key="confirm_report_deletion",
            type="primary",
            width="stretch",
        ):

            request_saved_report_deletion(report_id)

            st.rerun()


def render_saved_report_card(record: dict) -> None:
    """Display a saved research report in the history list."""

    report_id = record["report_id"]

    result = record["result"]
    metrics = record["metrics"]

    ist_timezone = timezone(
        timedelta(hours=5, minutes=30)
    )
    
    created_at = datetime.fromisoformat(
        record["created_at"]
    ).astimezone(ist_timezone)
    
    formatted_date = created_at.strftime(
        "%d %b %Y, %I:%M %p IST"
    )
    
    coverage = metrics["coverage_score"]

    coverage_text = (
        f"{coverage:.0%}"
        if coverage is not None
        else "N/A"
    )

    is_active = (
        st.session_state["active_report_id"] == report_id
    )

    storage_busy = (
        st.session_state["report_storage_request"]
        is not None
    )

    with st.container(
        border=True,
        key=f"report_card_{report_id}",
    ):

        st.text(result["question"])

        st.caption(formatted_date)

        left, right = st.columns(2)

        with left:
            st.caption(
                f"Sources: {metrics['evidence_count']}"
            )

        with right:
            st.caption(
                f"Estimated coverage: {coverage_text}"
            )

        if is_active:
            st.caption(
                ":material/check_circle: Currently viewing"
            )


        view_column, delete_column = st.columns([3, 2])

        with view_column:
        
            st.button(
                "View Report",
                icon=":material/description:",
                key=f"view_report_{report_id}",
                width="stretch",
                disabled=is_active or storage_busy,
                on_click=select_saved_report,
                args=(report_id,),
            )

        with delete_column:
        
            if st.button(
                "Delete",
                icon=":material/delete:",
                key=f"delete_report_{report_id}",
                width="stretch",
                disabled=storage_busy,
            ):

                confirm_report_deletion(report_id)

def render_reports_page() -> None:
    """Display research history and the selected report."""

    st.title(":material/description: Research Reports")

    st.caption(
        "Browse previous research reports, supporting "
        "evidence, and execution statistics."
    )

    saved_reports = st.session_state["saved_reports"]
    result = st.session_state["research_result"]

    if not saved_reports and result is None:

        with st.container(
            border=True,
            key="reports_empty_state",
        ):

            st.markdown("### No research reports yet")

            st.write(
                "Start a research execution to generate "
                "your first evidence-backed report."
            )

            st.button(
                "Start Research",
                icon=":material/search:",
                key="reports_start_research",
                type="primary",
                on_click=lambda: st.session_state.update(
                    {"active_page": "Research"}
                ),
            )

        return

    if saved_reports:

        st.markdown("### Research History")

        st.caption(
            f"{len(saved_reports)} saved research report(s)"
        )

        columns = st.columns(2, gap="medium")

        for index, record in enumerate(saved_reports):

            with columns[index % 2]:
                render_saved_report_card(record)

    if result is not None:
        render_research_result()

    else:
        st.info(
            "Select a saved report to view its findings, "
            "evidence, and execution metrics."
        )


def render_examples_page() -> None:
    """Display available example research questions."""

    st.title(":material/dashboard: Research Examples")

    st.caption(
        "Explore example research questions across different "
        "domains and use them to start your own research."
    )

    columns = st.columns(2, gap="medium")

    for index, (topic, example) in enumerate(
        EXAMPLE_PROMPTS.items()
    ):
        with columns[index % 2]:
            with st.container(border=True):

                st.markdown(
                    f"### {example['icon']} {topic}"
                )

                st.caption(example["description"])

                st.write(example["question"])

                st.button(
                    "Use Example",
                    icon=":material/arrow_forward:",
                    key=f"examples_page_{index}",
                    width="stretch",
                    on_click=select_example,
                    args=(example["question"],),
                )


def render_settings_page() -> None:
    """Display the current research engine configuration."""

    st.title(":material/settings: Settings")

    st.caption(
        "View your research engine configuration, "
        "execution limits, and API configuration status."
    )

    try:
        settings = get_settings()

    except ValidationError:
        st.error(
            "Invalid application configuration. "
            "Please contact the application administrator."
        )
        return

    # Research engine configuration.
    with st.container(border=True):
        st.markdown("### :material/memory: Research Engine")

        st.table({
            "Configuration": [
                "LLM model",
                "LLM provider",
                "Search provider",
                "Orchestration",
                "LLM request timeout",
                "Search request timeout",
                "Logging level",
            ],
            "Value": [
                settings.groq_model,
                "Groq",
                "Tavily",
                "LangGraph",
                f"{settings.llm_timeout:g} seconds",
                f"{settings.search_timeout} seconds",
                settings.log_level,
            ],
        })

    # Research execution limits.
    with st.container(border=True):
        st.markdown("### :material/speed: Execution Limits")

        st.table({
            "Configuration": [
                "Maximum search calls",
                "Maximum LLM calls",
                "Maximum iterations",
                "Maximum execution time",
                "Results per search",
                "Report time reserve",
                "Report LLM reserve",
            ],
            "Value": [
                str(settings.max_search_calls),
                str(settings.max_llm_calls),
                str(settings.max_iterations),
                f"{settings.max_execution_time} seconds",
                str(settings.max_results_per_search),
                f"{settings.report_time_reserve} seconds",
                str(settings.report_llm_reserve),
            ],
        })

    # Evidence and retry configuration.
    with st.container(border=True):
        st.markdown(
            "### :material/tune: Evidence and Retry Configuration"
        )

        st.table({
            "Configuration": [
                "Maximum evidence content length",
                "Maximum evidence context",
                "Maximum retries",
                "Initial retry delay",
                "Maximum backoff delay",
                "Retry jitter",
            ],
            "Value": [
                f"{settings.max_evidence_content_length:,} characters",
                f"{settings.max_evidence_context_chars:,} characters",
                str(settings.max_retries),
                f"{settings.retry_base_delay:g} seconds",
                f"{settings.retry_max_delay:g} seconds",
                f"{settings.retry_jitter:g} seconds",
            ],
        })

    # API configuration status.
    with st.container(border=True):
        st.markdown("### :material/key: API Configuration")

        st.success("Groq API key configured")

        tavily_configured = (
            settings.tavily_api_key is not None
            and bool(
                settings.tavily_api_key.get_secret_value().strip()
            )
        )

        if tavily_configured:
            st.success("Tavily API key configured")
        else:
            st.warning("Tavily API key is missing")

        st.caption(
            "API credentials are never displayed. "
            "Configuration status does not verify API connectivity."
        )

    st.info(
        "Settings are read-only. Configuration is managed "
        "by the application administrator through environment "
        "variables or deployment secrets."
    )


def render_about_page() -> None:
    """Display project information and technical architecture."""

    st.title(":material/info: About")

    st.caption(
        "Learn about the Deep Research Agent and its architecture."
    )

    with st.container(border=True):
        st.markdown("### Deep Research Agent")

        st.write(
            "An autonomous, evidence-driven AI research system "
            "that investigates complex questions through research "
            "planning, web search, iterative evidence evaluation, "
            "and structured report generation."
        )

    with st.container(border=True):
        st.markdown("### :material/account_tree: Research Workflow")

        st.code(
            "Research Question\n"
            "       |\n"
            "Research Planner\n"
            "       |\n"
            "Web Search and Evidence Collection\n"
            "       |\n"
            "Evidence Evaluation\n"
            "       |\n"
            "Sufficient Evidence?\n"
            "  | No           | Yes\n"
            "Follow-up        Report Generation\n"
            "Research              |\n"
            "  |              Final Report\n"
            "  +--> Web Search",
            language="text",
        )

        st.caption(
            "Research may also terminate when configured "
            "execution limits are reached."
        )

    with st.container(border=True):
        st.markdown("### :material/verified: Core Capabilities")

        st.markdown(
            """
- Autonomous research planning
- Web search and evidence collection
- Iterative research and gap identification
- Source relevance and credibility estimation
- Citation validation and groundedness evaluation
- Structured and fallback report generation
- Execution budgets and failure recovery
- Automated testing and research benchmarking
            """
        )

    with st.container(border=True):
        st.markdown("### :material/code: Technology Stack")

        st.table({
            "Technology": [
                "Python",
                "LangGraph",
                "LangChain",
                "Groq",
                "Tavily",
                "Pydantic",
                "Streamlit",
                "pytest",
                "uv",
            ],
            "Purpose": [
                "Core programming language",
                "Stateful workflow orchestration",
                "LLM integration",
                "LLM inference",
                "Web search",
                "Data and configuration validation",
                "Interactive frontend",
                "Automated testing",
                "Dependency and environment management",
            ],
        })

    with st.container(border=True):
        st.markdown("### :material/person: Developer")

        st.markdown("**Aashish Singh**")

        st.caption("Agentic AI and Applied AI Engineering Project")

        st.link_button(
            "View GitHub Repository",
            "https://github.com/AashishSingh20/AI-Research-Agent",
            icon=":material/code:",
        )

    st.caption(
        "AI-generated research may contain inaccuracies. "
        "Important findings should be independently verified."
    )


def restore_saved_reports(records: list) -> None:
    """Validate saved reports and restore the latest result."""

    valid_records = []
    invalid_count = 0

    latest_result = None
    latest_metrics = None

    for record in records:

        if not isinstance(record, dict):
            invalid_count += 1
            continue

        try:
            result, metrics = deserialize_research_result(
                record
            )

        except (ValueError, TypeError, KeyError):
            invalid_count += 1
            continue

        valid_records.append(record)

        if latest_result is None:
            latest_result = result
            latest_metrics = metrics

    st.session_state["saved_reports"] = valid_records

    if (
        latest_result is not None
        and st.session_state["research_result"] is None
    ):
        st.session_state["research_result"] = latest_result

        st.session_state["research_metrics"] = latest_metrics

        st.session_state["active_report_id"] = (
            valid_records[0]["report_id"]
        )

    if invalid_count > 0:
        st.session_state["report_storage_error"] = (
            f"{invalid_count} invalid saved report(s) "
            "could not be restored."
        )



def queue_report_storage_request(
    action: str,
    **payload,
) -> bool:
    """Queue a browser report storage operation."""

    if action not in {"save", "load", "delete"}:
        raise ValueError("Unsupported report storage action.")

    if st.session_state["report_storage_request"] is not None:
        return False

    st.session_state["report_storage_error"] = None

    st.session_state["report_storage_request"] = {
        **payload,
        "action": action,
        "request_id": str(uuid4()),
    }

    st.session_state[
        "report_storage_request_started_at"
    ] = monotonic()

    return True


def handle_report_storage_response(
    response: dict,
) -> bool:
    """Process the response for the pending storage request."""

    request = st.session_state["report_storage_request"]

    if request is None:
        return False

    if response.get("request_id") != request["request_id"]:
        return False

    if response.get("action") != request["action"]:
        return False

    action = request["action"]

    st.session_state["report_storage_request"] = None

    if response.get("success") is not True:

        st.session_state["report_storage_error"] = (
            "Browser report storage operation failed."
        )

        if action == "load":
            st.session_state["report_storage_initialized"] = True

        return True

    if action == "load":

        records = response.get("result")

        if isinstance(records, list):
            restore_saved_reports(records)

        else:
            st.session_state["report_storage_error"] = (
                "Invalid browser storage response."
            )

        st.session_state["report_storage_initialized"] = True

    elif action == "save":

        record = request["record"]
        report_id = record["report_id"]

        if response.get("result") != report_id:
            st.session_state["report_storage_error"] = (
                "Invalid report save response."
            )
            return True

        existing_records = [
            item
            for item in st.session_state["saved_reports"]
            if item["report_id"] != report_id
        ]

        st.session_state["saved_reports"] = [
            record,
            *existing_records,
        ]

        st.session_state["active_report_id"] = report_id

    elif action == "delete":

        report_id = request["report_id"]

        if response.get("result") != report_id:
            st.session_state["report_storage_error"] = (
                "Invalid report deletion response."
            )
            return True

        st.session_state["saved_reports"] = [
            record
            for record in st.session_state["saved_reports"]
            if record["report_id"] != report_id
        ]

        if st.session_state["active_report_id"] == report_id:

            st.session_state["active_report_id"] = None
            st.session_state["research_result"] = None
            st.session_state["research_metrics"] = None

    return True

def synchronize_browser_storage() -> None:
    """Restore or save the research question."""

    initialized = st.session_state[
        "browser_storage_initialized"
    ]

    restored_question = render_browser_storage(
        question=st.session_state["research_question"],
        restore=not initialized,
    )

    if not initialized and restored_question is not None:

        # Do not overwrite a question already entered
        # or selected during initialization.
        if not st.session_state["research_question"]:
            st.session_state["research_question"] = (
                restored_question[:1000]
            )

        st.session_state["browser_storage_initialized"] = True

        st.rerun()


def check_report_storage_timeout() -> bool:
    """Recover from an unresponsive browser storage request."""

    request = st.session_state["report_storage_request"]

    started_at = st.session_state[
        "report_storage_request_started_at"
    ]

    if request is None or started_at is None:
        return False

    elapsed = monotonic() - started_at

    if elapsed < REPORT_STORAGE_TIMEOUT:
        return False

    action = request["action"]

    st.session_state["report_storage_request"] = None

    st.session_state[
        "report_storage_request_started_at"
    ] = None

    st.session_state["report_storage_error"] = (
        f"Browser report storage {action} operation timed out. "
        "Its final status could not be confirmed."
    )

    if action == "load":
        st.session_state[
            "report_storage_initialized"
        ] = True

    return True



def synchronize_report_storage() -> None:
    """Synchronize browser report storage with session state."""

    initialized = st.session_state[
        "report_storage_initialized"
    ]

    pending_request = st.session_state[
        "report_storage_request"
    ]

    if not initialized and pending_request is None:
        queue_report_storage_request("load")

    response = render_report_storage(
        request=st.session_state["report_storage_request"]
    )

    if response is not None:

        handled = handle_report_storage_response(
            response
        )

        if handled:
            st.rerun()

    if st.session_state["report_storage_request"] is not None:
        monitor_report_storage_timeout()


@st.fragment(run_every=1.0)
def monitor_report_storage_timeout() -> None:
    """Periodically check pending browser storage requests."""

    if check_report_storage_timeout():
        st.rerun(scope="app")


def render_report_storage_status() -> None:
    """Display browser storage warnings and report status."""

    error = st.session_state["report_storage_error"]

    if error is not None:
        st.warning(
            error,
            icon=":material/warning:",
        )

    result = st.session_state["research_result"]

    if result is None or not result["final_report"].strip():
        return

    if st.session_state["active_report_id"] is not None:

        st.caption(
            ":material/check_circle: "
            "Report available in browser storage."
        )

    elif st.session_state["report_storage_request"] is not None:

        st.caption(
            ":material/sync: "
            "Synchronizing report with browser storage..."
        )

    else:

        st.caption(
            ":material/info: "
            "Report available in the current session. "
            "Browser persistence is not confirmed."
        )


def main() -> None:
    """Run the Streamlit frontend."""

    configure_page()
    load_styles()
    initialize_session_state()
    synchronize_browser_storage()
    synchronize_report_storage()

    # Preserve the research question across page navigation.
    st.session_state["research_question"] = (
        st.session_state["research_question"]
    )

    render_sidebar()

    active_page = st.session_state["active_page"]

    if active_page in {"Research", "Reports"}:
        render_report_storage_status()

    # Synchronize the browser URL with the selected page.
    page_parameter = active_page.lower()

    if st.query_params.get("page") != page_parameter:
        st.query_params["page"] = page_parameter

    if active_page == "Research":
        render_research_page()

    elif active_page == "Reports":
        render_reports_page()

    elif active_page == "Examples":
        render_examples_page()

    elif active_page == "Settings":
        render_settings_page()

    elif active_page == "About":
        render_about_page()

    else:
        st.error("Unknown workspace page.")

if __name__ == "__main__":
    main()
