from datetime import date, datetime, timezone
from math import ceil
from time import monotonic

import streamlit as st

class UsageLimiter:
    """Manage application-wide research usage restrictions."""

    def __init__(self) -> None:
        """Initialize daily usage and cooldown state."""

        self._current_date: date = datetime.now(timezone.utc).date()
        self._daily_run_count: int = 0
        self._last_completed_at: float | None = None

    def _reset_daily_usage_if_needed(self) -> None:
        """Reset daily usage when the UTC calendar date changes."""

        current_date = datetime.now(timezone.utc).date()

        if current_date != self._current_date:
            self._current_date = current_date
            self._daily_run_count = 0

    def try_reserve(
        self,
        max_daily_runs: int,
        cooldown_seconds: int,
    ) -> str | None:
        """Reserve a research execution if usage limits permit."""

        self._reset_daily_usage_if_needed()

        # Check the daily research limit.
        if self._daily_run_count >= max_daily_runs:
            return (
                "The daily research limit has been reached. "
                "Please try again after 00:00 UTC."
            )

        # Check the cooldown period.
        if self._last_completed_at is not None:
            elapsed_seconds = monotonic() - self._last_completed_at

            remaining_seconds = cooldown_seconds - elapsed_seconds

            if remaining_seconds > 0:
                return (
                    "The application is in a research cooldown period. "
                    f"Please try again in {ceil(remaining_seconds)} seconds."
                )

        # Reserve an execution only after all checks pass.
        self._daily_run_count += 1

        return None

    def mark_completed(self) -> None:
        """Record completion time and start the research cooldown."""

        self._last_completed_at = monotonic()


@st.cache_resource
def get_usage_limiter() -> UsageLimiter:
    """Return a shared application-wide usage limiter."""

    return UsageLimiter()