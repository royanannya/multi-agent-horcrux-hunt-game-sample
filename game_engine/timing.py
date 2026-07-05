"""Timing utility functions for Horcrux Hunt.

Pure functions for computing and formatting game timing data.
"""

from __future__ import annotations

from datetime import datetime, timezone

from game_engine.models import GameState


def compute_total_game_time(state: GameState) -> float:
    """Compute total elapsed game time in seconds, rounded to 1 decimal.

    - If the game is in progress (game_result is None): returns
      (current UTC time - created_at) in seconds.
    - If the game has ended (game_result is not None): returns
      (updated_at - created_at) in seconds.
    - Returns 0.0 on malformed or missing timestamps.
    - Result is always >= 0.0, rounded to 1 decimal place.
    """
    try:
        created_at = _parse_iso_timestamp(state.created_at)
        if created_at is None:
            return 0.0

        if state.game_result is None:
            # Game in progress: compute from created_at to now
            now = datetime.now(timezone.utc)
            elapsed = (now - created_at).total_seconds()
        else:
            # Game ended: compute from created_at to updated_at
            updated_at = _parse_iso_timestamp(state.updated_at)
            if updated_at is None:
                return 0.0
            elapsed = (updated_at - created_at).total_seconds()

        # Clamp to >= 0.0 and round to 1 decimal place
        return round(max(0.0, elapsed), 1)
    except Exception:
        return 0.0


def format_turn_duration(seconds: float | None) -> str:
    """Format a turn duration as 'X.Xs' or '—' for zero/None.

    Args:
        seconds: Duration in seconds, or None.

    Returns:
        Formatted string like "2.3s" for positive values,
        or "—" for zero or None.
    """
    if seconds is None or seconds == 0.0:
        return "—"
    return f"{seconds:.1f}s"


def format_total_time(seconds: float) -> str:
    """Format total game time as a human-readable string.

    - For values < 60.0: returns integer seconds followed by "s" (e.g., "45s", "0s")
    - For values >= 60.0: returns "Xm Ys" (e.g., "2m 15s", "1m 0s")

    The seconds component is the integer part (truncated/floored).
    """
    total_seconds = int(seconds)
    if seconds < 60.0:
        return f"{total_seconds}s"
    minutes = total_seconds // 60
    remaining_seconds = total_seconds % 60
    return f"{minutes}m {remaining_seconds}s"


def _parse_iso_timestamp(value: str) -> datetime | None:
    """Parse an ISO 8601 timestamp string to a timezone-aware datetime.

    Returns None if the value is empty, not a string, or malformed.
    """
    if not value or not isinstance(value, str):
        return None
    try:
        dt = datetime.fromisoformat(value)
        # If naive (no timezone), assume UTC
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except (ValueError, TypeError):
        return None
