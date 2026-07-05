"""Game Status Panel — dashboard of key game metrics and tool cooldowns.

Displays horcruxes destroyed, turns remaining, active decoys, active curses,
and cooldown states for all Harry and Voldemort tools.

Requirements: 25.1, 25.2, 25.3, 25.4, 25.5
"""

from __future__ import annotations

import streamlit as st

from game_engine.models import GameState
from game_engine.timing import compute_total_game_time, format_turn_duration, format_total_time
from game_engine.validator import VOLDEMORT_TOOL_USAGE_LIMIT


# ---------------------------------------------------------------------------
# Tool name constants
# ---------------------------------------------------------------------------

HARRY_TOOLS = ["dumbledore", "hermione", "ron", "neville"]
VOLDEMORT_TOOLS = ["snape", "bellatrix", "draco", "lucius"]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _cooldown_label(cooldowns: dict[str, int], tool_name: str) -> str:
    """Return a human-readable cooldown label for a tool.

    Returns ``"Ready ✅"`` when the tool is available, or
    ``"N turns ⏳"`` when it is on cooldown.
    """
    remaining = cooldowns.get(tool_name, 0)
    if remaining <= 0:
        return "Ready ✅"
    return f"{remaining} turns ⏳"


def _voldemort_tool_label(
    cooldowns: dict[str, int],
    tool_usage: dict[str, int],
    tool_name: str,
) -> str:
    """Return a combined cooldown + usage label for a Voldemort tool.

    When the tool is exhausted (0 remaining uses), returns
    ``"Exhausted 🚫"``.  Otherwise returns the cooldown state with a
    usage suffix, e.g. ``"Ready ✅ · 2/2 uses left"`` or
    ``"2 turns ⏳ · 1/2 uses left"``.
    """
    uses_consumed = tool_usage.get(tool_name, 0)
    uses_remaining = VOLDEMORT_TOOL_USAGE_LIMIT - uses_consumed
    if uses_remaining <= 0:
        return "Exhausted 🚫"
    cooldown_part = _cooldown_label(cooldowns, tool_name)
    return f"{cooldown_part} · {uses_remaining}/{VOLDEMORT_TOOL_USAGE_LIMIT} uses left"


def _active_decoy_count(state: GameState) -> int:
    """Return the total number of active decoys on the board."""
    return sum(state.decoy_placements.values())


def _active_curse_count(state: GameState) -> int:
    """Return the number of currently cursed locations."""
    return len(state.cursed_locations)


def _turns_remaining(state: GameState) -> int:
    """Return the number of turns remaining in the game."""
    return state.max_turns - state.turn_number


def _horcruxes_destroyed(state: GameState) -> int:
    """Return the number of horcruxes destroyed so far."""
    return len(state.destroyed_horcruxes)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def render_status_panel(state: GameState) -> None:
    """Render the game status panel with live metrics and cooldown states.

    Parameters
    ----------
    state:
        Current ``GameState`` to display metrics for.
    """
    st.subheader("📊 Game Status")

    # -- All metrics in one row ---------------------------------------------
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Horcruxes Destroyed", f"{_horcruxes_destroyed(state)}/7")
    m2.metric("Turns Remaining", _turns_remaining(state))
    m3.metric("Active Decoys", _active_decoy_count(state))
    m4.metric("Active Curses", _active_curse_count(state))
    if state.turn_history:
        last_turn_time = format_turn_duration(state.turn_history[-1].turn_duration)
    else:
        last_turn_time = "0.0s"
    m5.metric("Last Turn Time", last_turn_time)
    m6.metric("Game Time", format_total_time(compute_total_game_time(state)))

    # -- Harry tool cooldowns (single HTML block to prevent blink) ----------
    harry_items = " &nbsp;|&nbsp; ".join(
        f"**{tool.capitalize()}**: {_cooldown_label(state.harry_cooldowns, tool)}"
        for tool in HARRY_TOOLS
    )
    st.markdown(f"**⚡ Harry Tools** &nbsp;&nbsp; {harry_items}")

    # -- Voldemort tool cooldowns (single HTML block to prevent blink) ------
    voldemort_items = " &nbsp;|&nbsp; ".join(
        f"**{tool.capitalize()}**: {_voldemort_tool_label(state.voldemort_cooldowns, state.voldemort_tool_usage, tool)}"
        for tool in VOLDEMORT_TOOLS
    )
    st.markdown(f"**🐍 Voldemort Tools** &nbsp;&nbsp; {voldemort_items}")


def render_default_status_panel() -> None:
    """Render the status panel in a default zero state when no session is active.

    All metrics are shown as zero / ready to indicate no game is in progress.
    """
    st.subheader("📊 Game Status")

    # -- Score metrics row (all zeros) --------------------------------------
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Horcruxes Destroyed", "0/7")
    m2.metric("Turns Remaining", 0)
    m3.metric("Active Decoys", 0)
    m4.metric("Active Curses", 0)

    # -- Harry tool cooldowns (all ready) -----------------------------------
    st.markdown("**⚡ Harry Tools**")
    h1, h2, h3, h4 = st.columns(4)
    for col, tool in zip([h1, h2, h3, h4], HARRY_TOOLS):
        col.markdown(f"**{tool.capitalize()}**: Ready ✅")

    # -- Voldemort tool cooldowns (all ready) -------------------------------
    st.markdown("**🐍 Voldemort Tools**")
    v1, v2, v3, v4 = st.columns(4)
    for col, tool in zip([v1, v2, v3, v4], VOLDEMORT_TOOLS):
        col.markdown(
            f"**{tool.capitalize()}**: Ready ✅ · {VOLDEMORT_TOOL_USAGE_LIMIT}/{VOLDEMORT_TOOL_USAGE_LIMIT} uses left"
        )
