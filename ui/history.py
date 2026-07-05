"""Turn History Log — chronological action log with colour-coded agents.

Renders a scrollable list of all actions from turn 1 to the current turn.
Each entry shows: turn number, agent name, action type, target location,
outcome, and (for tool activations) the tool name and tool-specific result.

Harry actions are rendered in gold/amber (#f59e0b).
Voldemort actions are rendered in green (#22c55e).

Requirements: 24.1–24.6
"""

from __future__ import annotations

import streamlit as st

from game_engine.models import ActionRecord, GameState, TurnRecord
from game_engine.timing import format_turn_duration


# ---------------------------------------------------------------------------
# Styling constants
# ---------------------------------------------------------------------------

_HARRY_COLOR = "#f59e0b"      # Gold / amber
_VOLDEMORT_COLOR = "#22c55e"  # Green
_TURN_HEADER_BG = "#1e293b"   # Dark slate for turn dividers
_CONTAINER_MAX_HEIGHT = "420px"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _agent_display_name(agent: str) -> str:
    """Return a human-friendly agent label."""
    return "⚡ Harry" if agent == "harry" else "🐍 Voldemort"


def _agent_color(agent: str) -> str:
    """Return the CSS colour for the given agent."""
    return _HARRY_COLOR if agent == "harry" else _VOLDEMORT_COLOR


def _format_target(action: ActionRecord) -> str:
    """Build a readable target string from an ActionRecord."""
    if action.target_locations:
        return ", ".join(action.target_locations)
    if action.target_location:
        return action.target_location
    return "—"


def _action_row_html(action: ActionRecord) -> str:
    """Return an HTML snippet for a single action entry."""
    color = _agent_color(action.agent)
    name = _agent_display_name(action.agent)
    target = _format_target(action)

    # Determine the label for the action type.  For tool activations show
    # the tool name prominently.
    is_tool = action.action_type == "tool" or action.tool_name is not None
    if is_tool and action.tool_name:
        type_label = f'<span style="font-weight:600;">{action.action_type}</span>' \
                     f' — <span style="font-style:italic;">{action.tool_name}</span>'
    else:
        type_label = f'<span style="font-weight:600;">{action.action_type}</span>'

    # Outcome + optional details.
    outcome_parts = [action.outcome] if action.outcome else []
    if is_tool and action.details:
        outcome_parts.append(action.details)
    outcome_str = " · ".join(outcome_parts) if outcome_parts else "—"

    return (
        f'<div style="display:flex;align-items:baseline;gap:8px;'
        f'padding:3px 0;font-size:0.82rem;line-height:1.4;">'
        # Agent badge
        f'<span style="color:{color};min-width:110px;font-weight:600;">'
        f'{name}</span>'
        # Action type (+ tool name)
        f'<span style="color:#e2e8f0;min-width:140px;">{type_label}</span>'
        # Target
        f'<span style="color:#94a3b8;min-width:110px;">📍 {target}</span>'
        # Outcome
        f'<span style="color:#cbd5e1;flex:1;">{outcome_str}</span>'
        f'</div>'
    )


def _turn_block_html(turn: TurnRecord) -> str:
    """Return HTML for a complete turn block (header + action rows)."""
    duration_str = format_turn_duration(turn.turn_duration)
    header = (
        f'<div style="background:{_TURN_HEADER_BG};border-radius:4px;'
        f'padding:4px 8px;margin-top:6px;margin-bottom:2px;'
        f'font-size:0.78rem;font-weight:700;color:#94a3b8;">'
        f'Turn {turn.turn_number} &middot; {duration_str}</div>'
    )

    rows: list[str] = []
    for action in turn.harry_actions:
        rows.append(_action_row_html(action))
    for action in turn.voldemort_actions:
        rows.append(_action_row_html(action))

    if not rows:
        rows.append(
            '<div style="font-size:0.78rem;color:#64748b;padding:2px 0;">'
            'No actions recorded.</div>'
        )

    return header + "\n".join(rows)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def render_turn_history(state: GameState) -> None:
    """Render the turn history log as a scrollable, colour-coded list.

    Parameters
    ----------
    state:
        Current ``GameState`` whose ``turn_history`` will be displayed.
    """
    history = state.turn_history

    if not history:
        st.info("No turns played yet — start a game to see the history log.")
        return

    # Build the full HTML block inside a scrollable container.
    blocks = [_turn_block_html(turn) for turn in history]
    inner_html = "\n".join(blocks)

    container_html = (
        f'<div style="max-height:{_CONTAINER_MAX_HEIGHT};overflow-y:auto;'
        f'padding:4px 6px;border:1px solid #334155;border-radius:6px;'
        f'background:#0f172a;">'
        f'{inner_html}'
        f'</div>'
    )

    st.markdown(container_html, unsafe_allow_html=True)
