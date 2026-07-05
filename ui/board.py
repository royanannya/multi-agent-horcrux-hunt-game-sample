"""Game Board View — renders locations as a visual grid with game-object indicators.

Supports Spectator Mode (reveals horcruxes, decoys, curses) and highlights
searched locations, destruction markers, and current-turn action targets.

Requirements: 21.1–21.6, 22.3, 22.4
"""

from __future__ import annotations

from typing import Optional

import streamlit as st

from game_engine.models import GameState


# ---------------------------------------------------------------------------
# Styling constants
# ---------------------------------------------------------------------------

_UNSEARCHED_BG = "#2c3e50"       # Dark slate
_SEARCHED_BG = "#1a252f"         # Darker slate (dimmed)
_DESTROYED_BG = "#7f1d1d"        # Dark red
_HORCRUX_ICON = "🏺"
_DECOY_ICON = "🪤"
_CURSE_ICON = "💀"
_DESTROYED_ICON = "💥"
_SEARCHED_ICON = "🔍"
_PROTECTED_ICON = "🛡️"
_TARGET_BORDER = "3px solid #f39c12"  # Gold border for action targets


def _get_current_turn_targets(state: GameState) -> set[str]:
    """Return location names targeted by actions in the most recent turn."""
    targets: set[str] = set()
    if not state.turn_history:
        return targets

    latest = state.turn_history[-1]
    for action in latest.harry_actions + latest.voldemort_actions:
        if action.target_location:
            targets.add(action.target_location)
        if action.target_locations:
            targets.update(action.target_locations)
    return targets


def _location_card_html(
    name: str,
    searched: bool,
    destroyed_marker: bool,
    destroyed_count: int,
    has_horcrux: bool,
    has_decoy: bool,
    is_cursed: bool,
    is_protected: bool,
    is_target: bool,
    spectator_mode: bool,
) -> str:
    """Build an HTML card for a single location node."""
    # Background colour.
    if destroyed_marker:
        bg = _DESTROYED_BG
    elif searched:
        bg = _SEARCHED_BG
    else:
        bg = _UNSEARCHED_BG

    border = _TARGET_BORDER if is_target else "1px solid #4a5568"

    # Build indicator line.
    indicators: list[str] = []
    if destroyed_marker:
        if destroyed_count > 1:
            indicators.append(f"{_DESTROYED_ICON}×{destroyed_count}")
        else:
            indicators.append(_DESTROYED_ICON)
    if searched and not destroyed_marker:
        indicators.append(_SEARCHED_ICON)
    if spectator_mode:
        if has_horcrux:
            indicators.append(_HORCRUX_ICON)
        if has_decoy:
            indicators.append(_DECOY_ICON)
        if is_cursed:
            indicators.append(_CURSE_ICON)
    if is_protected:
        indicators.append(_PROTECTED_ICON)

    indicator_str = " ".join(indicators) if indicators else "&nbsp;"

    return (
        f'<div style="'
        f"background:{bg};"
        f"border:{border};"
        f"border-radius:8px;"
        f"padding:10px 8px;"
        f"text-align:center;"
        f"min-height:80px;"
        f"display:flex;flex-direction:column;justify-content:center;"
        f'">'
        f'<div style="font-size:0.85rem;font-weight:600;color:#e2e8f0;">{name}</div>'
        f'<div style="font-size:1.1rem;margin-top:4px;">{indicator_str}</div>'
        f"</div>"
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def render_game_board(state: GameState, spectator_mode: bool = False) -> None:
    """Render the game board as a responsive grid of location cards.

    Parameters
    ----------
    state:
        Current ``GameState`` to visualise.
    spectator_mode:
        When *True*, horcrux, decoy, and curse indicators are shown.
    """
    locations = state.locations
    if not locations:
        st.warning("No locations in the current game state.")
        return

    targets = _get_current_turn_targets(state)

    # Pre-compute lookup sets for O(1) membership checks.
    horcrux_locs: set[str] = set()
    for loc_name, horcrux_ids in state.horcrux_placements.items():
        if horcrux_ids:
            horcrux_locs.add(loc_name)

    decoy_locs: set[str] = {
        loc for loc, count in state.decoy_placements.items() if count > 0
    }
    cursed_locs: set[str] = set(state.cursed_locations.keys())
    protected_locs: set[str] = state.protected_locations

    # Count destroyed horcruxes per location from turn history.
    destroyed_counts: dict[str, int] = {}
    for turn_record in state.turn_history:
        for action in turn_record.harry_actions:
            if action.outcome == "destroyed" and action.target_location:
                destroyed_counts[action.target_location] = (
                    destroyed_counts.get(action.target_location, 0) + 1
                )

    # Determine grid columns (aim for ~5 per row).
    num_cols = min(5, len(locations))

    # Render legend.
    _render_legend(spectator_mode)

    # Build rows of HTML cards.
    for row_start in range(0, len(locations), num_cols):
        row_locs = locations[row_start : row_start + num_cols]
        cols = st.columns(len(row_locs))
        for col, loc in zip(cols, row_locs):
            html = _location_card_html(
                name=loc.name,
                searched=loc.searched,
                destroyed_marker=loc.destroyed_marker,
                destroyed_count=destroyed_counts.get(loc.name, 0),
                has_horcrux=loc.name in horcrux_locs,
                has_decoy=loc.name in decoy_locs,
                is_cursed=loc.name in cursed_locs,
                is_protected=loc.name in protected_locs,
                is_target=loc.name in targets,
                spectator_mode=spectator_mode,
            )
            col.markdown(html, unsafe_allow_html=True)


def _render_legend(spectator_mode: bool) -> None:
    """Render a compact legend explaining the board icons."""
    items = [
        f"{_SEARCHED_ICON} Searched",
        f"{_DESTROYED_ICON} Destroyed",
        f"{_PROTECTED_ICON} Protected",
    ]
    if spectator_mode:
        items.extend([
            f"{_HORCRUX_ICON} Horcrux",
            f"{_DECOY_ICON} Decoy",
            f"{_CURSE_ICON} Cursed",
        ])

    st.caption(" · ".join(items))
