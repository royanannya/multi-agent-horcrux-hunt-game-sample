"""Belief Map Display — horizontal bar chart of Harry's location probabilities.

Renders location names and their probability values as horizontal bars sorted
in descending order of probability, with each value displayed to two decimal
places.  Shows an informational message when no belief data is available.

Requirements: 4.1, 4.2, 4.3, 4.4, 4.5
"""

from __future__ import annotations

import streamlit as st

from game_engine.models import GameState


# ---------------------------------------------------------------------------
# Bar chart view
# ---------------------------------------------------------------------------

def _render_bar_chart(belief_map: dict[str, float]) -> None:
    """Render horizontal bars sorted descending with 2-decimal labels."""
    sorted_items = sorted(belief_map.items(), key=lambda kv: kv[1], reverse=True)
    max_p = max(belief_map.values()) if belief_map else 0.0

    for name, prob in sorted_items:
        bar_width = (prob / max(max_p, 1e-9)) * 100
        html = (
            f'<div style="display:flex;align-items:center;margin-bottom:4px;">'
            f'<div style="width:130px;font-size:0.78rem;color:#cbd5e1;'
            f'text-align:right;padding-right:8px;white-space:nowrap;overflow:hidden;'
            f'text-overflow:ellipsis;" title="{name}">{name}</div>'
            f'<div style="flex:1;background:#1e293b;border-radius:4px;height:22px;">'
            f'<div style="width:{bar_width:.1f}%;background:#3b82f6;'
            f'border-radius:4px;height:100%;min-width:2px;"></div>'
            f"</div>"
            f'<div style="width:50px;font-size:0.78rem;color:#94a3b8;'
            f'padding-left:6px;">{prob:.2f}</div>'
            f"</div>"
        )
        st.markdown(html, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def render_belief_map(state: GameState) -> None:
    """Render belief map as a horizontal bar chart only.

    - Sorted descending by probability
    - Each bar shows location name and value to 2 decimal places
    - Shows info message when belief_map is empty
    - No toggle, no heatmap

    Parameters
    ----------
    state:
        Current ``GameState`` whose ``belief_map`` will be visualised.
    """
    belief_map = state.belief_map
    if not belief_map:
        st.info("No belief data available.")
        return

    _render_bar_chart(belief_map)
