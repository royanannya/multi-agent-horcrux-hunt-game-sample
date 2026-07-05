"""Interactive Sankey diagram visualization for agent interactions.

Renders a Plotly Sankey diagram showing the flow of actions from agents
through tools to locations. Flow thickness represents usage frequency.
Current-turn flows are highlighted in fluorescent yellow.

Layout: Agents (left) → Tools (middle) → Locations (right)
Colors: Agents=blue, Harry tools=green, Voldemort tools=red
"""

from __future__ import annotations

import streamlit as st
import plotly.graph_objects as go

from game_engine.models import GameState, TurnRecord


# ---------------------------------------------------------------------------
# Styling constants
# ---------------------------------------------------------------------------

AGENT_COLOR = "rgba(0, 0, 255, 0.8)"           # Blue
HARRY_TOOL_COLOR = "rgba(0, 200, 0, 0.8)"      # Green
VOLDEMORT_TOOL_COLOR = "rgba(255, 0, 0, 0.8)"  # Red
LOCATION_COLOR = "rgba(100, 116, 139, 0.8)"    # Slate

# Link (flow) colors
HARRY_LINK_COLOR = "rgba(0, 200, 0, 0.3)"          # Translucent green
VOLDEMORT_LINK_COLOR = "rgba(255, 0, 0, 0.3)"      # Translucent red
HIGHLIGHT_LINK_COLOR = "rgba(204, 255, 0, 0.7)"    # Fluorescent yellow
LOCATION_LINK_COLOR = "rgba(100, 116, 139, 0.25)"  # Translucent slate


# ---------------------------------------------------------------------------
# Data layer — build Sankey data from turn history
# ---------------------------------------------------------------------------


def build_sankey_data(
    turn_history: list[TurnRecord],
) -> dict:
    """Build Sankey diagram data from turn history.

    Returns a dict with:
        - nodes: list of {label, color} for each unique node
        - links: list of {source_idx, target_idx, value, color, is_latest}

    Three columns:
        - Left: Agent nodes (Harry, Voldemort)
        - Middle: Tool nodes (per agent)
        - Right: Location nodes (targets)
    """
    # Node registry: label -> index
    node_labels: list[str] = []
    node_colors: list[str] = []
    node_index: dict[str, int] = {}

    def get_or_create_node(key: str, label: str, color: str) -> int:
        if key not in node_index:
            node_index[key] = len(node_labels)
            node_labels.append(label)
            node_colors.append(color)
        return node_index[key]

    # Link accumulation: (source_idx, target_idx) -> {value, color, is_latest}
    link_map: dict[tuple[int, int], dict] = {}

    latest_turn_number = turn_history[-1].turn_number if turn_history else 0

    # Pre-create agent nodes
    get_or_create_node("agent:harry", "⚡ Harry", AGENT_COLOR)
    get_or_create_node("agent:voldemort", "🐍 Voldemort", AGENT_COLOR)

    for turn_record in turn_history:
        is_latest = turn_record.turn_number == latest_turn_number
        all_actions = turn_record.harry_actions + turn_record.voldemort_actions

        for action in all_actions:
            agent = action.agent
            if agent not in ("harry", "voldemort"):
                continue

            tool_name = action.tool_name or action.action_type
            if not tool_name:
                continue

            # Agent → Tool link
            agent_key = f"agent:{agent}"
            tool_key = f"tool:{agent}:{tool_name}"

            if agent == "harry":
                tool_color = HARRY_TOOL_COLOR
                link_color = HARRY_LINK_COLOR
            else:
                tool_color = VOLDEMORT_TOOL_COLOR
                link_color = VOLDEMORT_LINK_COLOR

            agent_idx = get_or_create_node(agent_key, agent.title(), AGENT_COLOR)
            tool_idx = get_or_create_node(tool_key, tool_name, tool_color)

            at_key = (agent_idx, tool_idx)
            if at_key in link_map:
                link_map[at_key]["value"] += 1
                if is_latest:
                    link_map[at_key]["is_latest"] = True
            else:
                link_map[at_key] = {
                    "value": 1,
                    "color": link_color,
                    "is_latest": is_latest,
                }

            # Tool → Location link(s)
            locations = []
            if action.target_location:
                locations.append(action.target_location)
            if action.target_locations:
                locations.extend(action.target_locations)

            for loc_name in locations:
                loc_key = f"loc:{loc_name}"
                loc_idx = get_or_create_node(loc_key, loc_name, LOCATION_COLOR)

                tl_key = (tool_idx, loc_idx)
                if tl_key in link_map:
                    link_map[tl_key]["value"] += 1
                    if is_latest:
                        link_map[tl_key]["is_latest"] = True
                else:
                    link_map[tl_key] = {
                        "value": 1,
                        "color": LOCATION_LINK_COLOR,
                        "is_latest": is_latest,
                    }

    # Build final link lists
    sources = []
    targets = []
    values = []
    colors = []

    for (src, tgt), link_data in link_map.items():
        sources.append(src)
        targets.append(tgt)
        values.append(link_data["value"])
        # Highlight current-turn links in yellow
        if link_data["is_latest"]:
            colors.append(HIGHLIGHT_LINK_COLOR)
        else:
            colors.append(link_data["color"])

    return {
        "node_labels": node_labels,
        "node_colors": node_colors,
        "sources": sources,
        "targets": targets,
        "values": values,
        "link_colors": colors,
    }


# ---------------------------------------------------------------------------
# Render layer — Streamlit entry point
# ---------------------------------------------------------------------------


def render_interaction_graph(state: GameState) -> None:
    """Render the Sankey diagram visualization for agent interactions.

    Shows flow from Agents → Tools → Locations with thickness
    proportional to usage count. Current-turn flows highlighted
    in fluorescent yellow.

    This function does NOT modify the GameState.

    Args:
        state: The current GameState instance.
    """
    if not state.turn_history:
        st.info("No turns played yet — start a game to see the interaction graph.")
        return

    data = build_sankey_data(state.turn_history)

    fig = go.Figure(data=[go.Sankey(
        arrangement="snap",
        node=dict(
            pad=20,
            thickness=25,
            line=dict(color="#1e293b", width=1),
            label=data["node_labels"],
            color=data["node_colors"],
        ),
        link=dict(
            source=data["sources"],
            target=data["targets"],
            value=data["values"],
            color=data["link_colors"],
        ),
    )])

    fig.update_layout(
        font=dict(size=12, color="white", family="sans-serif"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=30, b=20),
        height=450,
    )

    st.plotly_chart(fig, use_container_width=True)
