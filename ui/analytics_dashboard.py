"""Analytics Dashboard — Streamlit UI for game analytics visualization.

Renders the Analytics Dashboard tab with:
- Game summary list (table sorted by created_at descending, max 100 games)
- Turn-by-turn timeline with action details and momentum indicators
- Insight visualizations (placeholder, implemented in task 8.3)

Requirements: 10.1, 10.2, 10.3, 10.4, 10.5, 11.1, 11.2, 11.3, 11.4, 12.5
"""

from __future__ import annotations

import logging
from typing import Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analytics.models import GameSummary, InsightRecord, TurnDetail
from analytics.store import AnalyticsStore

logger = logging.getLogger(__name__)


def _get_analytics_store() -> AnalyticsStore:
    """Return the AnalyticsStore instance, creating one if needed.

    Uses the in-memory store from session state if available (local dev),
    otherwise creates a real DynamoDB-backed store.
    """
    import os

    use_local = os.environ.get("USE_LOCAL_STORE", "true").lower() == "true"
    if use_local:
        # Reuse the in-memory store from the app if available
        engine = st.session_state.get("engine")
        if engine is not None and hasattr(engine, "_analytics_collector"):
            collector = engine._analytics_collector
            if collector is not None and hasattr(collector, "_store"):
                return collector._store
        # Fallback: create a new AnalyticsStore (will be empty in local mode)
        # but we still try to use the in-memory one from app.py
        return AnalyticsStore()
    return AnalyticsStore()


def _load_game_summaries(store: AnalyticsStore) -> Optional[list[GameSummary]]:
    """Load game summaries from the store.

    Returns None if retrieval fails (to distinguish from empty list).
    """
    try:
        return store.list_game_summaries(limit=100)
    except Exception as exc:
        logger.warning("Failed to load game summaries: %s", exc)
        return None


def _load_turn_details(
    store: AnalyticsStore, game_id: str
) -> Optional[list[TurnDetail]]:
    """Load turn details for a game.

    Returns None if retrieval fails.
    """
    try:
        return store.get_turn_details(game_id)
    except Exception as exc:
        logger.warning("Failed to load turn details for game %s: %s", game_id, exc)
        return None


def _load_insights(
    store: AnalyticsStore, game_id: str
) -> Optional[dict[str, InsightRecord]]:
    """Load insights for a game.

    Returns None if retrieval fails.
    """
    try:
        return store.get_insights(game_id)
    except Exception as exc:
        logger.warning("Failed to load insights for game %s: %s", game_id, exc)
        return None


def _render_game_summary_table(summaries: list[GameSummary]) -> Optional[str]:
    """Render the game summary table and return the selected game_id.

    Displays a dataframe with key fields and a selectbox for game selection.
    Returns the selected game_id or None if no selection.
    """
    # Build dataframe for display
    rows = []
    for s in summaries:
        rows.append(
            {
                "Game ID": s.game_id,
                "Winner": s.winner,
                "Total Turns": s.total_turns,
                "Horcruxes Destroyed": s.horcruxes_destroyed,
                "Duration (s)": round(s.total_game_duration_seconds, 1),
                "Created At": s.created_at,
            }
        )

    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    # Game selection
    game_ids = [s.game_id for s in summaries]
    selected_game_id = st.selectbox(
        "Select a game for detailed analysis",
        options=game_ids,
        index=0,
        key="analytics_game_selection",
    )

    return selected_game_id


def _format_actions(actions: list[dict], agent_label: str) -> str:
    """Format a list of action dicts into a readable string for display."""
    if not actions:
        return f"*{agent_label}*: No actions"

    lines = []
    for action in actions:
        action_type = action.get("action_type", "unknown")
        target = action.get("target_location") or action.get("target_locations", "—")
        if isinstance(target, list):
            target = ", ".join(target) if target else "—"
        outcome = action.get("outcome", "—")
        lines.append(f"**{action_type}** → {target} | Outcome: {outcome}")

    return f"*{agent_label}*:\n" + "\n".join(f"- {line}" for line in lines)


def _get_momentum_for_turn(
    turn_number: int, insights: Optional[dict[str, InsightRecord]]
) -> Optional[float]:
    """Extract the momentum score for a specific turn from insights data.

    Returns None if momentum data is unavailable for the turn.
    """
    if insights is None:
        return None

    momentum_insight = insights.get("game_momentum")
    if momentum_insight is None:
        return None

    per_turn_scores = momentum_insight.payload.get("per_turn_scores", [])
    # per_turn_scores is indexed 0-based, turn_number is 1-based
    idx = turn_number - 1
    if 0 <= idx < len(per_turn_scores):
        return per_turn_scores[idx]
    return None


def _render_momentum_indicator(momentum: Optional[float]) -> None:
    """Render a momentum indicator for a turn using st.metric."""
    if momentum is None:
        st.caption("Momentum: N/A")
        return

    if momentum > 0:
        label = "⚡ Harry Advantage"
        delta_color = "normal"
    elif momentum < 0:
        label = "🐍 Voldemort Advantage"
        delta_color = "inverse"
    else:
        label = "⚖️ Neutral"
        delta_color = "off"

    st.metric(
        label="Momentum",
        value=f"{momentum:+.2f}",
        delta=label,
        delta_color=delta_color,
    )


def _render_turn_details_section(
    turn_details: Optional[list[TurnDetail]],
    insights: Optional[dict[str, InsightRecord]] = None,
) -> None:
    """Render the turn-by-turn analysis section.

    Displays a timeline of turns ordered by turn_number ascending, with
    each turn showing Harry's and Voldemort's actions, turn duration,
    and a per-turn momentum indicator.

    Requirements: 11.1, 11.2, 11.3
    """
    st.subheader("📜 Turn-by-Turn Analysis")

    if turn_details is None:
        st.info(
            "Turn detail data is not available for the selected game."
        )
        return

    if not turn_details:
        st.info(
            "Turn detail data is not available for the selected game."
        )
        return

    # Sort by turn_number ascending (Req 11.1)
    sorted_turns = sorted(turn_details, key=lambda t: t.turn_number)

    # Determine turning points for highlighting
    turning_points: list[int] = []
    if insights and "game_momentum" in insights:
        turning_points = insights["game_momentum"].payload.get("turning_points", [])

    for turn in sorted_turns:
        # Mark turning points in the expander label
        tp_marker = " 🔄 Turning Point" if turn.turn_number in turning_points else ""
        expander_label = (
            f"Turn {turn.turn_number} — "
            f"Duration: {turn.turn_duration_seconds:.1f}s"
            f"{tp_marker}"
        )

        with st.expander(expander_label, expanded=False):
            # Layout: actions on left/center, momentum on right
            col_harry, col_voldemort, col_momentum = st.columns([2, 2, 1])

            with col_harry:
                st.markdown(_format_actions(turn.harry_actions, "Harry"))

            with col_voldemort:
                st.markdown(_format_actions(turn.voldemort_actions, "Voldemort"))

            with col_momentum:
                momentum = _get_momentum_for_turn(turn.turn_number, insights)
                _render_momentum_indicator(momentum)

            # Additional turn stats
            stats_col1, stats_col2, stats_col3, stats_col4 = st.columns(4)
            with stats_col1:
                st.caption(f"🏆 Horcruxes destroyed: {turn.horcruxes_destroyed_this_turn}")
            with stats_col2:
                st.caption(f"🎭 Decoys deployed: {turn.decoys_deployed_this_turn}")
            with stats_col3:
                st.caption(f"💰 Harry budget: {turn.harry_budget_remaining}")
            with stats_col4:
                st.caption(f"💰 Voldemort budget: {turn.voldemort_budget_remaining}")


def _render_agent_efficiency_chart(payload: dict) -> None:
    """Render agent efficiency bar chart with Y-axis 0.0–1.0.

    Displays one bar per metric: Harry search efficiency, Voldemort deception
    efficiency, Harry tool utilization, Voldemort tool utilization.

    Requirements: 12.1
    """
    metrics = {
        "Harry Search Efficiency": payload.get("harry_search_efficiency", 0.0),
        "Voldemort Deception Efficiency": payload.get("voldemort_deception_efficiency", 0.0),
        "Harry Tool Utilization": payload.get("harry_tool_utilization", 0.0),
        "Voldemort Tool Utilization": payload.get("voldemort_tool_utilization", 0.0),
    }

    df = pd.DataFrame(
        {"Metric": list(metrics.keys()), "Value": list(metrics.values())}
    )

    fig = px.bar(
        df,
        x="Metric",
        y="Value",
        title="Agent Efficiency Metrics",
        color="Metric",
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig.update_yaxes(range=[0.0, 1.0], title="Efficiency (0–1)")
    fig.update_xaxes(title="")
    fig.update_layout(showlegend=False)

    st.plotly_chart(fig, use_container_width=True)


def _render_location_heatmap(payload: dict) -> None:
    """Render location heatmap visualization.

    Color intensity is proportional to the combined search + placement +
    protection/curse frequency for each location.

    Requirements: 12.2
    """
    locations = []
    categories = ["search_count", "horcrux_placement_count", "protection_count", "curse_count"]

    for location, counts in payload.items():
        locations.append(
            {
                "Location": location,
                "Search": counts.get("search_count", 0),
                "Horcrux Placement": counts.get("horcrux_placement_count", 0),
                "Protection": counts.get("protection_count", 0),
                "Curse": counts.get("curse_count", 0),
                "Total Activity": (
                    counts.get("search_count", 0)
                    + counts.get("horcrux_placement_count", 0)
                    + counts.get("protection_count", 0)
                    + counts.get("curse_count", 0)
                ),
            }
        )

    if not locations:
        st.info("No location data available.")
        return

    df = pd.DataFrame(locations)

    # Create a heatmap using the category counts per location
    heatmap_data = df.set_index("Location")[
        ["Search", "Horcrux Placement", "Protection", "Curse"]
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=heatmap_data.values,
            x=heatmap_data.columns.tolist(),
            y=heatmap_data.index.tolist(),
            colorscale="YlOrRd",
            hoverongaps=False,
        )
    )
    fig.update_layout(
        title="Location Activity Heatmap",
        xaxis_title="Activity Type",
        yaxis_title="Location",
    )

    st.plotly_chart(fig, use_container_width=True)


def _render_momentum_line_chart(payload: dict) -> None:
    """Render momentum line chart with turning point markers.

    X-axis: turn numbers, Y-axis: momentum score.
    Turning points are highlighted with markers.

    Requirements: 12.3
    """
    per_turn_scores = payload.get("per_turn_scores", [])
    turning_points = payload.get("turning_points", [])

    if not per_turn_scores:
        st.info("No momentum data available.")
        return

    turn_numbers = list(range(1, len(per_turn_scores) + 1))

    fig = go.Figure()

    # Main momentum line
    fig.add_trace(
        go.Scatter(
            x=turn_numbers,
            y=per_turn_scores,
            mode="lines+markers",
            name="Momentum",
            line=dict(color="steelblue", width=2),
            marker=dict(size=5),
        )
    )

    # Turning point markers
    if turning_points:
        tp_x = []
        tp_y = []
        for tp in turning_points:
            # turning_points are 1-indexed turn numbers
            idx = tp - 1
            if 0 <= idx < len(per_turn_scores):
                tp_x.append(tp)
                tp_y.append(per_turn_scores[idx])

        if tp_x:
            fig.add_trace(
                go.Scatter(
                    x=tp_x,
                    y=tp_y,
                    mode="markers",
                    name="Turning Points",
                    marker=dict(
                        size=14,
                        color="red",
                        symbol="star",
                        line=dict(width=1, color="darkred"),
                    ),
                )
            )

    # Add a zero line for reference
    fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)

    fig.update_layout(
        title="Game Momentum (Harry ↑ / Voldemort ↓)",
        xaxis_title="Turn Number",
        yaxis_title="Momentum Score",
        yaxis=dict(range=[-1.1, 1.1]),
    )

    st.plotly_chart(fig, use_container_width=True)


def _render_tool_effectiveness_chart(payload: dict) -> None:
    """Render tool effectiveness grouped bar chart.

    Shows success rate per tool for Harry tools and action-influence rate
    for Voldemort tools.

    Requirements: 12.4
    """
    rows = []

    # Harry tools — success_rate
    harry_tools = payload.get("harry", {})
    for tool_name, stats in harry_tools.items():
        success_rate = stats.get("success_rate")
        if success_rate is None:
            success_rate = 0.0
        rows.append(
            {
                "Tool": tool_name.capitalize(),
                "Rate": success_rate,
                "Agent": "Harry",
                "Metric": "Success Rate",
            }
        )

    # Voldemort tools — action_influence_rate
    voldemort_tools = payload.get("voldemort", {})
    for tool_name, stats in voldemort_tools.items():
        influence_rate = stats.get("action_influence_rate")
        if influence_rate is None:
            influence_rate = 0.0
        rows.append(
            {
                "Tool": tool_name.capitalize(),
                "Rate": influence_rate,
                "Agent": "Voldemort",
                "Metric": "Action Influence Rate",
            }
        )

    if not rows:
        st.info("No tool effectiveness data available.")
        return

    df = pd.DataFrame(rows)

    fig = px.bar(
        df,
        x="Tool",
        y="Rate",
        color="Agent",
        barmode="group",
        title="Tool Effectiveness (Success Rate / Action Influence Rate)",
        color_discrete_map={"Harry": "#636EFA", "Voldemort": "#EF553B"},
    )
    fig.update_yaxes(range=[0.0, 1.0], title="Rate (0–1)")
    fig.update_xaxes(title="Tool")

    st.plotly_chart(fig, use_container_width=True)


def _render_insights_section(
    insights: Optional[dict[str, InsightRecord]],
) -> None:
    """Render the insights visualization section.

    Displays charts for available insight types:
    - Agent efficiency bar chart (Req 12.1)
    - Location heatmap (Req 12.2)
    - Momentum line chart with turning points (Req 12.3)
    - Tool effectiveness grouped bar chart (Req 12.4)

    Shows informational message if no insight records are available (Req 12.5).
    """
    st.subheader("📊 Game Insights")

    if insights is None:
        st.info(
            "Analytics insights are not yet available for this game."
        )
        return

    if not insights:
        st.info(
            "Analytics insights are not yet available for this game."
        )
        return

    # Agent Efficiency (Req 12.1)
    if "agent_efficiency" in insights:
        _render_agent_efficiency_chart(insights["agent_efficiency"].payload)
    else:
        st.info("Agent efficiency data is not available for this game.")

    # Location Heatmap (Req 12.2)
    if "location_heatmap" in insights:
        _render_location_heatmap(insights["location_heatmap"].payload)
    else:
        st.info("Location heatmap data is not available for this game.")

    # Game Momentum (Req 12.3)
    if "game_momentum" in insights:
        _render_momentum_line_chart(insights["game_momentum"].payload)
    else:
        st.info("Game momentum data is not available for this game.")

    # Tool Effectiveness (Req 12.4)
    if "tool_effectiveness" in insights:
        _render_tool_effectiveness_chart(insights["tool_effectiveness"].payload)
    else:
        st.info("Tool effectiveness data is not available for this game.")


def render_analytics_dashboard() -> None:
    """Main entry point for the Analytics Dashboard tab.

    Renders:
    1. Game summary list (sorted by created_at descending, max 100)
    2. Game selection mechanism
    3. Turn-by-turn analysis (placeholder for task 8.2)
    4. Insights visualizations (placeholder for task 8.3)

    Handles empty states and error conditions gracefully.
    """
    st.header("📈 Analytics Dashboard")

    store = _get_analytics_store()

    # Load game summaries
    summaries = _load_game_summaries(store)

    # Handle retrieval failure
    if summaries is None:
        st.error(
            "Failed to load game data. Please check your connection and try again."
        )
        return

    # Handle empty state
    if not summaries:
        st.info(
            "No completed games available. Play a game to see analytics here."
        )
        return

    # Render game summary table and get selection
    st.subheader("🎮 Completed Games")
    selected_game_id = _render_game_summary_table(summaries)

    if selected_game_id is None:
        return

    # Load detailed data for selected game
    st.divider()

    turn_details = _load_turn_details(store, selected_game_id)
    insights = _load_insights(store, selected_game_id)

    # Render detail sections (pass insights for momentum indicator)
    _render_turn_details_section(turn_details, insights)

    st.divider()

    _render_insights_section(insights)
