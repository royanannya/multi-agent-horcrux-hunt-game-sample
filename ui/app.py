"""Horcrux Hunt — Streamlit UI entry point.

Run with:
    streamlit run ui/app.py

Provides session control, game board visualization, belief map display,
and real-time turn execution with state polling.

Requirements: 22.1, 26.1, 26.2, 26.3, 26.4, 26.5, 26.6
"""

from __future__ import annotations

import logging
import os
import time
from typing import Optional

import streamlit as st

from analytics.collector import AnalyticsCollector
from analytics.models import GameSummary, InsightRecord, TurnDetail
from analytics.store import AnalyticsStore
from game_engine.engine import GameEngine
from game_engine.integration import (
    GameSessionHandle,
    create_engine,
    create_harry_agent,
    create_state_store,
    create_voldemort_agent,
    sync_belief_map_after_turn,
)
from game_engine.models import GameConfig, GameState
from persistence.state_store import StateStore, StateStoreError
from ui.analytics_dashboard import render_analytics_dashboard
from ui.board import render_game_board
from ui.belief import render_belief_map
from ui.history import render_turn_history
from ui.graph import render_interaction_graph
from ui.status import render_default_status_panel, render_status_panel


logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Horcrux Hunt",
    page_icon="⚡",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_POLL_INTERVAL_SECONDS = 2


# ---------------------------------------------------------------------------
# Session-state helpers
# ---------------------------------------------------------------------------

def _init_session_state() -> None:
    """Ensure all required keys exist in ``st.session_state``."""
    defaults = {
        "game_state": None,          # Current GameState or None
        "session_active": False,     # True while a game is in progress
        "error_message": None,       # Last error string to display
        "spectator_mode": False,     # Toggle for revealing hidden info
        "engine": None,              # GameEngine instance for turn execution
        "auto_play": False,          # Whether to auto-advance turns
        "active_tab": "Game Play",   # Currently active top-level tab
        "auto_play_was_active": False,  # Track auto-play state for pause/resume on tab switch
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _get_game_state() -> Optional[GameState]:
    """Return the current GameState from session state, or None."""
    return st.session_state.get("game_state")


def _get_engine() -> Optional[GameEngine]:
    """Return the cached GameEngine from session state, or None."""
    return st.session_state.get("engine")


# ---------------------------------------------------------------------------
# Engine factory
# ---------------------------------------------------------------------------

def _build_engine(config: GameConfig) -> GameEngine:
    """Build a GameEngine wired to real agents and DynamoDB.

    Uses the integration module to create properly configured agents.
    When running locally without AWS credentials or external API keys,
    agents fall back to heuristic strategies automatically.

    The engine is cached in ``st.session_state["engine"]`` so it persists
    across Streamlit reruns.

    Analytics collection is wired in automatically:
    - When USE_LOCAL_STORE=true, an in-memory mock analytics store is used.
    - Otherwise, the real DynamoDB-backed AnalyticsStore is used.
    """
    harry = create_harry_agent()
    voldemort = create_voldemort_agent()

    # For local development without DynamoDB, use in-memory stores.
    use_local = os.environ.get("USE_LOCAL_STORE", "false").lower() == "true"
    if use_local:
        state_store = _InMemoryStateStore()
        analytics_store = _InMemoryAnalyticsStore()
    else:
        state_store = create_state_store(
            table_name=config.dynamo_table_name,
            ttl_days=config.ttl_days,
        )
        analytics_store = AnalyticsStore()

    analytics_collector = AnalyticsCollector(analytics_store)

    return GameEngine(
        config=config,
        harry_agent=harry,
        voldemort_agent=voldemort,
        state_store=state_store,
        analytics_collector=analytics_collector,
    )


class _InMemoryStateStore:
    """In-memory state store for local development without DynamoDB.

    Implements the :class:`StateStoreProtocol` expected by the engine.
    State is stored in a dict keyed by session_id and lives only for
    the duration of the Streamlit session.
    """

    def __init__(self) -> None:
        self._store: dict[str, GameState] = {}

    def save_state(self, session_id: str, state: GameState) -> None:
        self._store[session_id] = state

    def load_state(self, session_id: str) -> GameState:
        if session_id not in self._store:
            raise RuntimeError(f"No state found for session {session_id}")
        return self._store[session_id]

    def delete_state(self, session_id: str) -> None:
        self._store.pop(session_id, None)


class _InMemoryAnalyticsStore:
    """In-memory analytics store for local development without DynamoDB.

    Implements the :class:`AnalyticsStoreProtocol` expected by the
    AnalyticsCollector. Data is stored in lists/dicts and lives only
    for the duration of the Streamlit session.
    """

    def __init__(self) -> None:
        self._summaries: list[GameSummary] = []
        self._turn_details: dict[str, list[TurnDetail]] = {}
        self._insights: dict[str, dict[str, InsightRecord]] = {}

    def write_game_summary(self, summary: GameSummary) -> None:
        # Overwrite if same game_id exists
        self._summaries = [
            s for s in self._summaries if s.game_id != summary.game_id
        ]
        self._summaries.append(summary)

    def write_turn_detail(self, detail: TurnDetail) -> None:
        if detail.game_id not in self._turn_details:
            self._turn_details[detail.game_id] = []
        # Overwrite if same turn_number exists for this game
        self._turn_details[detail.game_id] = [
            d
            for d in self._turn_details[detail.game_id]
            if d.turn_number != detail.turn_number
        ]
        self._turn_details[detail.game_id].append(detail)

    def write_insight(self, insight: InsightRecord) -> None:
        if insight.game_id not in self._insights:
            self._insights[insight.game_id] = {}
        self._insights[insight.game_id][insight.insight_type] = insight

    def list_game_summaries(self, limit: int = 100) -> list[GameSummary]:
        sorted_summaries = sorted(
            self._summaries, key=lambda s: s.created_at, reverse=True
        )
        return sorted_summaries[:limit]

    def get_turn_details(self, game_id: str) -> list[TurnDetail]:
        details = self._turn_details.get(game_id, [])
        return sorted(details, key=lambda d: d.turn_number)

    def get_insights(self, game_id: str) -> dict[str, InsightRecord]:
        return dict(self._insights.get(game_id, {}))


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------

def _on_start_game() -> None:
    """Callback for the *Start New Game* button."""
    st.session_state["error_message"] = None
    config = GameConfig()
    try:
        engine = _build_engine(config)
        state = engine.create_session()
        st.session_state["game_state"] = state
        st.session_state["engine"] = engine
        st.session_state["session_active"] = True
        st.session_state["auto_play"] = False
        logger.info(
            "Game session created: %s (%d locations, %d horcruxes)",
            state.session_id,
            len(state.locations),
            sum(len(v) for v in state.horcrux_placements.values()),
        )
    except Exception as exc:
        logger.exception("Failed to create game session.")
        st.session_state["error_message"] = f"Failed to start game: {exc}"
        st.session_state["session_active"] = False


def _on_end_game() -> None:
    """Callback for the *End Game* button."""
    st.session_state["game_state"] = None
    st.session_state["engine"] = None
    st.session_state["session_active"] = False
    st.session_state["error_message"] = None
    st.session_state["auto_play"] = False


def _on_next_turn() -> None:
    """Callback for the *Next Turn* button — execute a single turn."""
    engine = _get_engine()
    state = _get_game_state()
    if engine is None or state is None or state.game_result is not None:
        return

    try:
        result = engine.execute_turn(state)
        sync_belief_map_after_turn(state, result)
        st.session_state["game_state"] = state
        if result.game_result is not None:
            st.session_state["auto_play"] = False
    except Exception as exc:
        logger.exception("Failed to execute turn.")
        st.session_state["error_message"] = f"Turn execution failed: {exc}"


def _on_toggle_auto_play() -> None:
    """Toggle auto-play mode on/off."""
    st.session_state["auto_play"] = not st.session_state.get("auto_play", False)


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

def _render_header() -> None:
    """Render the page title and subtitle."""
    st.title("⚡ Horcrux Hunt")
    st.caption(
        "Two AI agents compete in an imperfect-information game inspired by "
        "the Harry Potter universe."
    )


def _render_session_controls() -> None:
    """Render session start/end buttons, turn controls, and spectator toggle."""
    active = st.session_state["session_active"]
    game_state = _get_game_state()
    game_over = game_state is not None and game_state.game_result is not None

    col_start, col_end, col_turn, col_auto, col_spectator = st.columns(
        [1, 1, 1, 1, 1]
    )

    with col_start:
        st.button(
            "🆕 Start New Game",
            on_click=_on_start_game,
            disabled=active,
            use_container_width=True,
        )

    with col_end:
        st.button(
            "🛑 End Game",
            on_click=_on_end_game,
            disabled=not active,
            use_container_width=True,
        )

    with col_turn:
        st.button(
            "⏭️ Next Turn",
            on_click=_on_next_turn,
            disabled=not active or game_over,
            use_container_width=True,
        )

    with col_auto:
        auto_label = "⏸️ Pause" if st.session_state.get("auto_play") else "▶️ Auto Play"
        st.button(
            auto_label,
            on_click=_on_toggle_auto_play,
            disabled=not active or game_over,
            use_container_width=True,
        )

    with col_spectator:
        st.toggle(
            "👁️ Spectator Mode",
            key="spectator_mode",
            help="Reveal hidden information: horcrux positions, decoys, and curses.",
        )


def _render_error() -> None:
    """Display the last error message, if any."""
    msg = st.session_state.get("error_message")
    if msg:
        st.error(msg)


def _render_debug() -> None:
    """Temporary debug panel — remove after troubleshooting."""
    with st.expander("🐛 Debug Info", expanded=False):
        st.write("session_active:", st.session_state.get("session_active"))
        st.write("game_state is None:", st.session_state.get("game_state") is None)
        st.write("engine is None:", st.session_state.get("engine") is None)
        st.write("error_message:", st.session_state.get("error_message"))
        gs = st.session_state.get("game_state")
        if gs is not None:
            st.write("session_id:", gs.session_id)
            st.write("turn_number:", gs.turn_number)
            st.write("locations count:", len(gs.locations))
            st.write("horcruxes placed:", sum(len(v) for v in gs.horcrux_placements.values()))


def _game_ended_overlay_html(state: GameState) -> str:
    """Return styled HTML for the game-ended overlay.

    Extracted as a pure function so it can be unit-tested without Streamlit.
    """
    result = state.game_result
    if result is None:
        return ""

    winner_emoji = "⚡" if result.winner == "harry" else "🐍"
    winner_name = "Harry" if result.winner == "harry" else "Voldemort"
    border_color = "#f59e0b" if result.winner == "harry" else "#22c55e"
    bg_color = "#f59e0b15" if result.winner == "harry" else "#22c55e15"

    return (
        f'<div style="border:2px solid {border_color};border-radius:12px;'
        f'background:{bg_color};padding:24px 32px;margin:12px 0;text-align:center;">'
        f'<div style="font-size:2.2rem;font-weight:800;margin-bottom:8px;">'
        f'{winner_emoji} {winner_name} Wins! {winner_emoji}</div>'
        f'<div style="font-size:1.1rem;color:#cbd5e1;line-height:1.8;">'
        f'🎯 Turns played: <b>{result.total_turns}</b> &nbsp;|&nbsp; '
        f'💀 Horcruxes destroyed: <b>{result.horcruxes_destroyed}/7</b> &nbsp;|&nbsp; '
        f'🪤 Decoys deployed: <b>{result.decoys_deployed}</b></div>'
        f'<div style="font-size:0.9rem;color:#94a3b8;margin-top:8px;">'
        f'{result.summary}</div>'
        f'</div>'
    )


def _render_game_ended_overlay(state: GameState) -> None:
    """Show a prominent overlay when the game has ended."""
    html = _game_ended_overlay_html(state)
    if html:
        st.markdown(html, unsafe_allow_html=True)

    # Re-enable the start button.
    st.session_state["session_active"] = False


def _turn_counter_html(state: GameState) -> str:
    """Return styled HTML for the turn counter.

    Extracted as a pure function so it can be unit-tested without Streamlit.
    """
    return (
        f'<div style="text-align:center;padding:10px 0 6px 0;">'
        f'<span style="font-size:1.6rem;font-weight:700;'
        f'color:#e2e8f0;letter-spacing:0.5px;">'
        f'⏳ Turn {state.turn_number} / {state.max_turns}'
        f'</span></div>'
    )


def _render_turn_counter(state: GameState) -> None:
    """Render a prominent turn counter at the top of the game panels."""
    st.markdown(_turn_counter_html(state), unsafe_allow_html=True)


def _render_game_panels(state: GameState) -> None:
    """Render the main game visualisation panels."""
    spectator = st.session_state["spectator_mode"]

    # Prominent turn counter at the very top.
    _render_turn_counter(state)

    # Show initial horcrux locations at the start of the game (spectator only).
    if state.turn_number <= 1 and state.horcrux_placements and spectator:
        _render_initial_horcrux_locations(state)

    # Status panel at the top of the game panels.
    render_status_panel(state)

    # Game board and belief map side by side.
    board_col, belief_col = st.columns([3, 2])

    with board_col:
        st.subheader("🗺️ Game Board")
        render_game_board(state, spectator_mode=spectator)

    with belief_col:
        st.subheader("🧠 Belief Map")
        render_belief_map(state)

    # Agent interactions section with history and graph tabs.
    st.subheader("⚔️ Agent Interactions")
    tab_history, tab_graph = st.tabs(["📜 History", "🕸️ Graph"])

    with tab_history:
        render_turn_history(state)

    with tab_graph:
        render_interaction_graph(state)


def _render_no_session() -> None:
    """Placeholder when no game session is active."""
    st.info("Press **Start New Game** to begin a Horcrux Hunt session.")
    render_default_status_panel()


def _render_initial_horcrux_locations(state: GameState) -> None:
    """Show the spectator where all Horcruxes are hidden at game start."""
    placements = state.horcrux_placements
    if not placements:
        return

    lines = []
    for loc_name, horcrux_ids in sorted(placements.items()):
        count = len(horcrux_ids)
        if count == 1:
            lines.append(f"• **{loc_name}** — 1 Horcrux")
        else:
            lines.append(f"• **{loc_name}** — {count} Horcruxes")

    total = sum(len(v) for v in placements.values())
    header = f"🏺 **Initial Horcrux Locations** ({total} Horcruxes across {len(placements)} locations)"
    content = "\n".join(lines)

    st.info(f"{header}\n\n{content}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Streamlit entry point."""
    _init_session_state()
    _render_header()

    # --- Top-level tab structure (Req 9.1) ---
    tab_game_play, tab_analytics = st.tabs(["Game Play", "Analytics Dashboard"])

    with tab_game_play:
        # Detect return to Game Play tab: resume auto-play if it was paused (Req 9.4)
        if st.session_state.get("auto_play_was_active", False):
            st.session_state["auto_play"] = True
            st.session_state["auto_play_was_active"] = False

        _render_session_controls()
        _render_error()
        _render_debug()

        state = _get_game_state()

        if state is None:
            _render_no_session()
        else:
            # If the game has ended, show the overlay.
            if state.game_result is not None:
                _render_game_ended_overlay(state)

            _render_game_panels(state)

            # Auto-play: execute the next turn and rerun.
            if (
                st.session_state.get("auto_play")
                and st.session_state["session_active"]
                and state.game_result is None
            ):
                time.sleep(_POLL_INTERVAL_SECONDS)
                _on_next_turn()
                st.rerun()

    with tab_analytics:
        # Pause auto-play when switching to analytics tab (Req 9.4)
        if st.session_state.get("auto_play", False):
            st.session_state["auto_play_was_active"] = True
            st.session_state["auto_play"] = False

        # Render analytics dashboard — works without active game session (Req 9.2)
        render_analytics_dashboard()


if __name__ == "__main__":
    main()
else:
    # Streamlit executes the module top-level on each rerun.
    main()
