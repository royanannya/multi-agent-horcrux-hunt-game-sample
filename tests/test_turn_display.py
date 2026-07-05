"""Unit tests for turn counter display and game end overlay in ui.app.

Tests the pure-function HTML generators (_turn_counter_html and
_game_ended_overlay_html) without requiring a running Streamlit server.

Requirements: 22.1, 22.2, 22.5
"""

from __future__ import annotations

from game_engine.models import (
    GameConfig,
    GameResult,
    GameState,
    Location,
)
from ui.app import _game_ended_overlay_html, _turn_counter_html


# ---------------------------------------------------------------------------
# Helper: build a minimal GameState for testing
# ---------------------------------------------------------------------------

def _make_state(
    turn_number: int = 1,
    max_turns: int = 50,
    game_result: GameResult | None = None,
) -> GameState:
    """Return a lightweight GameState with only the fields the display uses."""
    return GameState(
        session_id="test-session",
        config=GameConfig(),
        locations=[Location(name="Hogwarts"), Location(name="Diagon Alley")],
        adjacency={},
        horcrux_placements={},
        destroyed_horcruxes=[],
        decoy_placements={},
        cursed_locations={},
        protected_locations=set(),
        belief_map={},
        turn_number=turn_number,
        max_turns=max_turns,
        turn_history=[],
        harry_cooldowns={},
        voldemort_cooldowns={},
        voldemort_tool_usage={},
        total_decoys_deployed=0,
        harry_tools_used=set(),
        relocated_horcruxes=set(),
        harry_action_budget_remaining=1,
        voldemort_action_budget_remaining=2,
        game_result=game_result,
        created_at="2025-01-01T00:00:00Z",
        updated_at="2025-01-01T00:00:00Z",
        ttl=0,
    )


# ---------------------------------------------------------------------------
# _turn_counter_html
# ---------------------------------------------------------------------------

class TestTurnCounterHtml:
    """Validates: Requirements 22.2"""

    def test_displays_current_turn_and_max(self):
        state = _make_state(turn_number=5, max_turns=50)
        html = _turn_counter_html(state)
        assert "Turn 5 / 50" in html

    def test_turn_zero(self):
        state = _make_state(turn_number=0, max_turns=50)
        html = _turn_counter_html(state)
        assert "Turn 0 / 50" in html

    def test_last_turn(self):
        state = _make_state(turn_number=50, max_turns=50)
        html = _turn_counter_html(state)
        assert "Turn 50 / 50" in html

    def test_custom_max_turns(self):
        state = _make_state(turn_number=10, max_turns=100)
        html = _turn_counter_html(state)
        assert "Turn 10 / 100" in html

    def test_contains_prominent_styling(self):
        state = _make_state(turn_number=3, max_turns=50)
        html = _turn_counter_html(state)
        # Should have large font size for prominence
        assert "font-size:1.6rem" in html
        assert "font-weight:700" in html

    def test_contains_hourglass_emoji(self):
        state = _make_state(turn_number=1, max_turns=50)
        html = _turn_counter_html(state)
        assert "⏳" in html


# ---------------------------------------------------------------------------
# _game_ended_overlay_html
# ---------------------------------------------------------------------------

class TestGameEndedOverlayHtml:
    """Validates: Requirements 22.5"""

    def test_returns_empty_when_no_result(self):
        state = _make_state(game_result=None)
        assert _game_ended_overlay_html(state) == ""

    def test_harry_win_shows_winner(self):
        result = GameResult(
            winner="harry",
            total_turns=30,
            horcruxes_destroyed=7,
            decoys_deployed=3,
            summary="Harry found all horcruxes!",
        )
        state = _make_state(game_result=result)
        html = _game_ended_overlay_html(state)
        assert "Harry Wins!" in html
        assert "⚡" in html

    def test_voldemort_win_shows_winner(self):
        result = GameResult(
            winner="voldemort",
            total_turns=50,
            horcruxes_destroyed=4,
            decoys_deployed=5,
            summary="Voldemort survived the turn limit.",
        )
        state = _make_state(game_result=result)
        html = _game_ended_overlay_html(state)
        assert "Voldemort Wins!" in html
        assert "🐍" in html

    def test_includes_total_turns(self):
        result = GameResult(
            winner="harry",
            total_turns=25,
            horcruxes_destroyed=7,
            decoys_deployed=2,
            summary="Victory!",
        )
        state = _make_state(game_result=result)
        html = _game_ended_overlay_html(state)
        assert "25" in html
        assert "Turns played" in html

    def test_includes_horcruxes_destroyed(self):
        result = GameResult(
            winner="voldemort",
            total_turns=50,
            horcruxes_destroyed=3,
            decoys_deployed=4,
            summary="Time ran out.",
        )
        state = _make_state(game_result=result)
        html = _game_ended_overlay_html(state)
        assert "3/7" in html
        assert "Horcruxes destroyed" in html

    def test_includes_decoys_deployed(self):
        result = GameResult(
            winner="harry",
            total_turns=40,
            horcruxes_destroyed=7,
            decoys_deployed=5,
            summary="All destroyed.",
        )
        state = _make_state(game_result=result)
        html = _game_ended_overlay_html(state)
        assert "5" in html
        assert "Decoys deployed" in html

    def test_includes_summary_text(self):
        result = GameResult(
            winner="harry",
            total_turns=20,
            horcruxes_destroyed=7,
            decoys_deployed=1,
            summary="A swift victory for the Boy Who Lived.",
        )
        state = _make_state(game_result=result)
        html = _game_ended_overlay_html(state)
        assert "A swift victory for the Boy Who Lived." in html

    def test_harry_win_uses_gold_border(self):
        result = GameResult(
            winner="harry",
            total_turns=30,
            horcruxes_destroyed=7,
            decoys_deployed=2,
            summary="Done.",
        )
        state = _make_state(game_result=result)
        html = _game_ended_overlay_html(state)
        assert "#f59e0b" in html

    def test_voldemort_win_uses_green_border(self):
        result = GameResult(
            winner="voldemort",
            total_turns=50,
            horcruxes_destroyed=2,
            decoys_deployed=5,
            summary="Done.",
        )
        state = _make_state(game_result=result)
        html = _game_ended_overlay_html(state)
        assert "#22c55e" in html
