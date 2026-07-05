"""Tests for WinLossEvaluator."""

from __future__ import annotations

import pytest

from game_engine.evaluator import WinLossEvaluator
from game_engine.models import (
    ActionRecord,
    GameConfig,
    GameState,
    Location,
    TurnRecord,
)


# ---------------------------------------------------------------------------
# Helpers — use shared fixture from conftest.py
# ---------------------------------------------------------------------------

from tests.conftest import make_game_state as _make_state


evaluator = WinLossEvaluator()


# ===================================================================
# check_harry_victory
# ===================================================================

class TestCheckHarryVictory:
    """Harry wins when all 7 horcruxes are destroyed."""

    def test_all_horcruxes_destroyed(self):
        state = _make_state(
            destroyed_horcruxes=[f"h{i}" for i in range(7)],
        )
        assert evaluator.check_harry_victory(state) is True

    def test_six_horcruxes_destroyed(self):
        state = _make_state(
            destroyed_horcruxes=[f"h{i}" for i in range(6)],
        )
        assert evaluator.check_harry_victory(state) is False

    def test_no_horcruxes_destroyed(self):
        state = _make_state(destroyed_horcruxes=[])
        assert evaluator.check_harry_victory(state) is False

    def test_more_than_seven_still_counts(self):
        """Edge case: if somehow more than 7 are recorded, still True."""
        state = _make_state(
            destroyed_horcruxes=[f"h{i}" for i in range(8)],
        )
        assert evaluator.check_harry_victory(state) is True


# ===================================================================
# check_voldemort_victory
# ===================================================================

class TestCheckVoldemortVictory:
    """Voldemort wins when turn limit reached with horcruxes remaining."""

    def test_turn_limit_reached_with_remaining(self):
        state = _make_state(
            turn_number=50,
            max_turns=50,
            destroyed_horcruxes=["h1", "h2"],
        )
        assert evaluator.check_voldemort_victory(state) is True

    def test_turn_limit_not_reached(self):
        state = _make_state(
            turn_number=25,
            max_turns=50,
            destroyed_horcruxes=["h1"],
        )
        assert evaluator.check_voldemort_victory(state) is False

    def test_turn_limit_reached_but_all_destroyed(self):
        """If all horcruxes are destroyed at the turn limit, Harry wins."""
        state = _make_state(
            turn_number=50,
            max_turns=50,
            destroyed_horcruxes=[f"h{i}" for i in range(7)],
        )
        assert evaluator.check_voldemort_victory(state) is False

    def test_turn_limit_exceeded(self):
        """Turn number beyond max_turns still triggers Voldemort win."""
        state = _make_state(
            turn_number=55,
            max_turns=50,
            destroyed_horcruxes=["h1"],
        )
        assert evaluator.check_voldemort_victory(state) is True


# ===================================================================
# get_game_result
# ===================================================================

class TestGetGameResult:
    """get_game_result returns GameResult or None."""

    def test_returns_none_when_game_continues(self):
        state = _make_state(
            turn_number=10,
            max_turns=50,
            destroyed_horcruxes=["h1", "h2"],
        )
        assert evaluator.get_game_result(state) is None

    def test_harry_victory_result(self):
        state = _make_state(
            turn_number=30,
            destroyed_horcruxes=[f"h{i}" for i in range(7)],
        )
        result = evaluator.get_game_result(state)
        assert result is not None
        assert result.winner == "harry"
        assert result.total_turns == 30
        assert result.horcruxes_destroyed == 7
        assert "Harry" in result.summary

    def test_voldemort_victory_result(self):
        state = _make_state(
            turn_number=50,
            max_turns=50,
            destroyed_horcruxes=["h1", "h2", "h3"],
        )
        result = evaluator.get_game_result(state)
        assert result is not None
        assert result.winner == "voldemort"
        assert result.total_turns == 50
        assert result.horcruxes_destroyed == 3
        assert "Voldemort" in result.summary

    def test_harry_wins_on_final_turn(self):
        """If all horcruxes destroyed on the last turn, Harry wins (not Voldemort)."""
        state = _make_state(
            turn_number=50,
            max_turns=50,
            destroyed_horcruxes=[f"h{i}" for i in range(7)],
        )
        result = evaluator.get_game_result(state)
        assert result is not None
        assert result.winner == "harry"

    def test_decoys_deployed_counted_from_history(self):
        """Decoy count should reflect deploy_decoy and draco actions."""
        history = [
            TurnRecord(
                turn_number=1,
                voldemort_actions=[
                    ActionRecord(
                        agent="voldemort",
                        action_type="deploy_decoy",
                        target_location="loc_0",
                        outcome="decoy_deployed",
                    ),
                    ActionRecord(
                        agent="voldemort",
                        action_type="tool",
                        tool_name="draco",
                        target_locations=["loc_1", "loc_2"],
                        outcome="draco_deployed",
                    ),
                ],
            ),
        ]
        state = _make_state(
            turn_number=50,
            max_turns=50,
            destroyed_horcruxes=["h1"],
            turn_history=history,
            total_decoys_deployed=3,
        )
        result = evaluator.get_game_result(state)
        assert result is not None
        # 1 deploy_decoy + 2 from draco = 3 (tracked by state.total_decoys_deployed)
        assert result.decoys_deployed == 3
