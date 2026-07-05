"""Unit tests for the AnalyticsCollector class."""

from __future__ import annotations

import time
from unittest.mock import MagicMock, patch

import pytest

from analytics.collector import AnalyticsCollector
from analytics.models import GameSummary, InsightRecord, TurnDetail
from game_engine.models import (
    ActionRecord,
    GameConfig,
    GameResult,
    GameState,
    Location,
    TurnRecord,
)


def _make_game_state(
    session_id: str = "test-game-001",
    turn_number: int = 3,
    turn_history: list | None = None,
    harry_tools_used: set | None = None,
    voldemort_tool_usage: dict | None = None,
    total_decoys_deployed: int = 2,
) -> GameState:
    """Create a minimal GameState for testing."""
    locations = [Location(name=f"Location_{i}") for i in range(5)]
    config = GameConfig(num_locations=5, num_horcruxes=3, max_turns=50)

    if turn_history is None:
        turn_history = []
    if harry_tools_used is None:
        harry_tools_used = set()
    if voldemort_tool_usage is None:
        voldemort_tool_usage = {}

    return GameState(
        session_id=session_id,
        config=config,
        locations=locations,
        adjacency={loc.name: [] for loc in locations},
        horcrux_placements={"Location_0": ["h1"], "Location_2": ["h2"]},
        destroyed_horcruxes=["h3"],
        decoy_placements={},
        cursed_locations={},
        protected_locations=set(),
        belief_map={loc.name: 0.2 for loc in locations},
        turn_number=turn_number,
        max_turns=50,
        turn_history=turn_history,
        harry_cooldowns={},
        voldemort_cooldowns={},
        voldemort_tool_usage=voldemort_tool_usage,
        total_decoys_deployed=total_decoys_deployed,
        harry_tools_used=harry_tools_used,
        relocated_horcruxes=set(),
        harry_action_budget_remaining=1,
        voldemort_action_budget_remaining=2,
        game_result=None,
        created_at="2024-01-01T00:00:00+00:00",
        updated_at="2024-01-01T00:01:00+00:00",
        ttl=1704067200,
    )


def _make_turn_record(
    turn_number: int = 1,
    harry_actions: list | None = None,
    voldemort_actions: list | None = None,
    turn_duration: float = 2.5,
) -> TurnRecord:
    """Create a TurnRecord for testing."""
    if harry_actions is None:
        harry_actions = [
            ActionRecord(
                agent="harry",
                action_type="search",
                target_location="Location_0",
                outcome="hit",
            )
        ]
    if voldemort_actions is None:
        voldemort_actions = [
            ActionRecord(
                agent="voldemort",
                action_type="protect",
                target_location="Location_2",
                outcome="protected",
            )
        ]
    return TurnRecord(
        turn_number=turn_number,
        harry_actions=harry_actions,
        voldemort_actions=voldemort_actions,
        turn_duration=turn_duration,
    )


class TestRecordTurn:
    """Tests for AnalyticsCollector.record_turn()."""

    def test_record_turn_writes_turn_detail(self):
        """record_turn should submit a TurnDetail write to the store."""
        mock_store = MagicMock()
        collector = AnalyticsCollector(mock_store)

        turn_record = _make_turn_record(turn_number=1)
        state = _make_game_state(turn_history=[turn_record])

        collector.record_turn("test-game-001", state, turn_record)

        # Wait for the async write to complete
        collector._executor.shutdown(wait=True)

        mock_store.write_turn_detail.assert_called_once()
        detail = mock_store.write_turn_detail.call_args[0][0]
        assert isinstance(detail, TurnDetail)
        assert detail.game_id == "test-game-001"
        assert detail.turn_number == 1
        assert len(detail.harry_actions) == 1
        assert detail.harry_actions[0]["action_type"] == "search"
        assert detail.harry_actions[0]["outcome"] == "hit"

    def test_record_turn_handles_forfeit_empty_actions(self):
        """record_turn should handle agent forfeit with empty actions."""
        mock_store = MagicMock()
        collector = AnalyticsCollector(mock_store)

        # Forfeit turn: no actions
        turn_record = TurnRecord(
            turn_number=5,
            harry_actions=[],
            voldemort_actions=[],
            turn_duration=0.0,
        )
        state = _make_game_state(turn_number=5)

        collector.record_turn("test-game-001", state, turn_record)
        collector._executor.shutdown(wait=True)

        mock_store.write_turn_detail.assert_called_once()
        detail = mock_store.write_turn_detail.call_args[0][0]
        assert detail.harry_actions == []
        assert detail.voldemort_actions == []
        assert detail.turn_duration_seconds == 0.0

    def test_record_turn_handles_forfeit_partial_actions(self):
        """record_turn should handle agent forfeit with partial actions (one agent only)."""
        mock_store = MagicMock()
        collector = AnalyticsCollector(mock_store)

        # Partial forfeit: Harry timed out, Voldemort acted
        turn_record = TurnRecord(
            turn_number=3,
            harry_actions=[],
            voldemort_actions=[
                ActionRecord(
                    agent="voldemort",
                    action_type="protect",
                    target_location="Location_2",
                    outcome="protected",
                )
            ],
            turn_duration=30.0,  # timeout duration
        )
        state = _make_game_state(turn_number=3)

        collector.record_turn("test-game-001", state, turn_record)
        collector._executor.shutdown(wait=True)

        mock_store.write_turn_detail.assert_called_once()
        detail = mock_store.write_turn_detail.call_args[0][0]
        assert isinstance(detail, TurnDetail)
        assert detail.turn_number == 3
        assert detail.harry_actions == []
        assert len(detail.voldemort_actions) == 1
        assert detail.turn_duration_seconds == 30.0

    def test_record_turn_counts_horcruxes_destroyed(self):
        """record_turn should count horcruxes destroyed this turn."""
        mock_store = MagicMock()
        collector = AnalyticsCollector(mock_store)

        turn_record = _make_turn_record(
            harry_actions=[
                ActionRecord(
                    agent="harry",
                    action_type="destroy",
                    target_location="Location_0",
                    outcome="destroyed",
                ),
            ]
        )
        state = _make_game_state()

        collector.record_turn("test-game-001", state, turn_record)
        collector._executor.shutdown(wait=True)

        detail = mock_store.write_turn_detail.call_args[0][0]
        assert detail.horcruxes_destroyed_this_turn == 1

    def test_record_turn_counts_decoys_deployed(self):
        """record_turn should count decoys deployed this turn."""
        mock_store = MagicMock()
        collector = AnalyticsCollector(mock_store)

        turn_record = _make_turn_record(
            voldemort_actions=[
                ActionRecord(
                    agent="voldemort",
                    action_type="deploy_decoy",
                    target_location="Location_1",
                    outcome="deployed",
                ),
                ActionRecord(
                    agent="voldemort",
                    action_type="deploy_decoy",
                    target_location="Location_3",
                    outcome="deployed",
                ),
            ]
        )
        state = _make_game_state()

        collector.record_turn("test-game-001", state, turn_record)
        collector._executor.shutdown(wait=True)

        detail = mock_store.write_turn_detail.call_args[0][0]
        assert detail.decoys_deployed_this_turn == 2

    def test_record_turn_never_raises_on_store_failure(self):
        """record_turn should never raise even if the store write fails."""
        mock_store = MagicMock()
        mock_store.write_turn_detail.side_effect = RuntimeError("DynamoDB error")
        collector = AnalyticsCollector(mock_store)

        turn_record = _make_turn_record()
        state = _make_game_state()

        # Should not raise
        collector.record_turn("test-game-001", state, turn_record)
        collector._executor.shutdown(wait=True)

    def test_record_turn_latency_under_50ms(self):
        """record_turn should return in under 50ms (fire-and-forget)."""
        mock_store = MagicMock()
        # Simulate a slow write
        mock_store.write_turn_detail.side_effect = lambda _: time.sleep(0.5)
        collector = AnalyticsCollector(mock_store)

        turn_record = _make_turn_record()
        state = _make_game_state()

        start = time.perf_counter()
        collector.record_turn("test-game-001", state, turn_record)
        elapsed_ms = (time.perf_counter() - start) * 1000

        assert elapsed_ms < 50, f"record_turn took {elapsed_ms:.1f}ms, expected <50ms"

        # Cleanup
        collector._executor.shutdown(wait=True)


class TestRecordGameEnd:
    """Tests for AnalyticsCollector.record_game_end()."""

    def test_record_game_end_writes_summary_and_insights(self):
        """record_game_end should write a GameSummary and 5 InsightRecords."""
        mock_store = MagicMock()
        collector = AnalyticsCollector(mock_store)

        turn_record = _make_turn_record()
        state = _make_game_state(
            turn_history=[turn_record],
            harry_tools_used={"dumbledore", "hermione"},
            voldemort_tool_usage={"snape": 1, "bellatrix": 2},
        )
        result = GameResult(
            winner="harry",
            total_turns=1,
            horcruxes_destroyed=3,
            decoys_deployed=2,
            summary="Harry wins!",
        )

        collector.record_game_end("test-game-001", state, result)
        collector._executor.shutdown(wait=True)

        # Should write 1 summary + 5 insights = 6 total writes
        mock_store.write_game_summary.assert_called_once()
        assert mock_store.write_insight.call_count == 5

        summary = mock_store.write_game_summary.call_args[0][0]
        assert isinstance(summary, GameSummary)
        assert summary.game_id == "test-game-001"
        assert summary.winner == "harry"
        assert summary.total_turns == 1
        assert summary.horcruxes_destroyed == 3
        assert summary.decoys_deployed == 2

    def test_record_game_end_never_raises_on_store_failure(self):
        """record_game_end should never raise even if the store fails."""
        mock_store = MagicMock()
        mock_store.write_game_summary.side_effect = RuntimeError("DynamoDB error")
        mock_store.write_insight.side_effect = RuntimeError("DynamoDB error")
        collector = AnalyticsCollector(mock_store)

        state = _make_game_state(turn_history=[_make_turn_record()])
        result = GameResult(
            winner="voldemort",
            total_turns=50,
            horcruxes_destroyed=5,
            decoys_deployed=10,
            summary="Voldemort wins!",
        )

        # Should not raise
        collector.record_game_end("test-game-001", state, result)
        collector._executor.shutdown(wait=True)

    def test_record_game_end_latency_under_50ms(self):
        """record_game_end should return in under 50ms (fire-and-forget)."""
        mock_store = MagicMock()
        mock_store.write_game_summary.side_effect = lambda _: time.sleep(0.5)
        mock_store.write_insight.side_effect = lambda _: time.sleep(0.5)
        collector = AnalyticsCollector(mock_store)

        state = _make_game_state(turn_history=[_make_turn_record()])
        result = GameResult(
            winner="harry",
            total_turns=1,
            horcruxes_destroyed=7,
            decoys_deployed=0,
            summary="Harry wins!",
        )

        start = time.perf_counter()
        collector.record_game_end("test-game-001", state, result)
        elapsed_ms = (time.perf_counter() - start) * 1000

        assert elapsed_ms < 50, f"record_game_end took {elapsed_ms:.1f}ms, expected <50ms"

        # Cleanup
        collector._executor.shutdown(wait=True)

    def test_record_game_end_summary_has_correct_tools(self):
        """record_game_end should correctly populate tools used lists."""
        mock_store = MagicMock()
        collector = AnalyticsCollector(mock_store)

        state = _make_game_state(
            turn_history=[_make_turn_record()],
            harry_tools_used={"dumbledore", "ron", "neville"},
            voldemort_tool_usage={"snape": 2, "draco": 1, "bellatrix": 0},
        )
        result = GameResult(
            winner="harry",
            total_turns=1,
            horcruxes_destroyed=7,
            decoys_deployed=0,
            summary="Harry wins!",
        )

        collector.record_game_end("test-game-001", state, result)
        collector._executor.shutdown(wait=True)

        summary = mock_store.write_game_summary.call_args[0][0]
        assert summary.harry_tools_used == ["dumbledore", "neville", "ron"]
        assert summary.voldemort_tools_used == ["draco", "snape"]

    def test_record_game_end_computes_total_duration(self):
        """record_game_end should sum all turn durations for total_game_duration_seconds."""
        mock_store = MagicMock()
        collector = AnalyticsCollector(mock_store)

        turns = [
            _make_turn_record(turn_number=1, turn_duration=1.5),
            _make_turn_record(turn_number=2, turn_duration=2.3),
            _make_turn_record(turn_number=3, turn_duration=0.8),
        ]
        state = _make_game_state(turn_history=turns)
        result = GameResult(
            winner="harry",
            total_turns=3,
            horcruxes_destroyed=7,
            decoys_deployed=0,
            summary="Harry wins!",
        )

        collector.record_game_end("test-game-001", state, result)
        collector._executor.shutdown(wait=True)

        summary = mock_store.write_game_summary.call_args[0][0]
        assert abs(summary.total_game_duration_seconds - 4.6) < 0.001

    def test_record_game_end_writes_all_five_insight_types(self):
        """record_game_end should write exactly the 5 required insight types."""
        mock_store = MagicMock()
        collector = AnalyticsCollector(mock_store)

        state = _make_game_state(turn_history=[_make_turn_record()])
        result = GameResult(
            winner="harry",
            total_turns=1,
            horcruxes_destroyed=3,
            decoys_deployed=2,
            summary="Harry wins!",
        )

        collector.record_game_end("test-game-001", state, result)
        collector._executor.shutdown(wait=True)

        # Collect all insight types written
        insight_types = set()
        for call in mock_store.write_insight.call_args_list:
            insight = call[0][0]
            assert isinstance(insight, InsightRecord)
            insight_types.add(insight.insight_type)

        expected_types = {
            "agent_efficiency",
            "location_heatmap",
            "tool_effectiveness",
            "decision_patterns",
            "game_momentum",
        }
        assert insight_types == expected_types

    def test_record_game_end_summary_still_written_when_insight_write_fails(self):
        """GameSummary should still be written even if insight writes fail."""
        mock_store = MagicMock()
        mock_store.write_insight.side_effect = RuntimeError("Insight write failed")
        collector = AnalyticsCollector(mock_store)

        state = _make_game_state(turn_history=[_make_turn_record()])
        result = GameResult(
            winner="harry",
            total_turns=1,
            horcruxes_destroyed=7,
            decoys_deployed=0,
            summary="Harry wins!",
        )

        collector.record_game_end("test-game-001", state, result)
        collector._executor.shutdown(wait=True)

        # Summary should still be written successfully
        mock_store.write_game_summary.assert_called_once()
        summary = mock_store.write_game_summary.call_args[0][0]
        assert summary.game_id == "test-game-001"
        assert summary.winner == "harry"


class TestActionRecordToDict:
    """Tests for the _action_record_to_dict static method."""

    def test_omits_none_values(self):
        """Should omit None values from the dict."""
        action = ActionRecord(
            agent="harry",
            action_type="search",
            target_location="Location_0",
            outcome="hit",
            tool_name=None,
            target_locations=None,
            details=None,
        )
        result = AnalyticsCollector._action_record_to_dict(action)
        assert "tool_name" not in result
        assert "target_locations" not in result
        assert "details" not in result
        assert result["agent"] == "harry"
        assert result["action_type"] == "search"
        assert result["target_location"] == "Location_0"
        assert result["outcome"] == "hit"

    def test_includes_non_none_optional_values(self):
        """Should include optional values when they are not None."""
        action = ActionRecord(
            agent="harry",
            action_type="tool",
            tool_name="dumbledore",
            target_location="Location_1",
            target_locations=["Location_1", "Location_2"],
            outcome="cluster_hit",
            details="Found cluster",
        )
        result = AnalyticsCollector._action_record_to_dict(action)
        assert result["tool_name"] == "dumbledore"
        assert result["target_locations"] == ["Location_1", "Location_2"]
        assert result["details"] == "Found cluster"
