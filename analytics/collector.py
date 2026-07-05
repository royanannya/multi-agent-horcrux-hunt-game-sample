"""Analytics Collector for capturing game data during gameplay.

Integrates with the Game Engine to capture analytics data at two hook points:
- After each turn completes (turn detail)
- After a game ends (game summary + insights)

All writes are fire-and-forget via ThreadPoolExecutor to stay within the 50ms
latency budget. Failures are logged at WARNING level and never interrupt gameplay.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Optional

from analytics.insights import InsightsEngine
from analytics.models import GameSummary, InsightRecord, TurnDetail, _compute_ttl
from analytics.protocols import AnalyticsStoreProtocol
from game_engine.models import ActionRecord, GameResult, GameState, TurnRecord

logger = logging.getLogger(__name__)

# Maximum number of worker threads for async writes
_MAX_WORKERS = 4


class AnalyticsCollector:
    """Captures analytics data during gameplay and writes to the Analytics Store.

    All write operations are performed asynchronously via a ThreadPoolExecutor
    to ensure <50ms added latency to the game turn execution path. Exceptions
    are caught and logged at WARNING level — they never propagate to the caller.
    """

    def __init__(self, analytics_store: AnalyticsStoreProtocol) -> None:
        self._store = analytics_store
        self._insights_engine = InsightsEngine()
        self._executor = ThreadPoolExecutor(max_workers=_MAX_WORKERS)

    def shutdown(self, wait: bool = False) -> None:
        """Shut down the thread pool, releasing resources.

        Call this when the collector is no longer needed (e.g., when
        ending a game session or tearing down the application).

        Args:
            wait: If True, block until all pending writes complete.
        """
        self._executor.shutdown(wait=wait)

    def __del__(self) -> None:
        """Best-effort cleanup on garbage collection."""
        try:
            self._executor.shutdown(wait=False)
        except Exception:
            pass

    def record_turn(self, game_id: str, state: GameState, turn_record: TurnRecord) -> None:
        """Asynchronously write a TurnDetail record after a turn completes.

        Builds a TurnDetail from the turn_record and current game state,
        then submits the write to the thread pool. Handles agent forfeit
        turns (empty/partial actions still produce a TurnDetail).

        Args:
            game_id: The game session ID.
            state: The current game state after the turn.
            turn_record: The TurnRecord capturing all actions in this turn.
        """
        try:
            detail = self._build_turn_detail(game_id, state, turn_record)
            self._executor.submit(self._safe_write_turn_detail, detail)
        except Exception:
            logger.warning(
                "Failed to build TurnDetail for game_id=%s, turn=%d",
                game_id,
                turn_record.turn_number,
                exc_info=True,
            )

    def record_game_end(self, game_id: str, state: GameState, result: GameResult) -> None:
        """Asynchronously write GameSummary and compute/write all insights.

        Builds a GameSummary from the game state and result, computes all
        five insight types via InsightsEngine, and submits all writes to
        the thread pool.

        Args:
            game_id: The game session ID.
            state: The final game state.
            result: The GameResult with winner and aggregate stats.
        """
        try:
            summary = self._build_game_summary(game_id, state, result)
            self._executor.submit(self._safe_write_game_summary, summary)
        except Exception:
            logger.warning(
                "Failed to build GameSummary for game_id=%s",
                game_id,
                exc_info=True,
            )

        try:
            insights = self._insights_engine.compute_all_insights(game_id, state)
            for insight in insights:
                self._executor.submit(self._safe_write_insight, insight, game_id)
        except Exception:
            logger.warning(
                "Failed to compute insights for game_id=%s",
                game_id,
                exc_info=True,
            )

    # ------------------------------------------------------------------
    # Private: safe write methods (catch all exceptions, log at WARNING)
    # ------------------------------------------------------------------

    def _safe_write_turn_detail(self, detail: TurnDetail) -> None:
        """Write a TurnDetail, catching and logging any exception."""
        try:
            self._store.write_turn_detail(detail)
        except Exception:
            logger.warning(
                "Failed to write TurnDetail for game_id=%s, turn=%d",
                detail.game_id,
                detail.turn_number,
                exc_info=True,
            )

    def _safe_write_game_summary(self, summary: GameSummary) -> None:
        """Write a GameSummary, catching and logging any exception."""
        try:
            self._store.write_game_summary(summary)
        except Exception:
            logger.warning(
                "Failed to write GameSummary for game_id=%s",
                summary.game_id,
                exc_info=True,
            )

    def _safe_write_insight(self, insight: InsightRecord, game_id: str) -> None:
        """Write an InsightRecord, catching and logging any exception."""
        try:
            self._store.write_insight(insight)
        except Exception:
            logger.warning(
                "Failed to write insight '%s' for game_id=%s",
                insight.insight_type,
                game_id,
                exc_info=True,
            )

    # ------------------------------------------------------------------
    # Private: data model builders
    # ------------------------------------------------------------------

    def _build_turn_detail(
        self, game_id: str, state: GameState, turn_record: TurnRecord
    ) -> TurnDetail:
        """Build a TurnDetail from a TurnRecord and current game state.

        Handles agent forfeit turns where actions may be empty or partial.
        """
        now = datetime.now(timezone.utc).isoformat()
        ttl = _compute_ttl(now)

        # Convert ActionRecords to dicts for harry_actions
        harry_actions = [
            self._action_record_to_dict(action) for action in turn_record.harry_actions
        ]

        # Convert ActionRecords to dicts for voldemort_actions
        voldemort_actions = [
            self._action_record_to_dict(action) for action in turn_record.voldemort_actions
        ]

        # Count horcruxes destroyed this turn
        horcruxes_destroyed_this_turn = sum(
            1
            for action in turn_record.harry_actions
            if action.outcome == "destroyed"
        )

        # Count decoys deployed this turn
        decoys_deployed_this_turn = sum(
            1
            for action in turn_record.voldemort_actions
            if action.action_type == "deploy_decoy"
        )

        return TurnDetail(
            game_id=game_id,
            turn_number=turn_record.turn_number,
            harry_actions=harry_actions,
            voldemort_actions=voldemort_actions,
            turn_duration_seconds=round(turn_record.turn_duration, 6),
            harry_budget_remaining=state.harry_action_budget_remaining,
            voldemort_budget_remaining=state.voldemort_action_budget_remaining,
            horcruxes_destroyed_this_turn=horcruxes_destroyed_this_turn,
            decoys_deployed_this_turn=decoys_deployed_this_turn,
            timestamp=now,
            ttl=ttl,
        )

    def _build_game_summary(
        self, game_id: str, state: GameState, result: GameResult
    ) -> GameSummary:
        """Build a GameSummary from the final game state and result."""
        now = datetime.now(timezone.utc).isoformat()
        ttl = _compute_ttl(now)

        # Compute total game duration from all turn durations
        total_game_duration_seconds = sum(
            turn.turn_duration for turn in state.turn_history
        )

        # Get tools used (convert sets to sorted lists)
        harry_tools_used = sorted(state.harry_tools_used)
        voldemort_tools_used = sorted(
            tool for tool, count in state.voldemort_tool_usage.items() if count > 0
        )

        # Build game_config dict from the GameConfig dataclass
        game_config = {
            "num_locations": state.config.num_locations,
            "num_horcruxes": state.config.num_horcruxes,
            "max_horcruxes_per_location": state.config.max_horcruxes_per_location,
            "max_turns": state.config.max_turns,
            "max_decoys": state.config.max_decoys,
            "max_total_decoys": state.config.max_total_decoys,
            "max_cursed_locations": state.config.max_cursed_locations,
            "harry_action_budget": state.config.harry_action_budget,
            "voldemort_action_budget_even": state.config.voldemort_action_budget_even,
            "voldemort_action_budget_odd": state.config.voldemort_action_budget_odd,
            "agent_timeout_seconds": state.config.agent_timeout_seconds,
        }

        return GameSummary(
            game_id=game_id,
            winner=result.winner,
            total_turns=result.total_turns,
            horcruxes_destroyed=result.horcruxes_destroyed,
            decoys_deployed=result.decoys_deployed,
            total_game_duration_seconds=round(total_game_duration_seconds, 6),
            harry_tools_used=harry_tools_used,
            voldemort_tools_used=voldemort_tools_used,
            created_at=now,
            game_config=game_config,
            ttl=ttl,
        )

    @staticmethod
    def _action_record_to_dict(action: ActionRecord) -> dict:
        """Convert an ActionRecord to a dict for TurnDetail storage.

        Omits None values to comply with serialization rules.
        """
        result: dict = {
            "agent": action.agent,
            "action_type": action.action_type,
            "outcome": action.outcome,
        }
        if action.tool_name is not None:
            result["tool_name"] = action.tool_name
        if action.target_location is not None:
            result["target_location"] = action.target_location
        if action.target_locations is not None:
            result["target_locations"] = action.target_locations
        if action.details is not None:
            result["details"] = action.details
        return result
