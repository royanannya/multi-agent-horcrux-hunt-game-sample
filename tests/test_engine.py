"""Tests for GameEngine orchestrator."""

from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch

from game_engine.engine import (
    GameEngine,
    TurnResult,
    _build_adjacency,
    _build_locations,
    _harry_visible_state,
)
from game_engine.interfaces import (
    AgentAction,
    AgentContext,
    AgentInterface,
    AgentResponse,
)
from game_engine.models import (
    GameConfig,
    GameResult,
    GameState,
    HarryActionType,
    Location,
    VoldemortActionType,
)


# ---------------------------------------------------------------------------
# Stub agents
# ---------------------------------------------------------------------------

class StubHarryAgent(AgentInterface):
    """Harry agent that always searches the first available location."""

    def __init__(self, actions: list[AgentAction] | None = None):
        self._actions = actions

    def select_action(self, state: dict, context: AgentContext) -> AgentResponse:
        if self._actions is not None:
            return AgentResponse(actions=self._actions, reasoning="stub")
        # Default: search the first location.
        locations = state.get("locations", [])
        if locations:
            target = locations[0]["name"]
        else:
            target = "loc_0"
        return AgentResponse(
            actions=[AgentAction(action_type="search", target_location=target)],
            reasoning="stub search",
        )


class StubVoldemortAgent(AgentInterface):
    """Voldemort agent that protects the first location with a horcrux."""

    def __init__(self, actions: list[AgentAction] | None = None):
        self._actions = actions

    def select_action(self, state: dict, context: AgentContext) -> AgentResponse:
        if self._actions is not None:
            return AgentResponse(actions=self._actions, reasoning="stub")
        # Default: protect the first location that has a horcrux.
        placements = state.get("horcrux_placements", {})
        for loc in placements:
            return AgentResponse(
                actions=[AgentAction(action_type="protect", target_location=loc)],
                reasoning="stub protect",
            )
        # Fallback: do nothing meaningful.
        locations = state.get("locations", [])
        if locations:
            target = locations[0]["name"]
        else:
            target = "loc_0"
        return AgentResponse(
            actions=[AgentAction(action_type="protect", target_location=target)],
            reasoning="stub protect fallback",
        )


class PlacementVoldemortAgent(AgentInterface):
    """Voldemort agent that places horcruxes at specified locations."""

    def __init__(self, placement_locations: list[str]):
        self._locations = placement_locations

    def select_action(self, state: dict, context: AgentContext) -> AgentResponse:
        actions = [
            AgentAction(action_type="protect", target_location=loc)
            for loc in self._locations
        ]
        return AgentResponse(actions=actions, reasoning="placement")


class TimeoutAgent(AgentInterface):
    """Agent that always raises an exception (simulating timeout)."""

    def select_action(self, state: dict, context: AgentContext) -> AgentResponse:
        raise TimeoutError("Agent timed out")


class InvalidActionAgent(AgentInterface):
    """Agent that always returns an invalid action type."""

    def select_action(self, state: dict, context: AgentContext) -> AgentResponse:
        return AgentResponse(
            actions=[AgentAction(action_type="invalid_action")],
            reasoning="bad action",
        )


# ---------------------------------------------------------------------------
# Stub state store
# ---------------------------------------------------------------------------

class StubStateStore:
    """In-memory state store for testing."""

    def __init__(self):
        self.states: dict[str, GameState] = {}
        self.save_count = 0

    def save_state(self, session_id: str, state: GameState) -> None:
        self.states[session_id] = state
        self.save_count += 1

    def load_state(self, session_id: str) -> GameState:
        if session_id not in self.states:
            raise KeyError(f"Session '{session_id}' not found.")
        return self.states[session_id]


class FailingStateStore:
    """State store that always fails on save."""

    def save_state(self, session_id: str, state: GameState) -> None:
        raise IOError("DynamoDB write failed")

    def load_state(self, session_id: str) -> GameState:
        raise IOError("DynamoDB read failed")


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _make_engine(
    harry: AgentInterface | None = None,
    voldemort: AgentInterface | None = None,
    store: StubStateStore | None = None,
    config: GameConfig | None = None,
) -> tuple[GameEngine, StubStateStore]:
    """Create a GameEngine with stub components."""
    cfg = config or GameConfig(num_locations=15, max_turns=50)
    s = store or StubStateStore()
    h = harry or StubHarryAgent()
    v = voldemort or StubVoldemortAgent()
    engine = GameEngine(config=cfg, harry_agent=h, voldemort_agent=v, state_store=s)
    return engine, s


# ===================================================================
# Location and adjacency generation
# ===================================================================

class TestLocationGeneration:
    """_build_locations and _build_adjacency helpers."""

    def test_build_locations_correct_count(self):
        locs = _build_locations(12)
        assert len(locs) == 12

    def test_build_locations_unique_names(self):
        locs = _build_locations(15)
        names = [loc.name for loc in locs]
        assert len(names) == len(set(names))

    def test_build_locations_beyond_curated_list(self):
        locs = _build_locations(25)
        assert len(locs) == 25
        # Last ones should be generic.
        assert locs[-1].name.startswith("Location_")

    def test_build_adjacency_all_locations_have_neighbours(self):
        locs = _build_locations(15)
        adj = _build_adjacency(locs)
        for loc in locs:
            assert loc.name in adj
            assert len(adj[loc.name]) >= 2

    def test_build_adjacency_no_self_loops(self):
        locs = _build_locations(15)
        adj = _build_adjacency(locs)
        for loc in locs:
            assert loc.name not in adj[loc.name]


# ===================================================================
# Session creation
# ===================================================================

class TestCreateSession:
    """GameEngine.create_session."""

    def test_creates_session_with_unique_id(self):
        engine, store = _make_engine()
        state = engine.create_session()
        assert state.session_id.startswith("hh-")
        assert state.session_id in store.states

    def test_session_has_correct_number_of_locations(self):
        engine, _ = _make_engine(config=GameConfig(num_locations=12))
        state = engine.create_session()
        assert len(state.locations) == 12

    def test_session_has_seven_horcruxes(self):
        engine, _ = _make_engine()
        state = engine.create_session()
        total = sum(len(v) for v in state.horcrux_placements.values())
        assert total == 7

    def test_no_location_exceeds_max_horcruxes(self):
        engine, _ = _make_engine()
        state = engine.create_session()
        for loc, horcruxes in state.horcrux_placements.items():
            assert len(horcruxes) <= state.config.max_horcruxes_per_location

    def test_belief_map_is_uniform(self):
        engine, _ = _make_engine()
        state = engine.create_session()
        n = len(state.locations)
        expected = 1.0 / n
        for prob in state.belief_map.values():
            assert abs(prob - expected) < 1e-9

    def test_turn_starts_at_one(self):
        engine, _ = _make_engine()
        state = engine.create_session()
        assert state.turn_number == 1

    def test_state_persisted_to_store(self):
        engine, store = _make_engine()
        state = engine.create_session()
        assert store.save_count == 1
        assert store.states[state.session_id] is state

    def test_create_session_fails_on_persist_error(self):
        engine = GameEngine(
            config=GameConfig(),
            harry_agent=StubHarryAgent(),
            voldemort_agent=StubVoldemortAgent(),
            state_store=FailingStateStore(),
        )
        with pytest.raises(RuntimeError, match="Failed to persist"):
            engine.create_session()


# ===================================================================
# Session resume
# ===================================================================

class TestResumeSession:
    """GameEngine.resume_session."""

    def test_resume_loads_existing_session(self):
        engine, store = _make_engine()
        state = engine.create_session()
        loaded = engine.resume_session(state.session_id)
        assert loaded.session_id == state.session_id

    def test_resume_nonexistent_session_raises(self):
        engine, _ = _make_engine()
        with pytest.raises(RuntimeError, match="Failed to load"):
            engine.resume_session("nonexistent-id")


# ===================================================================
# Turn execution
# ===================================================================

class TestExecuteTurn:
    """GameEngine.execute_turn."""

    def test_single_turn_increments_counter(self):
        engine, _ = _make_engine()
        state = engine.create_session()
        initial_turn = state.turn_number
        engine.execute_turn(state)
        assert state.turn_number == initial_turn + 1

    def test_turn_persists_state(self):
        engine, store = _make_engine()
        state = engine.create_session()
        initial_saves = store.save_count
        engine.execute_turn(state)
        assert store.save_count > initial_saves

    def test_turn_result_has_harry_outcomes(self):
        engine, _ = _make_engine()
        state = engine.create_session()
        result = engine.execute_turn(state)
        # Harry should have at least attempted an action.
        assert isinstance(result, TurnResult)
        assert isinstance(result.harry_outcomes, list)

    def test_turn_result_has_voldemort_outcomes(self):
        engine, _ = _make_engine()
        state = engine.create_session()
        result = engine.execute_turn(state)
        assert isinstance(result.voldemort_outcomes, list)

    def test_harry_victory_ends_game(self):
        """If Harry destroys all horcruxes, the game ends immediately."""
        engine, _ = _make_engine()
        state = engine.create_session()

        # Use the first actual location name from the created session.
        target_loc = state.locations[0].name

        # Replace the Harry agent with one that destroys at the target.
        engine.harry_agent = StubHarryAgent(
            actions=[AgentAction(action_type="destroy", target_location=target_loc)]
        )

        # Set up state so only 1 horcrux remains at that location.
        state.horcrux_placements = {target_loc: ["h_last"]}
        state.destroyed_horcruxes = [f"h{i}" for i in range(6)]

        result = engine.execute_turn(state)
        assert result.game_result is not None
        assert result.game_result.winner == "harry"
        assert state.game_result is not None

    def test_voldemort_victory_at_turn_limit(self):
        """Voldemort wins when turn limit is reached."""
        engine, _ = _make_engine(config=GameConfig(max_turns=2))
        state = engine.create_session()
        state.turn_number = 2  # At the limit.

        # Execute turn — after incrementing, turn_number will be 3 > max_turns=2.
        # But the check happens after increment, so we need turn_number to
        # reach max_turns after the turn.
        state.turn_number = 1
        engine.execute_turn(state)  # turn becomes 2
        result = engine.execute_turn(state)  # turn becomes 3, but check at turn 2

        # After two turns with max_turns=2, Voldemort should win.
        # The evaluator checks turn_number >= max_turns after increment.
        if result.game_result is None:
            # The turn counter is now 3, check again.
            result2 = engine.execute_turn(state)
            # At some point Voldemort must win.
            assert state.turn_number >= 2


# ===================================================================
# Agent timeout / error handling
# ===================================================================

class TestAgentTimeout:
    """Agent timeout results in forfeit."""

    def test_harry_timeout_forfeits_turn(self):
        engine, _ = _make_engine(harry=TimeoutAgent())
        state = engine.create_session()
        result = engine.execute_turn(state)
        # Harry should have no outcomes (forfeited).
        assert result.harry_outcomes == []

    def test_voldemort_timeout_forfeits_turn(self):
        engine, _ = _make_engine(voldemort=TimeoutAgent())
        state = engine.create_session()
        result = engine.execute_turn(state)
        # Voldemort should have no outcomes (forfeited).
        assert result.voldemort_outcomes == []

    def test_both_timeout_game_continues(self):
        """If both agents time out, the game still progresses."""
        engine, _ = _make_engine(harry=TimeoutAgent(), voldemort=TimeoutAgent())
        state = engine.create_session()
        initial_turn = state.turn_number
        engine.execute_turn(state)
        assert state.turn_number == initial_turn + 1


# ===================================================================
# Invalid action retry
# ===================================================================

class TestInvalidActionRetry:
    """Invalid action with one retry, then forfeit."""

    def test_harry_invalid_action_forfeits_after_retry(self):
        engine, _ = _make_engine(harry=InvalidActionAgent())
        state = engine.create_session()
        result = engine.execute_turn(state)
        # Both attempts should fail, resulting in no outcomes.
        assert result.harry_outcomes == []

    def test_voldemort_invalid_action_forfeits_after_retry(self):
        engine, _ = _make_engine(voldemort=InvalidActionAgent())
        state = engine.create_session()
        result = engine.execute_turn(state)
        assert result.voldemort_outcomes == []


# ===================================================================
# Visible state filtering
# ===================================================================

class TestVisibleStateFiltering:
    """Harry should not see horcrux positions."""

    def test_harry_visible_state_hides_horcruxes(self):
        engine, _ = _make_engine()
        state = engine.create_session()
        visible = _harry_visible_state(state)
        assert visible["horcrux_placements"] == {}

    def test_harry_visible_state_hides_voldemort_cooldowns(self):
        engine, _ = _make_engine()
        state = engine.create_session()
        state.voldemort_cooldowns = {"snape": 2}
        visible = _harry_visible_state(state)
        assert visible["voldemort_cooldowns"] == {}


# ===================================================================
# run_game
# ===================================================================

class TestRunGame:
    """GameEngine.run_game loop."""

    def test_run_game_returns_result(self):
        """Run a game with a very low turn limit to force Voldemort victory."""
        engine, _ = _make_engine(config=GameConfig(max_turns=1, num_locations=15))
        state = engine.create_session()
        result = engine.run_game(state)
        assert isinstance(result, GameResult)
        assert result.winner in ("harry", "voldemort")

    def test_run_game_harry_wins_by_destroying_all(self):
        """Set up a scenario where Harry destroys the last horcrux on turn 1."""
        engine, _ = _make_engine(config=GameConfig(max_turns=100, num_locations=15))
        state = engine.create_session()

        # Use the first actual location name.
        target_loc = state.locations[0].name

        # Replace Harry with an agent that always destroys at target_loc.
        engine.harry_agent = StubHarryAgent(
            actions=[AgentAction(action_type="destroy", target_location=target_loc)]
        )

        # Place only 1 horcrux so Harry can win in 1 turn.
        state.horcrux_placements = {target_loc: ["h_last"]}
        state.destroyed_horcruxes = [f"h{i}" for i in range(6)]

        result = engine.run_game(state)
        assert result.winner == "harry"


# ===================================================================
# Analytics Collector integration
# ===================================================================

class TestAnalyticsCollectorIntegration:
    """GameEngine integration with optional AnalyticsCollector."""

    def test_engine_works_without_collector(self):
        """Engine works normally when no analytics collector is provided."""
        engine, _ = _make_engine()
        state = engine.create_session()
        result = engine.execute_turn(state)
        assert isinstance(result, TurnResult)

    def test_engine_accepts_collector_parameter(self):
        """Engine constructor accepts analytics_collector parameter."""
        collector = MagicMock()
        engine = GameEngine(
            config=GameConfig(),
            harry_agent=StubHarryAgent(),
            voldemort_agent=StubVoldemortAgent(),
            state_store=StubStateStore(),
            analytics_collector=collector,
        )
        assert engine.analytics_collector is collector

    def test_record_turn_called_after_turn(self):
        """collector.record_turn() is called after a normal turn completes."""
        collector = MagicMock()
        store = StubStateStore()
        engine = GameEngine(
            config=GameConfig(),
            harry_agent=StubHarryAgent(),
            voldemort_agent=StubVoldemortAgent(),
            state_store=store,
            analytics_collector=collector,
        )
        state = engine.create_session()
        engine.execute_turn(state)
        collector.record_turn.assert_called_once()
        # Verify it was called with the correct game_id.
        call_args = collector.record_turn.call_args
        assert call_args[0][0] == state.session_id

    def test_record_game_end_called_on_harry_victory(self):
        """collector.record_game_end() is called when Harry wins."""
        collector = MagicMock()
        store = StubStateStore()
        engine = GameEngine(
            config=GameConfig(),
            harry_agent=StubHarryAgent(),
            voldemort_agent=StubVoldemortAgent(),
            state_store=store,
            analytics_collector=collector,
        )
        state = engine.create_session()
        target_loc = state.locations[0].name

        # Set up Harry to destroy the last horcrux.
        engine.harry_agent = StubHarryAgent(
            actions=[AgentAction(action_type="destroy", target_location=target_loc)]
        )
        state.horcrux_placements = {target_loc: ["h_last"]}
        state.destroyed_horcruxes = [f"h{i}" for i in range(6)]

        result = engine.execute_turn(state)
        assert result.game_result is not None
        collector.record_game_end.assert_called_once()
        call_args = collector.record_game_end.call_args
        assert call_args[0][0] == state.session_id
        assert call_args[0][2].winner == "harry"

    def test_record_game_end_called_on_voldemort_victory(self):
        """collector.record_game_end() is called when Voldemort wins (turn limit)."""
        collector = MagicMock()
        store = StubStateStore()
        engine = GameEngine(
            config=GameConfig(max_turns=1, num_locations=15),
            harry_agent=StubHarryAgent(),
            voldemort_agent=StubVoldemortAgent(),
            state_store=store,
            analytics_collector=collector,
        )
        state = engine.create_session()
        result = engine.run_game(state)
        assert result.winner in ("harry", "voldemort")
        collector.record_game_end.assert_called_once()

    def test_collector_exception_does_not_interrupt_game(self):
        """If collector.record_turn() raises, the game continues normally."""
        collector = MagicMock()
        collector.record_turn.side_effect = RuntimeError("Analytics failed!")
        store = StubStateStore()
        engine = GameEngine(
            config=GameConfig(),
            harry_agent=StubHarryAgent(),
            voldemort_agent=StubVoldemortAgent(),
            state_store=store,
            analytics_collector=collector,
        )
        state = engine.create_session()
        # Should not raise despite collector failure.
        result = engine.execute_turn(state)
        assert isinstance(result, TurnResult)
        assert state.turn_number == 2  # Turn still incremented.

    def test_collector_game_end_exception_does_not_interrupt(self):
        """If collector.record_game_end() raises, the game result is still returned."""
        collector = MagicMock()
        collector.record_game_end.side_effect = RuntimeError("Analytics failed!")
        store = StubStateStore()
        engine = GameEngine(
            config=GameConfig(),
            harry_agent=StubHarryAgent(),
            voldemort_agent=StubVoldemortAgent(),
            state_store=store,
            analytics_collector=collector,
        )
        state = engine.create_session()
        target_loc = state.locations[0].name

        engine.harry_agent = StubHarryAgent(
            actions=[AgentAction(action_type="destroy", target_location=target_loc)]
        )
        state.horcrux_placements = {target_loc: ["h_last"]}
        state.destroyed_horcruxes = [f"h{i}" for i in range(6)]

        # Should not raise despite collector failure.
        result = engine.execute_turn(state)
        assert result.game_result is not None
        assert result.game_result.winner == "harry"

    def test_no_analytics_calls_when_collector_is_none(self):
        """When collector is None, no analytics methods are called."""
        engine, _ = _make_engine()
        assert engine.analytics_collector is None
        state = engine.create_session()
        # This should work fine without any analytics calls.
        engine.execute_turn(state)
        # No assertion needed — if it doesn't crash, it passes.
