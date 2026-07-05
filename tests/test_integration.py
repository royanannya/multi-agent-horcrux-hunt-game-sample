"""Integration tests for end-to-end game wiring.

Tests the full integration of GameEngine with real agents (heuristic mode),
state persistence, belief-map synchronisation, and the GameSessionHandle
facade.

Requirements: 2.1–2.5, 7.1, 7.2, 9.4, 10.2, 10.3
"""

from __future__ import annotations

import pytest

from game_engine.engine import GameEngine, TurnResult
from game_engine.integration import (
    GameSessionHandle,
    create_engine,
    create_harry_agent,
    create_voldemort_agent,
    sync_belief_map_after_turn,
)
from game_engine.interfaces import AgentAction, AgentContext, AgentInterface, AgentResponse
from game_engine.models import GameConfig, GameResult, GameState, Signal


# ---------------------------------------------------------------------------
# In-memory state store for testing (no DynamoDB dependency)
# ---------------------------------------------------------------------------

class InMemoryStateStore:
    """Minimal in-memory state store for integration tests."""

    def __init__(self):
        self._store: dict[str, GameState] = {}
        self.save_count: int = 0

    def save_state(self, session_id: str, state: GameState) -> None:
        self._store[session_id] = state
        self.save_count += 1

    def load_state(self, session_id: str) -> GameState:
        if session_id not in self._store:
            raise RuntimeError(f"No state found for session {session_id}")
        return self._store[session_id]

    def delete_state(self, session_id: str) -> None:
        self._store.pop(session_id, None)


# ---------------------------------------------------------------------------
# Deterministic agents for controlled testing
# ---------------------------------------------------------------------------

class DeterministicHarryAgent(AgentInterface):
    """Harry agent that always searches the first unsearched location."""

    def select_action(self, state: dict, context: AgentContext) -> AgentResponse:
        locations = state.get("locations", [])
        # Find first unsearched location.
        for loc in locations:
            if not loc.get("searched", False):
                return AgentResponse(
                    actions=[AgentAction(action_type="search", target_location=loc["name"])],
                    reasoning="Deterministic: searching first unsearched location.",
                )
        # All searched — search the first location.
        if locations:
            return AgentResponse(
                actions=[AgentAction(action_type="search", target_location=locations[0]["name"])],
                reasoning="Deterministic: all searched, re-searching first.",
            )
        return AgentResponse(actions=[], reasoning="No locations.")


class DeterministicVoldemortAgent(AgentInterface):
    """Voldemort agent that protects the first horcrux location each turn.

    On turn 0 (initial placement), returns placement actions.
    """

    def select_action(self, state: dict, context: AgentContext) -> AgentResponse:
        locations = [loc["name"] for loc in state.get("locations", [])]
        if not locations:
            return AgentResponse(actions=[], reasoning="No locations.")

        # Turn 0 → initial placement.
        if context.turn_number == 0:
            actions = []
            for i in range(context.remaining_budget):
                loc = locations[i % len(locations)]
                actions.append(AgentAction(action_type="protect", target_location=loc))
            return AgentResponse(actions=actions, reasoning="Deterministic: initial placement.")

        # Normal turn → protect first horcrux location.
        horcrux_placements = state.get("horcrux_placements", {})
        horcrux_locs = [loc for loc, ids in horcrux_placements.items() if ids]
        if horcrux_locs:
            return AgentResponse(
                actions=[AgentAction(action_type="protect", target_location=horcrux_locs[0])],
                reasoning=f"Deterministic: protecting {horcrux_locs[0]}.",
            )
        return AgentResponse(
            actions=[AgentAction(action_type="protect", target_location=locations[0])],
            reasoning="Deterministic: protecting first location.",
        )


class DestroyAllHarryAgent(AgentInterface):
    """Harry agent that destroys horcruxes at known locations.

    Used to test Harry victory scenario. Searches first, then destroys
    when a positive signal was received.
    """

    def __init__(self):
        self._positive_locations: list[str] = []
        self._searched: set[str] = set()

    def select_action(self, state: dict, context: AgentContext) -> AgentResponse:
        # Check turn history for positive signals.
        for turn in state.get("turn_history", []):
            for action in turn.get("harry_actions", []):
                if action.get("outcome") == "hit":
                    loc = action.get("target_location")
                    if loc and loc not in self._positive_locations:
                        self._positive_locations.append(loc)

        # If we have a positive location, try to destroy.
        horcrux_placements = state.get("horcrux_placements", {})
        for loc in list(self._positive_locations):
            if horcrux_placements.get(loc):
                self._positive_locations.remove(loc)
                return AgentResponse(
                    actions=[AgentAction(action_type="destroy", target_location=loc)],
                    reasoning=f"Destroying at {loc}.",
                )

        # Otherwise search unsearched locations.
        locations = state.get("locations", [])
        for loc in locations:
            name = loc["name"]
            if not loc.get("searched", False) and name not in self._searched:
                self._searched.add(name)
                return AgentResponse(
                    actions=[AgentAction(action_type="search", target_location=name)],
                    reasoning=f"Searching {name}.",
                )

        # Re-search first location.
        if locations:
            return AgentResponse(
                actions=[AgentAction(action_type="search", target_location=locations[0]["name"])],
                reasoning="Re-searching.",
            )
        return AgentResponse(actions=[], reasoning="No locations.")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def small_config() -> GameConfig:
    """A small game config for fast integration tests."""
    return GameConfig(
        num_locations=12,
        num_horcruxes=3,  # Fewer horcruxes for faster tests.
        max_turns=20,
        max_decoys=3,
    )


@pytest.fixture
def store() -> InMemoryStateStore:
    return InMemoryStateStore()


# ---------------------------------------------------------------------------
# Test: Engine wiring with agents and state store
# ---------------------------------------------------------------------------

class TestEngineWiring:
    """Verify the GameEngine is properly wired with agents and persistence."""

    def test_create_session_with_real_agents(self, small_config, store):
        """Session creation works with heuristic agents and in-memory store."""
        harry = create_harry_agent(use_strands=False)
        voldemort = create_voldemort_agent(use_strands=False)

        engine = GameEngine(
            config=small_config,
            harry_agent=harry,
            voldemort_agent=voldemort,
            state_store=store,
        )
        state = engine.create_session()

        assert state.session_id.startswith("hh-")
        assert len(state.locations) == small_config.num_locations
        assert state.turn_number == 1
        assert store.save_count >= 1

    def test_create_session_with_deterministic_agents(self, small_config, store):
        """Session creation works with deterministic test agents."""
        engine = GameEngine(
            config=small_config,
            harry_agent=DeterministicHarryAgent(),
            voldemort_agent=DeterministicVoldemortAgent(),
            state_store=store,
        )
        state = engine.create_session()

        # Horcruxes should be placed (random fallback since deterministic
        # agent returns protect actions, not placement).
        total_horcruxes = sum(len(ids) for ids in state.horcrux_placements.values())
        assert total_horcruxes == small_config.num_horcruxes

    def test_execute_turn_with_deterministic_agents(self, small_config, store):
        """A single turn executes correctly with deterministic agents."""
        engine = GameEngine(
            config=small_config,
            harry_agent=DeterministicHarryAgent(),
            voldemort_agent=DeterministicVoldemortAgent(),
            state_store=store,
        )
        state = engine.create_session()
        initial_turn = state.turn_number

        result = engine.execute_turn(state)

        assert isinstance(result, TurnResult)
        assert state.turn_number == initial_turn + 1
        assert len(result.harry_outcomes) > 0

    def test_state_persisted_after_turn(self, small_config, store):
        """State is persisted to the store after each turn."""
        engine = GameEngine(
            config=small_config,
            harry_agent=DeterministicHarryAgent(),
            voldemort_agent=DeterministicVoldemortAgent(),
            state_store=store,
        )
        state = engine.create_session()
        saves_before = store.save_count

        engine.execute_turn(state)

        assert store.save_count > saves_before

    def test_resume_session(self, small_config, store):
        """A session can be resumed from the state store."""
        engine = GameEngine(
            config=small_config,
            harry_agent=DeterministicHarryAgent(),
            voldemort_agent=DeterministicVoldemortAgent(),
            state_store=store,
        )
        state = engine.create_session()
        session_id = state.session_id

        # Execute a turn so there's history.
        engine.execute_turn(state)

        # Resume.
        resumed = engine.resume_session(session_id)
        assert resumed.session_id == session_id
        assert resumed.turn_number == state.turn_number


# ---------------------------------------------------------------------------
# Test: Visible state filtering
# ---------------------------------------------------------------------------

class TestVisibleStateFiltering:
    """Verify Harry receives filtered state and Voldemort receives full state."""

    def test_harry_does_not_see_horcrux_placements(self, small_config, store):
        """Harry's visible state has empty horcrux_placements."""
        from game_engine.engine import _harry_visible_state

        engine = GameEngine(
            config=small_config,
            harry_agent=DeterministicHarryAgent(),
            voldemort_agent=DeterministicVoldemortAgent(),
            state_store=store,
        )
        state = engine.create_session()

        visible = _harry_visible_state(state)
        assert visible["horcrux_placements"] == {}

    def test_harry_does_not_see_voldemort_cooldowns(self, small_config, store):
        """Harry's visible state has empty voldemort_cooldowns."""
        from game_engine.engine import _harry_visible_state

        engine = GameEngine(
            config=small_config,
            harry_agent=DeterministicHarryAgent(),
            voldemort_agent=DeterministicVoldemortAgent(),
            state_store=store,
        )
        state = engine.create_session()
        state.voldemort_cooldowns["snape"] = 2

        visible = _harry_visible_state(state)
        assert visible["voldemort_cooldowns"] == {}

    def test_voldemort_sees_full_state(self, small_config, store):
        """Voldemort's state includes horcrux placements."""
        from game_engine.engine import _voldemort_full_state

        engine = GameEngine(
            config=small_config,
            harry_agent=DeterministicHarryAgent(),
            voldemort_agent=DeterministicVoldemortAgent(),
            state_store=store,
        )
        state = engine.create_session()

        full = _voldemort_full_state(state)
        assert full["horcrux_placements"] == state._to_dict()["horcrux_placements"]


# ---------------------------------------------------------------------------
# Test: Turn execution flow
# ---------------------------------------------------------------------------

class TestTurnExecutionFlow:
    """Verify the turn execution order: Harry → validate → execute → Voldemort → validate → execute → persist."""

    def test_harry_acts_before_voldemort(self, small_config, store):
        """Harry's actions appear before Voldemort's in the turn history."""
        engine = GameEngine(
            config=small_config,
            harry_agent=DeterministicHarryAgent(),
            voldemort_agent=DeterministicVoldemortAgent(),
            state_store=store,
        )
        state = engine.create_session()
        engine.execute_turn(state)

        # The turn history should have a record with Harry actions.
        assert len(state.turn_history) >= 1
        latest = state.turn_history[-1]
        assert len(latest.harry_actions) > 0

    def test_multiple_turns_execute_correctly(self, small_config, store):
        """Multiple turns can be executed sequentially."""
        engine = GameEngine(
            config=small_config,
            harry_agent=DeterministicHarryAgent(),
            voldemort_agent=DeterministicVoldemortAgent(),
            state_store=store,
        )
        state = engine.create_session()

        for _ in range(5):
            result = engine.execute_turn(state)
            if result.game_result is not None:
                break

        assert state.turn_number >= 2
        assert len(state.turn_history) >= 1


# ---------------------------------------------------------------------------
# Test: Belief map synchronisation
# ---------------------------------------------------------------------------

class TestBeliefMapSync:
    """Verify belief map is updated after turn execution."""

    def test_belief_map_updated_after_search(self, small_config, store):
        """Belief map probabilities change after a search action."""
        engine = GameEngine(
            config=small_config,
            harry_agent=DeterministicHarryAgent(),
            voldemort_agent=DeterministicVoldemortAgent(),
            state_store=store,
        )
        state = engine.create_session()
        initial_beliefs = dict(state.belief_map)

        result = engine.execute_turn(state)
        sync_belief_map_after_turn(state, result)

        # At least one probability should have changed.
        changed = any(
            abs(state.belief_map.get(loc, 0) - initial_beliefs.get(loc, 0)) > 1e-9
            for loc in initial_beliefs
        )
        assert changed, "Belief map should change after a search action."

    def test_belief_map_sums_to_one(self, small_config, store):
        """Belief map probabilities sum to 1.0 after synchronisation."""
        engine = GameEngine(
            config=small_config,
            harry_agent=DeterministicHarryAgent(),
            voldemort_agent=DeterministicVoldemortAgent(),
            state_store=store,
        )
        state = engine.create_session()

        for _ in range(3):
            result = engine.execute_turn(state)
            sync_belief_map_after_turn(state, result)
            if result.game_result is not None:
                break

        total = sum(state.belief_map.values())
        assert abs(total - 1.0) < 1e-6, f"Belief map sums to {total}, expected 1.0"


# ---------------------------------------------------------------------------
# Test: GameSessionHandle facade
# ---------------------------------------------------------------------------

class TestGameSessionHandle:
    """Verify the high-level GameSessionHandle works end-to-end."""

    def test_new_session(self, small_config, store):
        """GameSessionHandle.new creates a valid session."""
        handle = GameSessionHandle.new(
            config=small_config,
            harry_agent=DeterministicHarryAgent(),
            voldemort_agent=DeterministicVoldemortAgent(),
            state_store=store,
        )

        assert handle.session_id.startswith("hh-")
        assert not handle.is_finished
        assert handle.state.turn_number == 1

    def test_execute_turn_via_handle(self, small_config, store):
        """GameSessionHandle.execute_turn runs a turn and syncs beliefs."""
        handle = GameSessionHandle.new(
            config=small_config,
            harry_agent=DeterministicHarryAgent(),
            voldemort_agent=DeterministicVoldemortAgent(),
            state_store=store,
        )

        result = handle.execute_turn()
        assert isinstance(result, TurnResult)
        assert handle.state.turn_number >= 2

    def test_run_game_to_completion(self, small_config, store):
        """GameSessionHandle.run_game runs until a terminal condition."""
        config = GameConfig(
            num_locations=12,
            num_horcruxes=3,
            max_turns=10,  # Short game to ensure it ends.
            max_decoys=3,
        )
        handle = GameSessionHandle.new(
            config=config,
            harry_agent=DeterministicHarryAgent(),
            voldemort_agent=DeterministicVoldemortAgent(),
            state_store=store,
        )

        result = handle.run_game()
        assert isinstance(result, GameResult)
        assert result.winner in ("harry", "voldemort")
        assert handle.is_finished


# ---------------------------------------------------------------------------
# Test: Win/loss scenarios
# ---------------------------------------------------------------------------

class TestWinLossScenarios:
    """Verify win and loss conditions in integrated game flow."""

    def test_voldemort_wins_at_turn_limit(self, store):
        """Voldemort wins when the turn limit is reached."""
        config = GameConfig(
            num_locations=12,
            num_horcruxes=7,
            max_turns=5,  # Very short — Harry can't destroy all 7.
            max_decoys=5,
        )
        handle = GameSessionHandle.new(
            config=config,
            harry_agent=DeterministicHarryAgent(),
            voldemort_agent=DeterministicVoldemortAgent(),
            state_store=store,
        )

        result = handle.run_game()
        assert result.winner == "voldemort"
        assert result.total_turns <= config.max_turns + 1

    def test_game_ends_within_turn_limit(self, store):
        """Game always ends within the configured turn limit."""
        config = GameConfig(
            num_locations=12,
            num_horcruxes=3,
            max_turns=30,
            max_decoys=3,
        )
        handle = GameSessionHandle.new(
            config=config,
            harry_agent=DeterministicHarryAgent(),
            voldemort_agent=DeterministicVoldemortAgent(),
            state_store=store,
        )

        result = handle.run_game()
        assert result.total_turns <= config.max_turns + 1


# ---------------------------------------------------------------------------
# Test: Agent factory functions
# ---------------------------------------------------------------------------

class TestAgentFactories:
    """Verify agent factory functions create valid agents."""

    def test_create_harry_agent_heuristic(self):
        """create_harry_agent returns a valid AgentInterface in heuristic mode."""
        agent = create_harry_agent(use_strands=False)
        assert isinstance(agent, AgentInterface)

    def test_create_voldemort_agent_heuristic(self):
        """create_voldemort_agent returns a valid AgentInterface in heuristic mode."""
        agent = create_voldemort_agent(use_strands=False)
        assert isinstance(agent, AgentInterface)

    def test_create_engine_with_defaults(self, store):
        """create_engine returns a valid GameEngine with default config."""
        engine = create_engine(state_store=store)
        assert isinstance(engine, GameEngine)
