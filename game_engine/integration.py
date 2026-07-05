"""Integration module — wires Game Engine with agents and persistence.

Provides factory functions and a high-level :class:`GameSession` facade
that connects the :class:`GameEngine` with real (or stub) agents and the
DynamoDB :class:`StateStore`.  The UI and CLI entry points use this module
to avoid duplicating wiring logic.

This module also handles belief-map synchronisation: after Harry's actions
are executed by the engine, the outcomes are fed back into the game state's
belief map so that subsequent turns reflect updated probabilities.

Requirements: 2.1–2.5, 9.4, 10.2, 10.3, 22.1, 26.1, 26.3
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Optional

from game_engine.engine import GameEngine, TurnResult, _harry_visible_state
from game_engine.interfaces import AgentContext, AgentInterface
from game_engine.models import GameConfig, GameResult, GameState, Signal
from harry_agent.agent import HarryAgentService
from harry_agent.belief_map import BeliefMapManager
from persistence.state_store import StateStore
from voldemort_agent.agent import VoldemortAgentService

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Agent factory
# ---------------------------------------------------------------------------

def create_harry_agent(
    use_strands: bool = False,
    model_id: Optional[str] = None,
) -> HarryAgentService:
    """Create a Harry agent, optionally backed by Strands SDK.

    Parameters
    ----------
    use_strands:
        When ``True``, the Strands SDK agent is initialised.  Defaults to
        ``False`` (heuristic-only mode) for local/test usage.
    model_id:
        Model identifier for the Strands agent (e.g. a Bedrock model ARN).
        Ignored when *use_strands* is ``False``.

    Returns
    -------
    HarryAgentService
        A fully initialised Harry agent implementing :class:`AgentInterface`.
    """
    use = use_strands or os.environ.get("USE_STRANDS", "false").lower() == "true"
    mid = model_id or os.environ.get("MODEL_ID")
    return HarryAgentService(use_strands=use, model_id=mid)


def create_voldemort_agent(
    use_strands: bool = False,
    model_id: Optional[str] = None,
) -> VoldemortAgentService:
    """Create a Voldemort agent, optionally backed by Strands SDK.

    Parameters
    ----------
    use_strands:
        When ``True``, the Strands Agent is initialised.  Defaults to
        ``False`` (heuristic-only mode) for local/test usage.
    model_id:
        Model identifier for the Strands Agent.  Falls back to the
        ``MODEL_ID`` environment variable.

    Returns
    -------
    VoldemortAgentService
        A fully initialised Voldemort agent implementing :class:`AgentInterface`.
    """
    use = use_strands or os.environ.get("USE_STRANDS", "false").lower() == "true"
    mid = model_id or os.environ.get("MODEL_ID")
    return VoldemortAgentService(use_strands=use, model_id=mid)


def create_state_store(
    table_name: Optional[str] = None,
    ttl_days: int = 30,
    dynamodb_resource=None,
) -> StateStore:
    """Create a DynamoDB :class:`StateStore`.

    Parameters
    ----------
    table_name:
        DynamoDB table name.  Falls back to the ``DYNAMODB_TABLE_NAME``
        environment variable, then to the default in :class:`GameConfig`.
    ttl_days:
        Record TTL in days.
    dynamodb_resource:
        Optional pre-configured ``boto3.resource('dynamodb')`` for testing.

    Returns
    -------
    StateStore
    """
    name = table_name or os.environ.get(
        "DYNAMODB_TABLE_NAME", GameConfig().dynamo_table_name
    )
    return StateStore(
        table_name=name,
        ttl_days=ttl_days,
        dynamodb_resource=dynamodb_resource,
    )


# ---------------------------------------------------------------------------
# Engine factory
# ---------------------------------------------------------------------------

def create_engine(
    config: Optional[GameConfig] = None,
    harry_agent: Optional[AgentInterface] = None,
    voldemort_agent: Optional[AgentInterface] = None,
    state_store: Optional[StateStore] = None,
    dynamodb_resource=None,
) -> GameEngine:
    """Create a fully wired :class:`GameEngine`.

    Any component that is ``None`` is created with sensible defaults
    (heuristic agents, default config, environment-driven DynamoDB table).

    Parameters
    ----------
    config:
        Game configuration.  Defaults to :class:`GameConfig()`.
    harry_agent:
        Harry agent implementation.  Defaults to heuristic-only
        :class:`HarryAgentService`.
    voldemort_agent:
        Voldemort agent implementation.  Defaults to heuristic-only
        :class:`VoldemortAgentService`.
    state_store:
        Persistence layer.  Defaults to a :class:`StateStore` using
        environment configuration.
    dynamodb_resource:
        Optional pre-configured DynamoDB resource (for testing).

    Returns
    -------
    GameEngine
    """
    cfg = config or GameConfig()
    harry = harry_agent or create_harry_agent()
    voldemort = voldemort_agent or create_voldemort_agent()
    store = state_store or create_state_store(
        table_name=cfg.dynamo_table_name,
        ttl_days=cfg.ttl_days,
        dynamodb_resource=dynamodb_resource,
    )
    return GameEngine(
        config=cfg,
        harry_agent=harry,
        voldemort_agent=voldemort,
        state_store=store,
    )


# ---------------------------------------------------------------------------
# Belief-map synchronisation
# ---------------------------------------------------------------------------

def sync_belief_map_after_turn(
    state: GameState,
    turn_result: TurnResult,
) -> None:
    """Update the game state's belief map based on Harry's action outcomes.

    After each turn the Game Engine produces :class:`ActionOutcome` objects
    for Harry's actions.  This function feeds those outcomes into a
    :class:`BeliefMapManager` and writes the updated probabilities back
    into ``state.belief_map``.

    This keeps the belief map in the persisted state consistent with what
    the Harry agent would compute internally.

    Parameters
    ----------
    state:
        The current game state (mutated in place).
    turn_result:
        The result of the turn that was just executed.
    """
    if not state.belief_map:
        return

    manager = BeliefMapManager.from_dict(state.belief_map)

    # Build a list of (action_record, outcome) pairs by matching outcomes
    # to actions positionally. This avoids the bug where multiple actions
    # with the same outcome_type would all resolve to the first action's target.
    action_outcome_pairs = _pair_actions_with_outcomes(state, turn_result)

    for action_record, outcome in action_outcome_pairs:
        # Search signal → Bayesian update.
        if outcome.signal is not None and outcome.outcome_type in (
            "hit", "miss", "cursed_miss",
            "destroyed", "auto_cleared", "decoy_detected",
        ):
            target = action_record.target_location if action_record else None
            if target:
                manager.update_on_signal(target, outcome.signal)

        # Dumbledore cluster scan → cluster update.
        if outcome.cluster_signal is not None:
            target = action_record.target_location if action_record else None
            if target:
                adjacents = state.adjacency.get(target, [])
                cluster = [target] + adjacents[:2]
                manager.update_on_cluster_signal(cluster, outcome.cluster_signal)

        # Hermione relocation analysis → set max probability.
        if outcome.relocate_destination is not None:
            manager.set_max_probability(outcome.relocate_destination)

    state.belief_map = manager.to_dict()


def _pair_actions_with_outcomes(
    state: GameState, turn_result: TurnResult
) -> list[tuple]:
    """Pair each outcome with its corresponding action record positionally.

    The engine records actions in turn_history in the same order they
    produce outcomes. We match them 1:1 by index to avoid ambiguity
    when multiple actions have the same outcome_type.

    Returns a list of (ActionRecord or None, ActionOutcome) tuples.
    """
    action_records = []
    if state.turn_history:
        latest = state.turn_history[-1]
        action_records = list(latest.harry_actions)

    pairs = []
    for i, outcome in enumerate(turn_result.harry_outcomes):
        action_record = action_records[i] if i < len(action_records) else None
        pairs.append((action_record, outcome))
    return pairs


def _find_harry_action_target(
    state: GameState, outcome
) -> Optional[str]:
    """Find the target location for a Harry action from the turn history.

    DEPRECATED: Use _pair_actions_with_outcomes for correct positional matching.
    Kept for backward compatibility with any external callers.
    """
    if not state.turn_history:
        return None

    latest = state.turn_history[-1]
    for action in latest.harry_actions:
        if action.outcome == outcome.outcome_type and action.target_location:
            return action.target_location
    return None


def _find_dumbledore_cluster(
    state: GameState, outcome
) -> Optional[list[str]]:
    """Find the cluster of locations from a Dumbledore scan in the turn history.

    DEPRECATED: Use _pair_actions_with_outcomes for correct positional matching.
    Kept for backward compatibility with any external callers.
    """
    if not state.turn_history:
        return None

    latest = state.turn_history[-1]
    for action in latest.harry_actions:
        if action.tool_name == "dumbledore" and action.target_location:
            loc = action.target_location
            adjacents = state.adjacency.get(loc, [])
            return [loc] + adjacents[:2]
    return None


# ---------------------------------------------------------------------------
# High-level GameSession facade
# ---------------------------------------------------------------------------

@dataclass
class GameSessionHandle:
    """Lightweight handle for managing a game session.

    Wraps a :class:`GameEngine` and the current :class:`GameState`,
    providing convenience methods for turn execution with automatic
    belief-map synchronisation and state persistence.
    """

    engine: GameEngine
    state: GameState

    @classmethod
    def new(
        cls,
        config: Optional[GameConfig] = None,
        harry_agent: Optional[AgentInterface] = None,
        voldemort_agent: Optional[AgentInterface] = None,
        state_store: Optional[StateStore] = None,
        dynamodb_resource=None,
    ) -> "GameSessionHandle":
        """Create a new game session.

        All parameters are optional — sensible defaults are used when
        omitted.

        Returns
        -------
        GameSessionHandle
            A handle with the engine and initial game state.
        """
        engine = create_engine(
            config=config,
            harry_agent=harry_agent,
            voldemort_agent=voldemort_agent,
            state_store=state_store,
            dynamodb_resource=dynamodb_resource,
        )
        state = engine.create_session()
        return cls(engine=engine, state=state)

    @classmethod
    def resume(
        cls,
        session_id: str,
        config: Optional[GameConfig] = None,
        harry_agent: Optional[AgentInterface] = None,
        voldemort_agent: Optional[AgentInterface] = None,
        state_store: Optional[StateStore] = None,
        dynamodb_resource=None,
    ) -> "GameSessionHandle":
        """Resume an existing game session from DynamoDB.

        Parameters
        ----------
        session_id:
            The unique session identifier to load.

        Returns
        -------
        GameSessionHandle
        """
        engine = create_engine(
            config=config,
            harry_agent=harry_agent,
            voldemort_agent=voldemort_agent,
            state_store=state_store,
            dynamodb_resource=dynamodb_resource,
        )
        state = engine.resume_session(session_id)
        return cls(engine=engine, state=state)

    def execute_turn(self) -> TurnResult:
        """Execute one turn and synchronise the belief map.

        Returns
        -------
        TurnResult
            The outcome of the turn, including any game result.
        """
        result = self.engine.execute_turn(self.state)
        sync_belief_map_after_turn(self.state, result)
        return result

    def run_game(self) -> GameResult:
        """Run the game to completion, synchronising beliefs each turn.

        Returns
        -------
        GameResult
            The final game result.
        """
        while self.state.game_result is None:
            result = self.execute_turn()
            if result.game_result is not None:
                return result.game_result
        return self.state.game_result

    @property
    def is_finished(self) -> bool:
        """Return ``True`` if the game has reached a terminal state."""
        return self.state.game_result is not None

    @property
    def session_id(self) -> str:
        """Return the session identifier."""
        return self.state.session_id
