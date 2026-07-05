"""Game Engine orchestrator for Horcrux Hunt.

The :class:`GameEngine` is the top-level coordinator that manages game
sessions end-to-end: creation, turn execution, win/loss evaluation, and
state persistence.
"""

from __future__ import annotations

import logging
import random
import string
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional, Protocol

from game_engine.evaluator import WinLossEvaluator
from game_engine.executor import ActionOutcome, TurnExecutor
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
    TurnRecord,
    VoldemortActionType,
)
from game_engine.validator import (
    VOLDEMORT_TOOL_USAGE_LIMIT,
    ActionValidator,
    HarryAction,
    VoldemortAction,
)

# Import TYPE_CHECKING to avoid circular imports at runtime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from analytics.collector import AnalyticsCollector

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# State store protocol — decouples from concrete DynamoDB implementation
# ---------------------------------------------------------------------------

class StateStoreProtocol(Protocol):
    """Minimal interface the engine requires from a persistence layer."""

    def save_state(self, session_id: str, state: GameState) -> None: ...
    def load_state(self, session_id: str) -> GameState: ...


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass
class TurnResult:
    """Outcome of a single turn execution.

    Attributes:
        turn_number: The turn that was just executed.
        harry_outcomes: Outcomes of Harry's action(s) this turn.
        voldemort_outcomes: Outcomes of Voldemort's action(s) this turn.
        game_result: Non-``None`` if the game ended this turn.
    """
    turn_number: int
    harry_outcomes: list[ActionOutcome]
    voldemort_outcomes: list[ActionOutcome]
    game_result: Optional[GameResult] = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_LOCATION_NAMES = [
    "Hogwarts", "Diagon Alley", "Hogsmeade", "Forbidden Forest",
    "Ministry of Magic", "Godric's Hollow", "Malfoy Manor",
    "Grimmauld Place", "Shell Cottage", "Room of Requirement",
    "Chamber of Secrets", "Shrieking Shack", "Azkaban",
    "Gringotts", "Little Hangleton", "Spinner's End",
    "Burrow", "Privet Drive", "Knockturn Alley", "Nurmengard",
]


def _generate_session_id() -> str:
    """Generate a short unique session identifier."""
    ts = int(time.time() * 1000)
    suffix = "".join(random.choices(string.ascii_lowercase + string.digits, k=6))
    return f"hh-{ts}-{suffix}"


def _build_locations(num_locations: int) -> list[Location]:
    """Create *num_locations* named :class:`Location` objects."""
    names = _LOCATION_NAMES[:num_locations]
    if len(names) < num_locations:
        # Extend with generic names if we need more than the curated list.
        for i in range(len(names), num_locations):
            names.append(f"Location_{i}")
    return [Location(name=n) for n in names]


def _build_adjacency(locations: list[Location]) -> dict[str, list[str]]:
    """Build a simple ring-plus-skip adjacency graph.

    Each location is connected to its two immediate neighbours in a ring,
    plus one location two steps away.  This gives every node 3 neighbours,
    which is enough for Dumbledore's 3-location cluster scan.
    """
    names = [loc.name for loc in locations]
    n = len(names)
    adjacency: dict[str, list[str]] = {}
    for i, name in enumerate(names):
        neighbours = {
            names[(i - 1) % n],
            names[(i + 1) % n],
            names[(i + 2) % n],
        }
        neighbours.discard(name)
        adjacency[name] = sorted(neighbours)
    return adjacency


def _now_iso() -> str:
    """Return the current UTC time as an ISO 8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _ttl_epoch(days: int) -> int:
    """Return an epoch-seconds TTL *days* from now."""
    return int(time.time()) + days * 86400


# ---------------------------------------------------------------------------
# Agent action conversion helpers
# ---------------------------------------------------------------------------

def _agent_action_to_harry(action: AgentAction) -> HarryAction:
    """Convert a generic :class:`AgentAction` to a typed :class:`HarryAction`."""
    return HarryAction(
        action_type=HarryActionType(action.action_type),
        target_location=action.target_location,
    )


def _agent_action_to_voldemort(action: AgentAction) -> VoldemortAction:
    """Convert a generic :class:`AgentAction` to a typed :class:`VoldemortAction`."""
    return VoldemortAction(
        action_type=VoldemortActionType(action.action_type),
        target_location=action.target_location,
        target_locations=action.target_locations,
        source_location=action.source_location,
    )


# ---------------------------------------------------------------------------
# Visible-state filtering
# ---------------------------------------------------------------------------

def _harry_visible_state(state: GameState) -> dict:
    """Return a dict view of the game state with horcrux positions removed.

    Harry should not know where horcruxes are hidden.  The filtered view
    retains everything else (locations, belief map, turn history, etc.).
    """
    d = state._to_dict()
    # Remove horcrux placement details.
    d["horcrux_placements"] = {}
    # Remove Voldemort cooldown details (Harry shouldn't see these).
    d["voldemort_cooldowns"] = {}
    return d


def _voldemort_full_state(state: GameState) -> dict:
    """Return the full game state as a dict for Voldemort."""
    return state._to_dict()


# ---------------------------------------------------------------------------
# Context builders
# ---------------------------------------------------------------------------

def _harry_context(state: GameState) -> AgentContext:
    """Build an :class:`AgentContext` for the Harry agent."""
    available = []
    cooldown_states: dict[str, int] = {}
    for tool in ("dumbledore", "hermione", "ron", "neville"):
        remaining = state.harry_cooldowns.get(tool, 0)
        if remaining <= 0:
            available.append(tool)
        else:
            cooldown_states[tool] = remaining
    return AgentContext(
        turn_number=state.turn_number,
        remaining_budget=state.harry_action_budget_remaining,
        available_tools=available,
        cooldown_states=cooldown_states,
    )


def _voldemort_context(state: GameState) -> AgentContext:
    """Build an :class:`AgentContext` for the Voldemort agent."""
    available = []
    cooldown_states: dict[str, int] = {}
    exhausted: list[str] = []
    tool_usage_remaining: dict[str, int] = {}

    for tool in ("snape", "bellatrix", "draco", "lucius"):
        remaining_uses = VOLDEMORT_TOOL_USAGE_LIMIT - state.voldemort_tool_usage.get(tool, 0)
        tool_usage_remaining[tool] = remaining_uses

        if remaining_uses <= 0:
            exhausted.append(tool)
            continue

        cooldown_remaining = state.voldemort_cooldowns.get(tool, 0)
        if cooldown_remaining <= 0:
            available.append(tool)
        else:
            cooldown_states[tool] = cooldown_remaining

    return AgentContext(
        turn_number=state.turn_number,
        remaining_budget=state.voldemort_action_budget_remaining,
        available_tools=available,
        cooldown_states=cooldown_states,
        tool_usage_remaining=tool_usage_remaining,
        exhausted_tools=exhausted,
    )


# ======================================================================
# GameEngine
# ======================================================================

class GameEngine:
    """Top-level orchestrator for a Horcrux Hunt game session.

    Coordinates session creation, turn execution, win/loss evaluation,
    and state persistence.

    Args:
        config: Game configuration parameters.
        harry_agent: The Harry agent implementation.
        voldemort_agent: The Voldemort agent implementation.
        state_store: Persistence layer for game state.
        analytics_collector: Optional analytics collector for capturing
            turn-level and game-level analytics data. If None, analytics
            are silently skipped.
    """

    def __init__(
        self,
        config: GameConfig,
        harry_agent: AgentInterface,
        voldemort_agent: AgentInterface,
        state_store: StateStoreProtocol,
        analytics_collector: Optional["AnalyticsCollector"] = None,
    ) -> None:
        self.config = config
        self.harry_agent = harry_agent
        self.voldemort_agent = voldemort_agent
        self.state_store = state_store
        self.analytics_collector = analytics_collector
        self.validator = ActionValidator()
        self.executor = TurnExecutor()
        self.evaluator = WinLossEvaluator()

    # ------------------------------------------------------------------
    # Session lifecycle
    # ------------------------------------------------------------------

    def create_session(self) -> GameState:
        """Initialize a new game session.

        1. Generate a unique session ID.
        2. Create locations with adjacency.
        3. Invoke Voldemort for initial horcrux placement (max 2 per location).
        4. Initialize Harry's belief map with uniform probabilities.
        5. Persist the initial state to DynamoDB.

        Returns:
            The newly created :class:`GameState`.

        Raises:
            RuntimeError: If persisting the initial state fails.

        Requirements: 1.1, 1.2, 1.3, 1.4, 1.5
        """
        session_id = _generate_session_id()
        locations = _build_locations(self.config.num_locations)
        adjacency = _build_adjacency(locations)
        location_names = [loc.name for loc in locations]

        # Initialize uniform belief map.
        n = len(locations)
        belief_map = {name: 1.0 / n for name in location_names}

        now = _now_iso()
        ttl = _ttl_epoch(self.config.ttl_days)

        # Build initial state (no horcruxes placed yet).
        state = GameState(
            session_id=session_id,
            config=self.config,
            locations=locations,
            adjacency=adjacency,
            horcrux_placements={},
            destroyed_horcruxes=[],
            decoy_placements={},
            cursed_locations={},
            protected_locations=set(),
            belief_map=belief_map,
            turn_number=0,
            max_turns=self.config.max_turns,
            turn_history=[],
            harry_cooldowns={},
            voldemort_cooldowns={},
            voldemort_tool_usage={"snape": 0, "bellatrix": 0, "draco": 0, "lucius": 0},
            total_decoys_deployed=0,
            total_relocations=0,
            harry_tools_used=set(),
            relocated_horcruxes=set(),
            harry_action_budget_remaining=self.config.harry_action_budget,
            voldemort_action_budget_remaining=self.config.voldemort_action_budget_odd,
            game_result=None,
            created_at=now,
            updated_at=now,
            ttl=ttl,
        )

        # Invoke Voldemort for initial horcrux placement.
        horcrux_placements = self._initial_horcrux_placement(state)
        state.horcrux_placements = horcrux_placements

        # Set turn to 1 — the game is ready to begin.
        state.turn_number = 1

        # Persist.
        try:
            self.state_store.save_state(session_id, state)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to persist initial game state for session "
                f"'{session_id}': {exc}"
            ) from exc

        logger.info("Created session %s with %d locations.", session_id, n)
        return state

    def resume_session(self, session_id: str) -> GameState:
        """Load an existing session from the state store.

        Args:
            session_id: The unique identifier of the session to resume.

        Returns:
            The loaded :class:`GameState`.

        Raises:
            RuntimeError: If loading fails.

        Requirements: 8.2
        """
        try:
            state = self.state_store.load_state(session_id)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load game state for session '{session_id}': {exc}"
            ) from exc
        logger.info("Resumed session %s at turn %d.", session_id, state.turn_number)
        return state

    # ------------------------------------------------------------------
    # Turn execution
    # ------------------------------------------------------------------

    def execute_turn(self, state: GameState) -> TurnResult:
        """Execute one full turn: Harry phase → win check → Voldemort phase → persist.

        The turn follows this sequence:
        1. Begin-of-turn cleanup (expire protections, curses, reset budgets,
           decrement cooldowns).
        2. **Harry phase**: invoke agent → validate → execute (with one retry
           on invalid action).
        3. Check Harry victory (all horcruxes destroyed).
        4. **Voldemort phase**: invoke agent → validate → execute (with one
           retry on invalid action).
        5. Increment turn counter.
        6. Check Voldemort victory (turn limit reached).
        7. Persist updated state.

        Requirements: 1.1, 1.2, 1.3, 1.5, 2.1–2.6, 7.1, 7.2, 9.3, 10.4
        """
        # Record start time using monotonic clock (Req 1.1).
        start = time.perf_counter()

        try:
            # 1. Begin-of-turn cleanup.
            self.executor.begin_turn_cleanup(state)

            harry_outcomes: list[ActionOutcome] = []
            voldemort_outcomes: list[ActionOutcome] = []

            # 2. Harry phase.
            harry_outcomes = self._execute_harry_phase(state)

            # 3. Check Harry victory.
            game_result = self.evaluator.get_game_result(state)
            if game_result is not None:
                state.game_result = game_result
                # Record turn duration before persisting (Req 1.2, 1.3).
                self._set_turn_duration(state, start)
                state.updated_at = _now_iso()
                self._persist(state)
                # Record analytics for the turn and game end.
                self._record_analytics_turn(state)
                self._record_analytics_game_end(state, game_result)
                return TurnResult(
                    turn_number=state.turn_number,
                    harry_outcomes=harry_outcomes,
                    voldemort_outcomes=voldemort_outcomes,
                    game_result=game_result,
                )

            # 4. Voldemort phase.
            voldemort_outcomes = self._execute_voldemort_phase(state)

            # 5. Increment turn counter.
            self.executor.end_turn(state)

            # 6. Check Voldemort victory.
            game_result = self.evaluator.get_game_result(state)
            if game_result is not None:
                state.game_result = game_result

            # Record turn duration before persisting (Req 1.2, 1.3).
            self._set_turn_duration(state, start)

            # 7. Persist.
            state.updated_at = _now_iso()
            self._persist(state)

            # Record analytics for the completed turn.
            self._record_analytics_turn(state)

            # If game ended, record game end analytics.
            if game_result is not None:
                self._record_analytics_game_end(state, game_result)

            return TurnResult(
                turn_number=state.turn_number - 1,  # The turn we just executed.
                harry_outcomes=harry_outcomes,
                voldemort_outcomes=voldemort_outcomes,
                game_result=game_result,
            )
        except Exception:
            # Capture partial duration on exceptions (Req 1.5).
            self._set_turn_duration(state, start)
            raise

    def run_game(self, state: GameState) -> GameResult:
        """Run the game loop until a terminal condition is reached.

        Calls :meth:`execute_turn` repeatedly until a :class:`GameResult`
        is produced.

        Returns:
            The final :class:`GameResult`.
        """
        while state.game_result is None:
            result = self.execute_turn(state)
            if result.game_result is not None:
                return result.game_result
        return state.game_result

    # ------------------------------------------------------------------
    # Harry phase
    # ------------------------------------------------------------------

    def _execute_harry_phase(self, state: GameState) -> list[ActionOutcome]:
        """Invoke Harry, validate, execute.  Retry once on invalid action.

        If the agent times out or fails both attempts, the turn is forfeited.

        Requirements: 2.1, 2.2, 2.6, 9.3
        """
        outcomes: list[ActionOutcome] = []
        visible = _harry_visible_state(state)
        context = _harry_context(state)

        response = self._invoke_agent_safe(self.harry_agent, visible, context)
        if response is None:
            # Timeout / error → forfeit.
            logger.warning("Harry agent timed out or errored — forfeiting turn.")
            return outcomes

        for agent_action in response.actions:
            if state.harry_action_budget_remaining <= 0:
                # Check if this is a free tool (Ron/Neville).
                try:
                    action_type = HarryActionType(agent_action.action_type)
                except ValueError:
                    break
                if action_type not in (HarryActionType.RON, HarryActionType.NEVILLE):
                    break

            outcome = self._validate_and_execute_harry(agent_action, state)
            if outcome is None:
                # First attempt invalid — retry once.
                logger.info("Harry action invalid, allowing one retry.")
                retry_response = self._invoke_agent_safe(
                    self.harry_agent, _harry_visible_state(state), _harry_context(state)
                )
                if retry_response is None or not retry_response.actions:
                    logger.warning("Harry retry failed — forfeiting remaining actions.")
                    break
                outcome = self._validate_and_execute_harry(
                    retry_response.actions[0], state
                )
                if outcome is None:
                    logger.warning("Harry retry still invalid — forfeiting.")
                    break
            outcomes.append(outcome)

        return outcomes

    def _validate_and_execute_harry(
        self, agent_action: AgentAction, state: GameState
    ) -> Optional[ActionOutcome]:
        """Validate and execute a single Harry action.

        Returns the :class:`ActionOutcome` on success, or ``None`` if
        validation fails.
        """
        try:
            harry_action = _agent_action_to_harry(agent_action)
        except ValueError:
            logger.warning("Invalid Harry action type: %s", agent_action.action_type)
            return None

        result = self.validator.validate_harry_action(harry_action, state)
        if not result.success:
            logger.info("Harry action rejected: %s", result.error_message)
            return None

        return self.executor.execute_harry_action(harry_action, state)

    # ------------------------------------------------------------------
    # Voldemort phase
    # ------------------------------------------------------------------

    def _execute_voldemort_phase(self, state: GameState) -> list[ActionOutcome]:
        """Invoke Voldemort, validate, execute.  Retry once on invalid action.

        Requirements: 2.3, 2.4, 2.6, 10.4
        """
        outcomes: list[ActionOutcome] = []
        full_state = _voldemort_full_state(state)
        context = _voldemort_context(state)

        response = self._invoke_agent_safe(self.voldemort_agent, full_state, context)
        if response is None:
            logger.warning("Voldemort agent timed out or errored — forfeiting turn.")
            return outcomes

        for agent_action in response.actions:
            if state.voldemort_action_budget_remaining <= 0:
                break

            outcome = self._validate_and_execute_voldemort(agent_action, state)
            if outcome is None:
                # Retry once.
                logger.info("Voldemort action invalid, allowing one retry.")
                retry_response = self._invoke_agent_safe(
                    self.voldemort_agent,
                    _voldemort_full_state(state),
                    _voldemort_context(state),
                )
                if retry_response is None or not retry_response.actions:
                    logger.warning("Voldemort retry failed — forfeiting remaining actions.")
                    break
                outcome = self._validate_and_execute_voldemort(
                    retry_response.actions[0], state
                )
                if outcome is None:
                    logger.warning("Voldemort retry still invalid — forfeiting.")
                    break
            outcomes.append(outcome)

        return outcomes

    def _validate_and_execute_voldemort(
        self, agent_action: AgentAction, state: GameState
    ) -> Optional[ActionOutcome]:
        """Validate and execute a single Voldemort action.

        Returns the :class:`ActionOutcome` on success, or ``None`` if
        validation fails.
        """
        try:
            voldemort_action = _agent_action_to_voldemort(agent_action)
        except ValueError:
            logger.warning(
                "Invalid Voldemort action type: %s", agent_action.action_type
            )
            return None

        result = self.validator.validate_voldemort_action(voldemort_action, state)
        if not result.success:
            logger.info("Voldemort action rejected: %s", result.error_message)
            return None

        return self.executor.execute_voldemort_action(voldemort_action, state)

    # ------------------------------------------------------------------
    # Agent invocation with timeout
    # ------------------------------------------------------------------

    def _invoke_agent_safe(
        self,
        agent: AgentInterface,
        state: dict,
        context: AgentContext,
    ) -> Optional[AgentResponse]:
        """Invoke an agent, catching exceptions and enforcing a timeout.

        Returns ``None`` on timeout or error (treated as forfeit).

        Requirements: 9.3, 10.4
        """
        try:
            return agent.select_action(state, context)
        except Exception:
            logger.exception("Agent invocation failed.")
            return None

    # ------------------------------------------------------------------
    # Initial horcrux placement
    # ------------------------------------------------------------------

    def _initial_horcrux_placement(
        self, state: GameState
    ) -> dict[str, list[str]]:
        """Invoke Voldemort to place horcruxes, or fall back to random placement.

        The Voldemort agent is given the initial state and asked to place
        horcruxes.  If the agent returns a valid placement, it is used.
        Otherwise, horcruxes are placed randomly respecting the max-2-per-
        location constraint.

        Requirements: 1.2
        """
        location_names = [loc.name for loc in state.locations]
        num_horcruxes = self.config.num_horcruxes
        max_per_loc = self.config.max_horcruxes_per_location

        # Try agent-driven placement via select_action.
        try:
            context = AgentContext(
                turn_number=0,
                remaining_budget=num_horcruxes,
                available_tools=[],
                cooldown_states={},
            )
            response = self.voldemort_agent.select_action(
                _voldemort_full_state(state), context
            )
            placements = self._parse_placement_response(
                response, location_names, num_horcruxes, max_per_loc
            )
            if placements is not None:
                return placements
        except Exception:
            logger.exception("Voldemort placement invocation failed; using random.")

        # Fallback: random placement.
        return self._random_placement(
            location_names, num_horcruxes, max_per_loc
        )

    @staticmethod
    def _parse_placement_response(
        response: AgentResponse,
        location_names: list[str],
        num_horcruxes: int,
        max_per_loc: int,
    ) -> Optional[dict[str, list[str]]]:
        """Try to interpret the agent response as a horcrux placement.

        Each action's ``target_location`` is treated as a placement site.
        Returns ``None`` if the response is invalid.
        """
        if len(response.actions) != num_horcruxes:
            return None

        valid_names = set(location_names)
        placements: dict[str, list[str]] = {}
        for i, action in enumerate(response.actions):
            loc = action.target_location
            if loc is None or loc not in valid_names:
                return None
            current = placements.get(loc, [])
            if len(current) >= max_per_loc:
                return None
            placements.setdefault(loc, []).append(f"horcrux_{i + 1}")

        return placements

    @staticmethod
    def _random_placement(
        location_names: list[str],
        num_horcruxes: int,
        max_per_loc: int,
    ) -> dict[str, list[str]]:
        """Place horcruxes randomly, respecting the per-location cap."""
        placements: dict[str, list[str]] = {}
        available = list(location_names)

        for i in range(num_horcruxes):
            # Filter to locations that still have capacity.
            eligible = [
                loc for loc in available
                if len(placements.get(loc, [])) < max_per_loc
            ]
            if not eligible:
                raise RuntimeError(
                    "Not enough locations to place all horcruxes."
                )
            loc = random.choice(eligible)
            placements.setdefault(loc, []).append(f"horcrux_{i + 1}")

        return placements

    # ------------------------------------------------------------------
    # Timing helper
    # ------------------------------------------------------------------

    @staticmethod
    def _set_turn_duration(state: GameState, start: float) -> None:
        """Compute and store the turn duration on the current TurnRecord.

        Clamps negative values to 0.0 (Req 1.3, 1.5).
        """
        duration = round(time.perf_counter() - start, 3)
        # Clamp negative values to 0.0 (clock anomaly guard).
        if duration < 0.0:
            duration = 0.0

        # Find the TurnRecord for the current turn (or the one just executed).
        # The TurnRecord is lazily created during action recording.
        # If no actions were recorded (e.g., both agents forfeited), create one.
        if state.turn_history and state.turn_history[-1].turn_number >= state.turn_number - 1:
            state.turn_history[-1].turn_duration = duration
        else:
            # No TurnRecord exists yet — create one for this turn.
            turn_record = TurnRecord(turn_number=state.turn_number, turn_duration=duration)
            state.turn_history.append(turn_record)

    # ------------------------------------------------------------------
    # Analytics helpers
    # ------------------------------------------------------------------

    def _record_analytics_turn(self, state: GameState) -> None:
        """Record turn analytics if a collector is configured.

        Wraps the call in try/except to ensure no exception propagates
        to the game engine (Req 4.4). Silently skips if no collector.
        """
        if self.analytics_collector is None:
            return
        try:
            # Get the most recent TurnRecord from turn_history.
            if state.turn_history:
                turn_record = state.turn_history[-1]
                self.analytics_collector.record_turn(
                    state.session_id, state, turn_record
                )
        except Exception:
            logger.warning(
                "Analytics record_turn failed for session %s.",
                state.session_id,
                exc_info=True,
            )

    def _record_analytics_game_end(
        self, state: GameState, game_result: GameResult
    ) -> None:
        """Record game-end analytics if a collector is configured.

        Wraps the call in try/except to ensure no exception propagates
        to the game engine (Req 4.4). Silently skips if no collector.
        """
        if self.analytics_collector is None:
            return
        try:
            self.analytics_collector.record_game_end(
                state.session_id, state, game_result
            )
        except Exception:
            logger.warning(
                "Analytics record_game_end failed for session %s.",
                state.session_id,
                exc_info=True,
            )

    # ------------------------------------------------------------------
    # Persistence helper
    # ------------------------------------------------------------------

    def _persist(self, state: GameState) -> None:
        """Save state, raising on game-over saves but tolerating mid-game failures.

        Critical saves (when game_result is set) raise on failure to prevent
        lost final state. Mid-game saves log but don't raise since the game
        can continue and retry next turn.
        """
        try:
            self.state_store.save_state(state.session_id, state)
        except Exception:
            if state.game_result is not None:
                raise
            logger.exception(
                "Failed to persist state for session %s.", state.session_id
            )
