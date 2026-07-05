"""Voldemort Agent service built with Strands SDK.

Wraps a Strands ``Agent`` with adversarial game strategy and
tool-decorated action functions.  Implements :class:`AgentInterface`
so the Game Engine can invoke it uniformly alongside the Harry agent.

When the Strands SDK is unavailable (e.g. during testing or when no
model is configured), the service falls back to a deterministic
heuristic strategy that analyses Harry's turn history and belief map to
make informed adversarial decisions.

Requirements: 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 5.4, 6.4, 8.4
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from game_engine.interfaces import (
    AgentAction,
    AgentContext,
    AgentInterface,
    AgentResponse,
)
from game_engine.models import VoldemortActionType
from game_engine.strands_utils import extract_actions_from_strands_result

# Graceful import of Strands SDK — module remains importable without it.
try:
    from strands import Agent, tool
except ImportError:  # pragma: no cover
    Agent = None  # type: ignore[assignment,misc]

    def tool(fn):  # type: ignore[no-redef]
        """No-op decorator when Strands SDK is not installed."""
        return fn

logger = logging.getLogger(__name__)


# ======================================================================
# Strands SDK tool definitions
# ======================================================================
# These are module-level functions decorated with @tool so that the
# Strands Agent can discover and invoke them.  Each returns a dict
# describing the action for the Game Engine to process.
# ======================================================================


@tool
def relocate_horcrux(source_location: str, target_location: str) -> dict:
    """Move a Horcrux from one location to another.

    Use this to relocate a Horcrux away from a location Harry is likely
    to search next.  The target location must have room (max 2 Horcruxes
    per location).

    Args:
        source_location: The location where the Horcrux currently resides.
        target_location: The destination location to move the Horcrux to.

    Returns:
        A dict describing the relocate action.
    """
    if not source_location:
        raise ValueError("source_location must be a non-empty string")
    if not target_location:
        raise ValueError("target_location must be a non-empty string")
    return {
        "action_type": "relocate",
        "source_location": source_location,
        "target_location": target_location,
    }


@tool
def protect_location(location: str) -> dict:
    """Shield a Horcrux at a location for this turn, preventing destruction.

    Use this when Harry is about to search a location containing a Horcrux
    and relocation is not possible.

    Args:
        location: The location to protect.

    Returns:
        A dict describing the protect action.
    """
    if not location:
        raise ValueError("location must be a non-empty string")
    return {"action_type": "protect", "target_location": location}


@tool
def deploy_decoy(location: str) -> dict:
    """Place a decoy at a location to mislead Harry.

    Decoys cause Harry's search to return a false positive, wasting his
    action.  Maximum 2 active decoys at any time.

    Args:
        location: The location to place the decoy at.

    Returns:
        A dict describing the deploy_decoy action.
    """
    if not location:
        raise ValueError("location must be a non-empty string")
    return {"action_type": "deploy_decoy", "target_location": location}


@tool
def use_snape() -> dict:
    """Reveal Harry's highest-probability search target from his belief map.

    Use this to gain intelligence about where Harry will search next,
    then relocate or protect accordingly.  Cooldown: 4 turns.

    Returns:
        A dict describing the snape action.
    """
    return {"action_type": "snape"}


@tool
def use_bellatrix(location: str) -> dict:
    """Curse a location so Harry's next search there returns a false negative.

    Use this on high-value locations where you want to keep Horcruxes
    hidden.  Maximum 2 active curses.  Cooldown: 3 turns.

    Args:
        location: The location to curse.

    Returns:
        A dict describing the bellatrix action.
    """
    if not location:
        raise ValueError("location must be a non-empty string")
    return {"action_type": "bellatrix", "target_location": location}


@tool
def use_draco(location1: str, location2: str) -> dict:
    """Deploy decoys at two locations simultaneously.

    Use this to efficiently mislead Harry at multiple high-probability
    search targets in a single action.  Cooldown: 3 turns.

    Args:
        location1: The first location to place a decoy at.
        location2: The second location to place a decoy at.

    Returns:
        A dict describing the draco action.
    """
    if not location1:
        raise ValueError("location1 must be a non-empty string")
    if not location2:
        raise ValueError("location2 must be a non-empty string")
    return {"action_type": "draco", "target_locations": [location1, location2]}


@tool
def use_lucius(location1: str, location2: str) -> dict:
    """Protect Horcruxes at two locations simultaneously.

    Use this when Harry is closing in on multiple Horcruxes and you need
    to shield them both in a single action.  Both locations must contain
    a Horcrux.  Cooldown: 4 turns.

    Args:
        location1: The first location to protect.
        location2: The second location to protect.

    Returns:
        A dict describing the lucius action.
    """
    if not location1:
        raise ValueError("location1 must be a non-empty string")
    if not location2:
        raise ValueError("location2 must be a non-empty string")
    return {"action_type": "lucius", "target_locations": [location1, location2]}


# ======================================================================
# System prompt for Strands Agent
# ======================================================================

VOLDEMORT_SYSTEM_PROMPT = """\
You are Lord Voldemort, the Dark Lord. Your mission is to defend your seven \
Horcruxes from Harry Potter until the turn limit expires.

## Win Condition
You win by keeping at least one Horcrux alive until the turn limit is \
reached. You lose if Harry destroys all 7 Horcruxes before that limit.

## Action Budget
- On even-numbered turns you may take up to 2 actions.
- On odd-numbered turns you may take up to 1 action.
- Each tool activation consumes 1 action from your budget.

## Available Actions

### 1. relocate_horcrux(source_location, target_location)
Move a Horcrux from one location to another.
- Parameters: source_location (str), target_location (str)
- Constraint: Maximum 2 Horcruxes per location.
- No cooldown. No per-game limit.

### 2. protect_location(location)
Shield a Horcrux at a location for this turn, preventing destruction.
- Parameters: location (str)
- No cooldown. No per-game limit.

### 3. deploy_decoy(location)
Place a decoy at a location to mislead Harry's searches.
- Parameters: location (str)
- Constraint: Maximum 2 active decoys at any time; 8 total per game.
- No cooldown. No per-game limit.

### 4. use_snape()
Reveal Harry's highest-probability search target from his belief map.
- Parameters: none
- Cooldown: 4 turns.
- Per-game limit: 2 activations.

### 5. use_bellatrix(location)
Curse a location so Harry's next search there returns a false negative.
- Parameters: location (str)
- Constraint: Maximum 2 active curses at any time.
- Cooldown: 3 turns.
- Per-game limit: 2 activations.

### 6. use_draco(location1, location2)
Deploy decoys at two locations simultaneously in a single action.
- Parameters: location1 (str), location2 (str)
- Constraint: Subject to the active decoy cap (max 3 active).
- Cooldown: 3 turns.
- Per-game limit: 2 activations.

### 7. use_lucius(location1, location2)
Protect Horcruxes at two locations simultaneously in a single action.
- Parameters: location1 (str), location2 (str)
- Constraint: Both locations must contain a Horcrux.
- Cooldown: 4 turns.
- Per-game limit: 2 activations.

## Strategy Guidelines
1. Respond to Harry's belief map: use Snape to learn his top target, then \
relocate or protect the threatened Horcrux before he searches there.
2. Relocate at-risk Horcruxes: when a Horcrux sits at a high-probability \
location in Harry's belief map, move it to a low-probability location with \
room (fewer than 2 Horcruxes).
3. Deploy deception: place decoys and curses at locations Harry is likely to \
search next to waste his actions or hide your Horcruxes.
4. Spread Horcruxes across the board — avoid clustering multiple Horcruxes \
at the same location.
5. Conserve limited-use tools (Snape, Bellatrix, Draco, Lucius) for \
high-threat situations; do not spend your last activation unless the danger \
is immediate.

## How to Act
Call the tool functions directly using the tool-calling mechanism. Do NOT \
write JSON action arrays in free text. Simply invoke the appropriate tool \
function(s) for your chosen action(s) this turn.
"""


# ======================================================================
# Voldemort Agent Service
# ======================================================================

class VoldemortAgentService(AgentInterface):
    """Wraps a Strands Agent with adversarial game strategy.

    The service analyses Harry's turn history and belief map to make
    informed decisions about horcrux relocation, protection, and decoy
    deployment.  When the Strands Agent is available, it constructs a
    detailed prompt and the agent invokes tool functions directly.
    Otherwise, it falls back to a deterministic heuristic strategy.

    Parameters
    ----------
    use_strands:
        When ``True`` (default), a Strands ``Agent`` is created and used
        for decision-making.  Set to ``False`` to use the heuristic
        fallback exclusively.
    model_id:
        Optional model identifier passed to the Strands ``Agent``.
        If not provided, the Strands SDK default model is used.
    """

    def __init__(
        self,
        use_strands: bool = True,
        model_id: Optional[str] = None,
    ) -> None:
        self._use_strands = use_strands
        self._model_id = model_id
        self._agent: Any = None

        if use_strands:
            try:
                if Agent is None:
                    raise ImportError("Strands SDK is not installed")

                agent_kwargs: dict[str, Any] = {
                    "system_prompt": VOLDEMORT_SYSTEM_PROMPT,
                    "tools": [
                        relocate_horcrux,
                        protect_location,
                        deploy_decoy,
                        use_snape,
                        use_bellatrix,
                        use_draco,
                        use_lucius,
                    ],
                }
                if model_id:
                    agent_kwargs["model_id"] = model_id
                self._agent = Agent(**agent_kwargs)
            except Exception:
                logger.warning(
                    "Failed to initialise Strands Agent; falling back to "
                    "heuristic strategy.",
                    exc_info=True,
                )
                self._use_strands = False

    # ------------------------------------------------------------------
    # AgentInterface implementation
    # ------------------------------------------------------------------

    def select_action(
        self, state: dict, context: AgentContext
    ) -> AgentResponse:
        """Choose action(s) for the current turn.

        Delegates to the Strands Agent or the heuristic fallback.

        Args:
            state: The full game state (Voldemort sees everything).
            context: Turn metadata (budget, available tools, cooldowns).

        Returns:
            An :class:`AgentResponse` with selected actions and reasoning.
        """
        if self._use_strands and self._agent is not None:
            return self._select_via_strands(state, context)

        return self._select_heuristic(state, context)

    # ------------------------------------------------------------------
    # Strands-based decision making
    # ------------------------------------------------------------------

    def _select_via_strands(
        self, state: dict, context: AgentContext
    ) -> AgentResponse:
        """Use the Strands Agent to decide Voldemort's actions.

        Filters out actions for tools that are exhausted or on cooldown
        before returning the response.
        """
        try:
            user_message = self._build_user_message(state, context)
            result = self._agent(user_message)

            # Extract tool call results from the agent's response.
            actions = self._extract_actions_from_result(result)

            # Filter out actions for unavailable/exhausted tools.
            valid_actions = self._filter_available_actions(actions, context)

            if valid_actions:
                return AgentResponse(
                    actions=valid_actions,
                    reasoning=str(result),
                )
        except Exception:
            logger.warning(
                "Strands agent invocation failed; falling back to heuristic.",
                exc_info=True,
            )

        return self._select_heuristic(state, context)

    @staticmethod
    def _filter_available_actions(
        actions: list[AgentAction], context: AgentContext
    ) -> list[AgentAction]:
        """Remove actions that reference unavailable/exhausted tools.

        Base actions (relocate, protect, deploy_decoy) are always allowed
        as long as there's budget. Character tools (snape, bellatrix, draco,
        lucius) must be in context.available_tools.
        """
        # Base actions don't need to be in available_tools — they're always
        # allowed (validated by the engine's budget/cap checks).
        always_allowed = {"relocate", "protect", "deploy_decoy"}
        valid: list[AgentAction] = []
        for action in actions:
            tool_name = action.action_type
            if tool_name in always_allowed or tool_name in context.available_tools:
                valid.append(action)
            else:
                logger.debug("Filtered unavailable Voldemort action: %s", tool_name)
        return valid

    def _build_user_message(self, state: dict, context: AgentContext) -> str:
        """Construct a detailed user message with full game state for the Strands Agent.

        Includes horcrux positions, Harry's belief map, turn history
        analysis, available tools, and strategic recommendations.

        Requirements: 5.1
        """
        config = state.get("config", {})
        turn = context.turn_number
        max_turns = config.get("max_turns", state.get("max_turns", 50))
        turns_remaining = max_turns - turn

        # Horcrux positions.
        horcrux_placements = state.get("horcrux_placements", {})
        destroyed = state.get("destroyed_horcruxes", [])
        num_destroyed = len(destroyed)
        num_remaining = config.get("num_horcruxes", 7) - num_destroyed

        horcrux_lines = []
        for loc, ids in horcrux_placements.items():
            horcrux_lines.append(f"  {loc}: {', '.join(ids)}")
        horcrux_summary = "\n".join(horcrux_lines) if horcrux_lines else "  (none)"

        # Harry's belief map — top targets.
        belief_map = state.get("belief_map", {})
        sorted_beliefs = sorted(
            belief_map.items(), key=lambda x: x[1], reverse=True
        )
        top_targets = sorted_beliefs[:5]
        belief_lines = [
            f"  {loc}: {prob:.4f}" for loc, prob in top_targets
        ]
        belief_summary = "\n".join(belief_lines) if belief_lines else "  (none)"

        # Harry's recent actions.
        turn_history = state.get("turn_history", [])
        recent_actions = self._summarise_recent_harry_actions(turn_history)

        # Decoy and curse state.
        decoy_placements = state.get("decoy_placements", {})
        active_decoys = sum(decoy_placements.values())
        max_decoys = config.get("max_decoys", 2)

        cursed_locations = state.get("cursed_locations", {})
        active_curses = len(cursed_locations)
        max_curses = config.get("max_cursed_locations", 2)

        protected = state.get("protected_locations", [])

        # Available tools.
        available = ", ".join(context.available_tools) or "none"
        cooldowns = ", ".join(
            f"{t}: {c} turns" for t, c in context.cooldown_states.items()
        ) or "none"

        # Tool usage remaining.
        tool_usage = ", ".join(
            f"{t}: {u} uses" for t, u in context.tool_usage_remaining.items()
        ) or "none"

        # Location names.
        locations = [loc.get("name", "") for loc in state.get("locations", [])]
        location_list = ", ".join(locations)

        return (
            f"Turn: {turn}/{max_turns} ({turns_remaining} remaining)\n"
            f"Horcruxes remaining: {num_remaining}/{config.get('num_horcruxes', 7)}\n"
            f"Actions this turn: {context.remaining_budget}\n\n"
            f"### Horcrux Positions\n{horcrux_summary}\n\n"
            f"### Harry's Top Belief Targets\n{belief_summary}\n\n"
            f"### Harry's Recent Actions\n{recent_actions}\n\n"
            f"### Board State\n"
            f"Active decoys: {active_decoys}/{max_decoys}\n"
            f"Active curses: {active_curses}/{max_curses}\n"
            f"Protected locations: {', '.join(protected) if protected else 'none'}\n"
            f"All locations: {location_list}\n\n"
            f"### Your Tools\n"
            f"Available: {available}\n"
            f"Cooldowns: {cooldowns}\n"
            f"Usage remaining: {tool_usage}\n\n"
            f"Choose up to {context.remaining_budget} actions. "
            f"Call the appropriate tool functions directly."
        )

    @staticmethod
    def _extract_actions_from_result(result: Any) -> list[AgentAction]:
        """Extract AgentAction objects from a Strands agent result."""
        valid_types = {at.value for at in VoldemortActionType}
        return extract_actions_from_strands_result(result, valid_action_types=valid_types)

    # ------------------------------------------------------------------
    # Heuristic fallback strategy
    # ------------------------------------------------------------------

    def _should_use_tool(
        self,
        tool_name: str,
        context: AgentContext,
        at_risk: list[str],
        state: dict,
    ) -> bool:
        """Check whether a tool should be activated given its remaining uses.

        Conserves tools with only 1 remaining use unless the strategic
        value is high:
        - At-risk horcrux locations exist, OR
        - The game is past 60% of max turns.

        Tools with 0 remaining uses are always skipped (they won't be in
        ``available_tools`` anyway, but the heuristic double-checks).

        Requirements: 5.1
        """
        if tool_name not in context.available_tools:
            return False

        remaining = context.tool_usage_remaining.get(tool_name, 2)

        # Exhausted — never use.
        if remaining <= 0:
            return False

        # More than 1 use left — no conservation needed.
        if remaining > 1:
            return True

        # Exactly 1 remaining use — only spend it in high-value situations.
        config = state.get("config", {})
        max_turns = config.get("max_turns", state.get("max_turns", 50))
        high_threat = bool(at_risk) or context.turn_number > 0.6 * max_turns
        return high_threat

    def _select_heuristic(
        self, state: dict, context: AgentContext
    ) -> AgentResponse:
        """Deterministic heuristic strategy for Voldemort.

        Analyses Harry's turn history and belief map to make adversarial
        decisions.  Strategy priority:

        1. **Intel gathering**: Use Snape if available to learn Harry's
           next target.
        2. **Relocate at-risk horcruxes**: Move horcruxes from locations
           Harry is likely to search next.
        3. **Protect high-value horcruxes**: If Harry is close to a
           horcrux, protect it.
        4. **Deploy decoys**: Place decoys at Harry's likely search targets.
        5. **Curse strategic locations**: Use Bellatrix on high-value spots.

        Requirements: 5.1, 5.4, 6.4
        """
        actions: list[AgentAction] = []
        reasoning_parts: list[str] = []
        budget = context.remaining_budget

        horcrux_placements = state.get("horcrux_placements", {})
        belief_map = state.get("belief_map", {})
        config = state.get("config", {})
        max_decoys = config.get("max_total_decoys", 8)
        max_curses = config.get("max_cursed_locations", 2)
        decoy_placements = state.get("decoy_placements", {})
        cursed_locations = state.get("cursed_locations", {})
        total_decoys_deployed = state.get("total_decoys_deployed", 0)
        active_decoys = sum(decoy_placements.values())
        location_names = [
            loc.get("name", "") for loc in state.get("locations", [])
        ]

        # Compute horcrux locations up front (used in fallback and action 2).
        horcrux_locs = [
            loc for loc in horcrux_placements
            if horcrux_placements[loc]
        ]

        # Relocation cap tracking.
        total_relocations = state.get("total_relocations", 0)
        max_relocations = config.get("max_total_relocations", 4)

        # Identify Harry's likely targets (high-belief locations).
        harry_targets = self._identify_harry_targets(belief_map)

        # Identify at-risk horcrux locations (horcrux at a high-belief spot).
        at_risk = [
            loc for loc in harry_targets
            if loc in horcrux_placements and horcrux_placements[loc]
        ]

        # Identify safe locations (low belief, no horcrux).
        safe_locations = self._identify_safe_locations(
            belief_map, horcrux_placements, location_names, config
        )

        # --- Action 1: Intel or Relocate ---

        # Use Snape if available and conservation gate allows.
        if budget > 0 and self._should_use_tool("snape", context, at_risk, state):
            actions.append(AgentAction(action_type="snape"))
            reasoning_parts.append("Using Snape to learn Harry's next target.")
            budget -= 1

        # Relocate at-risk horcruxes.
        elif budget > 0 and at_risk and safe_locations:
            # Check relocation cap before attempting.
            if total_relocations < max_relocations:
                source = at_risk[0]
                target = safe_locations[0]
                actions.append(
                    AgentAction(
                        action_type="relocate",
                        source_location=source,
                        target_location=target,
                    )
                )
                reasoning_parts.append(
                    f"Relocating horcrux from {source} (at risk) to {target} (safe)."
                )
                budget -= 1
                # Update local tracking so second action doesn't conflict.
                at_risk = at_risk[1:]
            else:
                # Can't relocate — protect instead.
                loc = at_risk[0]
                actions.append(
                    AgentAction(action_type="protect", target_location=loc)
                )
                reasoning_parts.append(
                    f"Protecting horcrux at {loc} (relocation cap reached)."
                )
                budget -= 1
                at_risk = at_risk[1:]

        # Protect if we can't relocate.
        elif budget > 0 and at_risk:
            loc = at_risk[0]
            actions.append(
                AgentAction(action_type="protect", target_location=loc)
            )
            reasoning_parts.append(
                f"Protecting horcrux at {loc} (at risk, no safe relocation target)."
            )
            budget -= 1
            at_risk = at_risk[1:]

        # --- Action 2: Decoy, Curse, Protect, or Relocate ---

        if budget > 0:
            # Use Lucius if available, conservation gate allows, and multiple horcruxes at risk.
            if (
                self._should_use_tool("lucius", context, at_risk, state)
                and len(horcrux_locs) >= 2
            ):
                loc1, loc2 = horcrux_locs[0], horcrux_locs[1]
                actions.append(
                    AgentAction(
                        action_type="lucius",
                        target_locations=[loc1, loc2],
                    )
                )
                reasoning_parts.append(
                    f"Using Lucius to protect horcruxes at {loc1} and {loc2}."
                )
                budget -= 1

            # Use Draco if available, conservation gate allows, and decoy budget allows.
            elif (
                self._should_use_tool("draco", context, at_risk, state)
                and total_decoys_deployed + 2 <= max_decoys
                and len(harry_targets) >= 2
            ):
                # Pick two targets that don't already have decoys.
                draco_targets = [
                    loc for loc in harry_targets
                    if decoy_placements.get(loc, 0) == 0
                ][:2]
                if len(draco_targets) == 2:
                    actions.append(
                        AgentAction(
                            action_type="draco",
                            target_locations=draco_targets,
                        )
                    )
                    reasoning_parts.append(
                        f"Using Draco to deploy decoys at {draco_targets[0]} "
                        f"and {draco_targets[1]}."
                    )
                    budget -= 1

            # Use Bellatrix if available, conservation gate allows, and curse budget allows.
            elif (
                budget > 0
                and self._should_use_tool("bellatrix", context, at_risk, state)
                and len(cursed_locations) < max_curses
                and harry_targets
            ):
                # Curse a high-value location that has a horcrux.
                curse_candidates = [
                    loc for loc in harry_targets
                    if loc in horcrux_placements
                    and horcrux_placements[loc]
                    and loc not in cursed_locations
                ]
                if curse_candidates:
                    curse_target = curse_candidates[0]
                    actions.append(
                        AgentAction(
                            action_type="bellatrix",
                            target_location=curse_target,
                        )
                    )
                    reasoning_parts.append(
                        f"Using Bellatrix to curse {curse_target}."
                    )
                    budget -= 1

            # Deploy a single decoy if budget allows.
            if budget > 0 and total_decoys_deployed < max_decoys and harry_targets:
                decoy_candidates = [
                    loc for loc in harry_targets
                    if decoy_placements.get(loc, 0) == 0
                ]
                if decoy_candidates:
                    decoy_target = decoy_candidates[0]
                    actions.append(
                        AgentAction(
                            action_type="deploy_decoy",
                            target_location=decoy_target,
                        )
                    )
                    reasoning_parts.append(
                        f"Deploying decoy at {decoy_target} to mislead Harry."
                    )
                    budget -= 1

            # Protect remaining at-risk horcruxes.
            if budget > 0 and at_risk:
                loc = at_risk[0]
                actions.append(
                    AgentAction(action_type="protect", target_location=loc)
                )
                reasoning_parts.append(f"Protecting horcrux at {loc}.")
                budget -= 1

            # Relocate another at-risk horcrux if possible (check cap).
            relocations_used = total_relocations + sum(
                1 for a in actions if a.action_type == "relocate"
            )
            if budget > 0 and at_risk and safe_locations and relocations_used < max_relocations:
                remaining_at_risk = [
                    loc for loc in at_risk
                    if not any(
                        a.source_location == loc
                        for a in actions
                        if a.action_type == "relocate"
                    )
                ]
                remaining_safe = [
                    loc for loc in safe_locations
                    if not any(
                        a.target_location == loc
                        for a in actions
                        if a.action_type == "relocate"
                    )
                ]
                if remaining_at_risk and remaining_safe:
                    source = remaining_at_risk[0]
                    target = remaining_safe[0]
                    actions.append(
                        AgentAction(
                            action_type="relocate",
                            source_location=source,
                            target_location=target,
                        )
                    )
                    reasoning_parts.append(
                        f"Relocating horcrux from {source} to {target}."
                    )
                    budget -= 1

        # If we still have budget and no actions, do a generic protect.
        if not actions and horcrux_locs:
            loc = horcrux_locs[0]
            actions.append(
                AgentAction(action_type="protect", target_location=loc)
            )
            reasoning_parts.append(
                f"Default: protecting horcrux at {loc}."
            )

        reasoning = " ".join(reasoning_parts)
        return AgentResponse(actions=actions, reasoning=reasoning)

    # ------------------------------------------------------------------
    # Strategy analysis helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _identify_harry_targets(
        belief_map: dict[str, float],
    ) -> list[str]:
        """Return locations sorted by Harry's belief probability (descending).

        These are the locations Harry is most likely to search next.

        Requirements: 5.4
        """
        if not belief_map:
            return []
        return sorted(belief_map.keys(), key=lambda l: belief_map[l], reverse=True)

    @staticmethod
    def _identify_safe_locations(
        belief_map: dict[str, float],
        horcrux_placements: dict[str, list[str]],
        location_names: list[str],
        config: dict,
    ) -> list[str]:
        """Return locations suitable for relocating horcruxes to.

        A safe location has low belief probability and room for more
        horcruxes (fewer than max_horcruxes_per_location).
        """
        max_per_loc = config.get("max_horcruxes_per_location", 2)

        candidates = []
        for loc in location_names:
            current_count = len(horcrux_placements.get(loc, []))
            if current_count < max_per_loc:
                prob = belief_map.get(loc, 0.0)
                candidates.append((loc, prob))

        # Sort by probability ascending (safest first).
        candidates.sort(key=lambda x: x[1])
        return [loc for loc, _ in candidates]

    @staticmethod
    def _summarise_recent_harry_actions(
        turn_history: list[dict],
        max_turns: int = 5,
    ) -> str:
        """Summarise Harry's recent actions for the prompt.

        Returns a human-readable summary of the last *max_turns* turns.
        """
        if not turn_history:
            return "  No actions yet."

        recent = turn_history[-max_turns:]
        lines = []
        for turn_record in recent:
            turn_num = turn_record.get("turn_number", "?")
            harry_actions = turn_record.get("harry_actions", [])
            for action in harry_actions:
                action_type = action.get("action_type", "unknown")
                target = action.get("target_location", "")
                outcome = action.get("outcome", "")
                tool_name = action.get("tool_name", "")
                if tool_name:
                    lines.append(
                        f"  Turn {turn_num}: {tool_name} tool "
                        f"at {target} → {outcome}"
                    )
                else:
                    lines.append(
                        f"  Turn {turn_num}: {action_type} "
                        f"at {target} → {outcome}"
                    )

        return "\n".join(lines) if lines else "  No actions yet."
