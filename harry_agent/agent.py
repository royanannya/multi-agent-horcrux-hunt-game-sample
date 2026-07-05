"""Harry Agent service built with Strands SDK.

Wraps a Strands ``Agent`` with game-specific tools and Bayesian belief
tracking.  Implements :class:`AgentInterface` so the Game Engine can
invoke it uniformly alongside the Voldemort agent.

Requirements: 3.1, 3.2, 3.4, 3.5, 4.1, 9.1, 9.4, 13.1, 14.1, 15.1, 16.1
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from strands import Agent, tool

from game_engine.interfaces import (
    AgentAction,
    AgentContext,
    AgentInterface,
    AgentResponse,
)
from game_engine.models import Signal
from game_engine.strands_utils import extract_actions_from_strands_result
from harry_agent.belief_map import BeliefMapManager

logger = logging.getLogger(__name__)

# ======================================================================
# System prompt
# ======================================================================

HARRY_SYSTEM_PROMPT = """\
You are Harry Potter, a skilled wizard on a mission to find and destroy all \
seven Horcruxes hidden across a set of locations. You are strategic, brave, \
and methodical.

## Your Goal
Find and destroy all 7 Horcruxes before the turn limit is reached.

## Available Actions
- **search_location(location)**: Search a location for Horcrux presence. \
Returns a positive or negative signal. Positive signals may be real \
Horcruxes or decoys — you cannot tell the difference at search time.
- **destroy_horcrux(location)**: Attempt to destroy a Horcrux at a location \
where you received a positive signal. If the target is protected, the \
destruction fails. If it's a decoy, the decoy is removed.
- **dumbledore_scan(location)**: Scan a cluster of 3 adjacent locations to \
learn whether ANY Horcrux exists in that area. Costs your action for the \
turn. Cooldown: 3 turns.
- **hermione_analysis()**: Deduce where Voldemort relocated a Horcrux last \
turn. Returns the destination location or null. Costs your action. \
Cooldown: 1 turn.
- **ron_boost()**: Gain one extra action this turn (2 total). Does NOT \
consume your action. Cooldown: 3 turns.
- **neville_clear(location)**: Remove all decoys from a location. Does NOT \
consume your action. Cooldown: 3 turns.

## Strategy Guidelines
1. Use your belief map to prioritise high-probability locations.
2. Search before destroying — confirm a positive signal first.
3. Use Dumbledore scans early to narrow down regions.
4. Use Hermione when you suspect Voldemort relocated recently.
5. Use Ron boost at critical moments when you have strong leads.
6. Use Neville to clear suspected decoy locations before wasting a destroy.
7. Balance exploitation (searching top beliefs) with exploration.

## Decision Format
Analyse the current game state and your belief map, then call exactly ONE \
tool (or two if Ron boost is active). Explain your reasoning briefly.
"""


# ======================================================================
# Strands SDK tool definitions
# ======================================================================
# These are module-level functions decorated with @tool so that the
# Strands Agent can discover and invoke them.  Each returns a dict
# describing the action for the Game Engine to process.
# ======================================================================

@tool
def search_location(location: str) -> dict:
    """Search a location for Horcrux presence.

    Args:
        location: Name of the location to search.

    Returns:
        A dict describing the search action.
    """
    return {"action_type": "search", "target_location": location}


@tool
def destroy_horcrux(location: str) -> dict:
    """Attempt to destroy a Horcrux at a confirmed location.

    Args:
        location: Name of the location where a Horcrux was detected.

    Returns:
        A dict describing the destroy action.
    """
    return {"action_type": "destroy", "target_location": location}


@tool
def dumbledore_scan(location: str) -> dict:
    """Scan a cluster of 3 adjacent locations for Horcrux presence.

    Args:
        location: Centre location of the cluster to scan.

    Returns:
        A dict describing the Dumbledore scan action.
    """
    return {"action_type": "dumbledore", "target_location": location}


@tool
def hermione_analysis() -> dict:
    """Analyse Voldemort's last relocation to deduce the destination.

    Returns:
        A dict describing the Hermione analysis action.
    """
    return {"action_type": "hermione"}


@tool
def ron_boost() -> dict:
    """Activate morale boost for one extra action this turn.

    Returns:
        A dict describing the Ron boost action.
    """
    return {"action_type": "ron"}


@tool
def neville_clear(location: str) -> dict:
    """Remove all decoys from a location without consuming the primary action.

    Args:
        location: Name of the location to clear decoys from.

    Returns:
        A dict describing the Neville clear action.
    """
    return {"action_type": "neville", "target_location": location}


# ======================================================================
# Harry Agent Service
# ======================================================================

class HarryAgentService(AgentInterface):
    """Wraps the Strands SDK agent with game-specific tools and belief tracking.

    The service maintains a :class:`BeliefMapManager` that is synchronised
    with the game state's belief map each turn.  When the Strands agent
    is unavailable (e.g. during testing or when no model is configured),
    the service falls back to a deterministic heuristic strategy driven
    entirely by the belief map.

    Parameters
    ----------
    use_strands:
        When ``True`` (default), a Strands ``Agent`` is created and used
        for decision-making.  Set to ``False`` to use the heuristic
        fallback exclusively.
    model_id:
        Optional model identifier passed to the Strands ``Agent``.
    """

    def __init__(
        self,
        use_strands: bool = True,
        model_id: Optional[str] = None,
    ) -> None:
        self._use_strands = use_strands
        self._model_id = model_id
        self._agent: Optional[Agent] = None
        self._belief_manager: Optional[BeliefMapManager] = None

        if use_strands:
            try:
                agent_kwargs: dict[str, Any] = {
                    "system_prompt": HARRY_SYSTEM_PROMPT,
                    "tools": [
                        search_location,
                        destroy_horcrux,
                        dumbledore_scan,
                        hermione_analysis,
                        ron_boost,
                        neville_clear,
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

        Synchronises the internal belief map with the game state, then
        delegates to the Strands agent or the heuristic fallback.

        Args:
            state: The visible game state (horcrux positions removed).
            context: Turn metadata (budget, available tools, cooldowns).

        Returns:
            An :class:`AgentResponse` with selected actions and reasoning.
        """
        # Synchronise belief map from game state.
        # Always sync if belief_map key is present (even if empty dict),
        # to avoid using stale internal state when beliefs are reset.
        belief_data = state.get("belief_map")
        if belief_data is not None:
            if belief_data:
                self._belief_manager = BeliefMapManager.from_dict(belief_data)
            else:
                # Empty belief map — reinitialise from locations.
                locations = [loc["name"] for loc in state.get("locations", [])]
                self._belief_manager = BeliefMapManager(locations) if locations else None
        elif self._belief_manager is None:
            locations = [loc["name"] for loc in state.get("locations", [])]
            self._belief_manager = BeliefMapManager(locations) if locations else None

        if self._use_strands and self._agent is not None:
            return self._select_via_strands(state, context)

        return self._select_heuristic(state, context)

    # ------------------------------------------------------------------
    # Strands-based decision making
    # ------------------------------------------------------------------

    def _select_via_strands(
        self, state: dict, context: AgentContext
    ) -> AgentResponse:
        """Use the Strands Agent to decide Harry's action(s).

        Constructs a user message summarising the current game state and
        invokes the agent.  The agent's tool calls are captured and
        converted into :class:`AgentAction` objects.  Actions referencing
        unavailable tools are filtered out.
        """
        try:
            user_message = self._build_user_message(state, context)
            result = self._agent(user_message)

            # Extract tool call results from the agent's response.
            actions = self._extract_actions_from_result(result)

            # Filter out actions for tools that are on cooldown or unavailable.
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

        # Fallback if Strands didn't produce usable actions.
        return self._select_heuristic(state, context)

    @staticmethod
    def _filter_available_actions(
        actions: list[AgentAction], context: AgentContext
    ) -> list[AgentAction]:
        """Remove actions that reference unavailable/cooldown tools."""
        # Map action_type to the tool name in context.available_tools.
        # Free actions (ron, neville) still need availability checks.
        valid: list[AgentAction] = []
        for action in actions:
            tool_name = action.action_type
            if tool_name in context.available_tools:
                valid.append(action)
            else:
                logger.debug(
                    "Filtered unavailable action: %s", tool_name
                )
        return valid

    def _build_user_message(self, state: dict, context: AgentContext) -> str:
        """Build a concise prompt summarising the game state for the agent."""
        config = state.get("config", {})
        turn = context.turn_number
        max_turns = config.get("max_turns", state.get("max_turns", "?"))
        destroyed = state.get("destroyed_horcruxes", [])
        num_destroyed = len(destroyed)
        total_horcruxes = config.get("num_horcruxes", 7)

        # Top belief locations.
        belief_summary = ""
        if self._belief_manager:
            sorted_beliefs = sorted(
                self._belief_manager.beliefs.items(),
                key=lambda x: x[1],
                reverse=True,
            )
            top_5 = sorted_beliefs[:5]
            belief_lines = [
                f"  {loc}: {prob:.4f}" for loc, prob in top_5
            ]
            belief_summary = "\n".join(belief_lines)

        # Available tools.
        available = ", ".join(context.available_tools) or "none"
        cooldowns = ", ".join(
            f"{t}: {c} turns" for t, c in context.cooldown_states.items()
        ) or "none"

        # Searched locations.
        searched = [
            loc["name"]
            for loc in state.get("locations", [])
            if loc.get("searched", False)
        ]
        searched_str = ", ".join(searched) if searched else "none"

        return (
            f"Turn {turn}/{max_turns}. "
            f"Horcruxes destroyed: {num_destroyed}/{total_horcruxes}. "
            f"Actions remaining: {context.remaining_budget}.\n"
            f"Available tools: {available}\n"
            f"Cooldowns: {cooldowns}\n"
            f"Searched locations: {searched_str}\n"
            f"Top belief locations:\n{belief_summary}\n\n"
            f"Choose your action(s) for this turn."
        )

    @staticmethod
    def _extract_actions_from_result(result: Any) -> list[AgentAction]:
        """Extract AgentAction objects from a Strands agent result."""
        return extract_actions_from_strands_result(result)

    # ------------------------------------------------------------------
    # Heuristic fallback strategy
    # ------------------------------------------------------------------

    def _select_heuristic(
        self, state: dict, context: AgentContext
    ) -> AgentResponse:
        """Deterministic heuristic strategy driven by the belief map.

        Strategy priority:
        1. If Ron is available AND we have high-confidence targets, activate Ron.
        2. If Hermione is available and Voldemort relocated last turn, use it.
        3. If a recent location had a positive signal (was protected last time),
           search it again — search auto-destroys unprotected horcruxes.
        4. Otherwise, search the highest-belief location.
        5. Fill remaining budget with additional searches.
        6. If Neville is available, clear decoys at high-belief locations
           (only if we're NOT already searching that location this turn).

        Note: We prefer search over destroy because search auto-destroys
        unprotected horcruxes in a single action. A "hit" signal means
        the horcrux was protected at the time; re-searching is the best
        follow-up since protection expires each turn.
        """
        actions: list[AgentAction] = []
        reasoning_parts: list[str] = []
        config = state.get("config", {})
        exploration_factor = config.get("exploration_factor", 0.1)

        # Track budget: start with the remaining budget from context.
        effective_budget = context.remaining_budget

        # Check for locations with positive signals (horcrux was protected).
        # Only consider recent hits (last 3 turns) to avoid chasing relocated horcruxes.
        positive_locations = self._find_recent_positive_signal_locations(state, recency=3)
        destroyed_locations = self._find_destroyed_locations(state)

        # Filter out already-destroyed locations.
        high_value_targets = [
            loc for loc in positive_locations if loc not in destroyed_locations
        ]

        # Decide whether Ron boost is worth using: only if we have strong leads.
        has_strong_leads = len(high_value_targets) >= 1 or (
            self._belief_manager and max(self._belief_manager.beliefs.values(), default=0) > 0.3
        )
        if "ron" in context.available_tools and has_strong_leads:
            actions.append(AgentAction(action_type="ron"))
            reasoning_parts.append("Activated Ron boost for an extra action (strong leads available).")
            effective_budget += 1

        # Use Hermione if available — track Voldemort's relocations.
        # Only use if Voldemort actually relocated AND we have budget for it.
        if "hermione" in context.available_tools:
            turn_history = state.get("turn_history", [])
            voldemort_relocated = False
            if turn_history:
                last_turn = turn_history[-1]
                for vaction in last_turn.get("voldemort_actions", []):
                    if vaction.get("action_type") == "relocate":
                        voldemort_relocated = True
                        break
            if voldemort_relocated:
                actions.append(AgentAction(action_type="hermione"))
                reasoning_parts.append(
                    "Using Hermione to track Voldemort's relocation destination."
                )
                effective_budget -= 1  # Hermione consumes an action.

        # Only add search/destroy actions if we still have budget.
        paid_actions = sum(
            1 for a in actions
            if a.action_type not in ("ron", "neville")
        )

        if paid_actions < effective_budget:
            if high_value_targets and self._belief_manager:
                # Re-search the highest-belief positive location — search will
                # auto-destroy if the horcrux is no longer protected.
                best = max(high_value_targets, key=lambda l: self._belief_manager.beliefs.get(l, 0))
                actions.append(
                    AgentAction(action_type="search", target_location=best)
                )
                reasoning_parts.append(
                    f"Re-searching {best} (recently protected horcrux — search auto-destroys if unprotected now)."
                )
                paid_actions += 1
            elif self._belief_manager:
                # Default: search highest-belief location.
                target = self._belief_manager.select_target(exploration_factor)
                actions.append(
                    AgentAction(action_type="search", target_location=target)
                )
                reasoning_parts.append(
                    f"Searching {target} (highest belief probability)."
                )
                paid_actions += 1
            else:
                # No belief manager — search the first unsearched location.
                locations = state.get("locations", [])
                unsearched = [
                    loc["name"] for loc in locations if not loc.get("searched", False)
                ]
                target = unsearched[0] if unsearched else locations[0]["name"] if locations else "unknown"
                actions.append(
                    AgentAction(action_type="search", target_location=target)
                )
                reasoning_parts.append(f"Searching {target} (no belief map available).")
                paid_actions += 1

        # Fill remaining budget with additional searches.
        while self._belief_manager and paid_actions < effective_budget:
            already_targeted = {
                a.target_location for a in actions if a.target_location
            }
            sorted_beliefs = sorted(
                self._belief_manager.beliefs.items(),
                key=lambda x: x[1],
                reverse=True,
            )
            added = False
            for loc, _ in sorted_beliefs:
                if loc not in already_targeted and loc not in destroyed_locations:
                    actions.append(
                        AgentAction(action_type="search", target_location=loc)
                    )
                    reasoning_parts.append(
                        f"Also searching {loc} with remaining action budget."
                    )
                    paid_actions += 1
                    added = True
                    break
            if not added:
                break

        # If Neville is available, clear decoys at high-belief locations
        # (only at locations we're NOT already searching this turn to avoid
        # sequencing issues where search happens before decoy clearing).
        if "neville" in context.available_tools and self._belief_manager:
            already_targeted = {
                a.target_location for a in actions if a.target_location
            }
            decoy_placements = state.get("decoy_placements", {})
            decoy_locations = [
                loc for loc, count in decoy_placements.items()
                if count > 0 and loc not in already_targeted
            ]
            if decoy_locations:
                neville_target = max(
                    decoy_locations,
                    key=lambda l: self._belief_manager.beliefs.get(l, 0),
                )
                actions.append(
                    AgentAction(action_type="neville", target_location=neville_target)
                )
                reasoning_parts.append(
                    f"Using Neville to clear decoys at {neville_target} (high belief, not searched this turn)."
                )

        reasoning = " ".join(reasoning_parts)
        return AgentResponse(actions=actions, reasoning=reasoning)

    # ------------------------------------------------------------------
    # Belief map update helpers (called by Game Engine after execution)
    # ------------------------------------------------------------------

    def update_belief_on_search(
        self, location: str, signal: Signal
    ) -> None:
        """Update the belief map after a search action result."""
        if self._belief_manager:
            self._belief_manager.update_on_signal(location, signal)

    def update_belief_on_cluster(
        self, cluster: list[str], signal: bool
    ) -> None:
        """Update the belief map after a Dumbledore cluster scan."""
        if self._belief_manager:
            self._belief_manager.update_on_cluster_signal(cluster, signal)

    def update_belief_on_hermione(self, location: Optional[str]) -> None:
        """Update the belief map after a Hermione analysis result."""
        if self._belief_manager and location:
            self._belief_manager.set_max_probability(location)

    def get_belief_map(self) -> dict[str, float]:
        """Return the current belief map as a dict."""
        if self._belief_manager:
            return self._belief_manager.to_dict()
        return {}

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _find_positive_signal_locations(state: dict) -> list[str]:
        """Find locations where Harry received a positive signal (all history)."""
        positive: list[str] = []
        for turn_record in state.get("turn_history", []):
            for action in turn_record.get("harry_actions", []):
                if action.get("outcome") == "hit":
                    loc = action.get("target_location")
                    if loc and loc not in positive:
                        positive.append(loc)
        return positive

    @staticmethod
    def _find_recent_positive_signal_locations(
        state: dict, recency: int = 3
    ) -> list[str]:
        """Find locations with positive signals from the last N turns only.

        Older hits are likely stale (Voldemort may have relocated the
        horcrux), so we only consider recent ones for re-search targeting.

        Args:
            state: The visible game state dict.
            recency: Number of recent turns to consider.

        Returns:
            List of location names with recent positive signals.
        """
        turn_history = state.get("turn_history", [])
        recent_turns = turn_history[-recency:] if turn_history else []
        positive: list[str] = []
        for turn_record in recent_turns:
            for action in turn_record.get("harry_actions", []):
                if action.get("outcome") == "hit":
                    loc = action.get("target_location")
                    if loc and loc not in positive:
                        positive.append(loc)
        return positive

    @staticmethod
    def _find_destroyed_locations(state: dict) -> set[str]:
        """Find locations where a horcrux was already destroyed."""
        destroyed: set[str] = set()
        for loc in state.get("locations", []):
            if loc.get("destroyed_marker", False):
                destroyed.add(loc["name"])
        return destroyed
