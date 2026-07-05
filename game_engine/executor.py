"""Turn execution for Horcrux Hunt.

Executes validated Harry (and later Voldemort) actions against the current
game state, returning structured outcomes that the Game Engine can use to
update state and inform agents.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional

from game_engine.models import (
    ActionRecord,
    CurseInfo,
    GameState,
    HarryActionType,
    Signal,
    TurnRecord,
    VoldemortActionType,
)
from game_engine.validator import HarryAction, VoldemortAction


@dataclass
class ActionOutcome:
    """Result of executing a single agent action.

    Attributes:
        success: Whether the action achieved its primary goal.
        signal: Observation signal for search actions (POSITIVE / NEGATIVE).
        outcome_type: Short label describing what happened — e.g.
            ``"destroyed"``, ``"protected"``, ``"decoy"``, ``"empty"``,
            ``"hit"``, ``"miss"``, ``"cursed_miss"``.
        details: Human-readable description of the outcome.
        cluster_signal: Boolean result for Dumbledore cluster scan.
        relocate_destination: Location name returned by Hermione tool.
        snape_locations: Location(s) with highest belief probability (Snape tool).
    """

    success: bool
    signal: Optional[Signal] = None
    outcome_type: str = ""
    details: Optional[str] = None
    cluster_signal: Optional[bool] = None
    relocate_destination: Optional[str] = None
    snape_locations: Optional[list[str]] = None


class TurnExecutor:
    """Executes validated actions and updates game state.

    Currently implements Harry action execution.  Voldemort action
    execution will be added in a subsequent task.
    """

    # ------------------------------------------------------------------
    # Public dispatcher
    # ------------------------------------------------------------------

    def execute_harry_action(
        self, action: HarryAction, state: GameState
    ) -> ActionOutcome:
        """Execute a validated Harry action and mutate *state* in place.

        Routes to the appropriate handler based on ``action.action_type``.
        """
        dispatch = {
            HarryActionType.SEARCH: self._execute_search,
            HarryActionType.DESTROY: self._execute_destroy,
            HarryActionType.DUMBLEDORE: self._execute_dumbledore,
            HarryActionType.HERMIONE: self._execute_hermione,
            HarryActionType.RON: self._execute_ron,
            HarryActionType.NEVILLE: self._execute_neville,
        }
        handler = dispatch[action.action_type]
        return handler(action, state)

    # ------------------------------------------------------------------
    # Search handler
    # ------------------------------------------------------------------

    def _execute_search(
        self, action: HarryAction, state: GameState
    ) -> ActionOutcome:
        """Search a location for horcrux / decoy presence.

        Logic order:
        1. Cursed location → false negative, curse consumed.
        2. Horcrux present (not protected) → Combined search+destroy (DESTROYED).
        3. Horcrux present (protected) → POSITIVE signal (can't auto-destroy).
        4. Decoy-only location (no Horcrux) → Auto clear + AUTO_CLEARED.
        5. Decoy present (with Horcrux also present, protected) → 20% DECOY_DETECTED, else POSITIVE.
        6. Nothing found → NEGATIVE signal.

        The location is marked as searched and the action is recorded.
        Budget is consumed.
        """
        location_name = action.target_location

        # Mark location as searched.
        for loc in state.locations:
            if loc.name == location_name:
                loc.searched = True
                break

        # 1. Check for curse (false negative).
        if location_name in state.cursed_locations:
            del state.cursed_locations[location_name]
            outcome = ActionOutcome(
                success=False,
                signal=Signal.NEGATIVE,
                outcome_type="cursed_miss",
                details=f"Search at {location_name} returned negative (location was cursed).",
            )
            state.harry_action_budget_remaining -= 1
            self._record_harry_action(state, action, outcome)
            return outcome

        has_horcrux = bool(state.horcrux_placements.get(location_name))
        has_decoy = state.decoy_placements.get(location_name, 0) > 0
        is_protected = location_name in state.protected_locations

        # 2. Horcrux present and NOT protected → Combined search+destroy.
        if has_horcrux and not is_protected:
            horcruxes = state.horcrux_placements[location_name]
            destroyed_id = horcruxes.pop(0)
            if not horcruxes:
                del state.horcrux_placements[location_name]
            state.destroyed_horcruxes.append(destroyed_id)

            # Mark location with destruction marker.
            for loc in state.locations:
                if loc.name == location_name:
                    loc.destroyed_marker = True
                    break

            outcome = ActionOutcome(
                success=True,
                signal=Signal.DESTROYED,
                outcome_type="destroyed",
                details=f"Search at {location_name} found and destroyed horcrux '{destroyed_id}'.",
            )
            state.harry_action_budget_remaining -= 1
            self._record_harry_action(state, action, outcome)
            return outcome

        # 3. Horcrux present but protected → POSITIVE (can't auto-destroy).
        if has_horcrux and is_protected:
            # Check for decoy detection (20%) if decoy also present.
            if has_decoy and random.random() < state.config.decoy_detection_probability:
                outcome = ActionOutcome(
                    success=True,
                    signal=Signal.DECOY_DETECTED,
                    outcome_type="decoy_detected",
                    details=f"Search at {location_name} detected a decoy signal.",
                )
            else:
                outcome = ActionOutcome(
                    success=True,
                    signal=Signal.POSITIVE,
                    outcome_type="hit",
                    details=f"Search at {location_name} returned positive signal.",
                )
            state.harry_action_budget_remaining -= 1
            self._record_harry_action(state, action, outcome)
            return outcome

        # 4. Decoy-only location (no Horcrux) → Auto clear + AUTO_CLEARED.
        if has_decoy and not has_horcrux:
            decoy_count = state.decoy_placements.get(location_name, 0)
            del state.decoy_placements[location_name]
            outcome = ActionOutcome(
                success=True,
                signal=Signal.AUTO_CLEARED,
                outcome_type="auto_cleared",
                details=f"Search at {location_name} found only decoys; {decoy_count} decoy(s) auto-cleared.",
            )
            state.harry_action_budget_remaining -= 1
            self._record_harry_action(state, action, outcome)
            return outcome

        # 6. Nothing found → NEGATIVE signal.
        outcome = ActionOutcome(
            success=True,
            signal=Signal.NEGATIVE,
            outcome_type="miss",
            details=f"Search at {location_name} returned negative signal.",
        )

        state.harry_action_budget_remaining -= 1
        self._record_harry_action(state, action, outcome)
        return outcome

    # ------------------------------------------------------------------
    # Destroy handler
    # ------------------------------------------------------------------

    def _execute_destroy(
        self, action: HarryAction, state: GameState
    ) -> ActionOutcome:
        """Attempt to destroy a horcrux at the target location.

        Priority order:
        1. Protected → block destruction.
        2. Horcrux present → destroy it.
        3. Decoy present → remove decoy.
        4. Empty → inform.
        """
        location_name = action.target_location

        # 1. Protected?
        if location_name in state.protected_locations:
            outcome = ActionOutcome(
                success=False,
                outcome_type="protected",
                details=f"Horcrux at {location_name} is protected and cannot be destroyed this turn.",
            )
            state.harry_action_budget_remaining -= 1
            self._record_harry_action(state, action, outcome)
            return outcome

        # 2. Horcrux present?
        horcruxes = state.horcrux_placements.get(location_name, [])
        if horcruxes:
            destroyed_id = horcruxes.pop(0)
            if not horcruxes:
                del state.horcrux_placements[location_name]
            state.destroyed_horcruxes.append(destroyed_id)

            # Mark location with destruction marker.
            for loc in state.locations:
                if loc.name == location_name:
                    loc.destroyed_marker = True
                    break

            outcome = ActionOutcome(
                success=True,
                outcome_type="destroyed",
                details=f"Horcrux '{destroyed_id}' at {location_name} has been destroyed.",
            )
            state.harry_action_budget_remaining -= 1
            self._record_harry_action(state, action, outcome)
            return outcome

        # 3. Decoy present?
        decoy_count = state.decoy_placements.get(location_name, 0)
        if decoy_count > 0:
            state.decoy_placements[location_name] = decoy_count - 1
            if state.decoy_placements[location_name] <= 0:
                del state.decoy_placements[location_name]

            outcome = ActionOutcome(
                success=False,
                outcome_type="decoy",
                details=f"Target at {location_name} was a decoy.",
            )
            state.harry_action_budget_remaining -= 1
            self._record_harry_action(state, action, outcome)
            return outcome

        # 4. Empty.
        outcome = ActionOutcome(
            success=False,
            outcome_type="empty",
            details=f"No horcrux or decoy at {location_name}.",
        )
        state.harry_action_budget_remaining -= 1
        self._record_harry_action(state, action, outcome)
        return outcome

    # ------------------------------------------------------------------
    # Dumbledore tool handler
    # ------------------------------------------------------------------

    def _execute_dumbledore(
        self, action: HarryAction, state: GameState
    ) -> ActionOutcome:
        """Evaluate a 3-location cluster for horcrux presence.

        Returns a boolean cluster signal (True if any horcrux in cluster).
        Sets cooldown to 3 turns and consumes action budget.
        """
        location_name = action.target_location

        # Build cluster: target + its 2 nearest adjacents.
        adjacents = state.adjacency.get(location_name, [])
        cluster = [location_name] + adjacents[:2]

        # Check if any location in the cluster has a horcrux.
        found = any(
            bool(state.horcrux_placements.get(loc))
            for loc in cluster
        )

        state.harry_cooldowns["dumbledore"] = 3
        state.harry_tools_used.add("dumbledore")
        state.harry_action_budget_remaining -= 1

        outcome = ActionOutcome(
            success=True,
            cluster_signal=found,
            outcome_type="cluster_hit" if found else "cluster_miss",
            details=(
                f"Dumbledore scan of cluster {cluster}: "
                f"{'horcrux detected' if found else 'no horcrux detected'}."
            ),
        )
        self._record_harry_action(state, action, outcome)
        return outcome

    # ------------------------------------------------------------------
    # Hermione tool handler
    # ------------------------------------------------------------------

    def _execute_hermione(
        self, action: HarryAction, state: GameState
    ) -> ActionOutcome:
        """Deduce the destination of Voldemort's last relocation.

        Looks at the previous turn's Voldemort actions for a Relocate_Action
        and returns its target_location.  Returns None if no relocation found.
        Sets cooldown to 4 turns and consumes action budget.
        """
        relocate_dest: Optional[str] = None

        if state.turn_history:
            prev_turn = state.turn_history[-1]
            # Walk backwards through Voldemort actions to find the last relocate.
            for vaction in reversed(prev_turn.voldemort_actions):
                if vaction.action_type == VoldemortActionType.RELOCATE.value:
                    relocate_dest = vaction.target_location
                    break

        state.harry_cooldowns["hermione"] = 1
        state.harry_tools_used.add("hermione")
        state.harry_action_budget_remaining -= 1

        if relocate_dest:
            outcome = ActionOutcome(
                success=True,
                relocate_destination=relocate_dest,
                outcome_type="hermione_hit",
                details=f"Hermione deduced relocation destination: {relocate_dest}.",
            )
        else:
            outcome = ActionOutcome(
                success=True,
                relocate_destination=None,
                outcome_type="hermione_miss",
                details="Hermione found no relocation in the previous turn.",
            )

        self._record_harry_action(state, action, outcome)
        return outcome

    # ------------------------------------------------------------------
    # Ron tool handler
    # ------------------------------------------------------------------

    def _execute_ron(
        self, action: HarryAction, state: GameState
    ) -> ActionOutcome:
        """Grant Harry one extra action this turn.

        Sets budget to current budget + 1 (grants one extra action).
        Sets cooldown to 3 turns.
        Does NOT consume action budget (free tool).
        """
        state.harry_action_budget_remaining += 1
        state.harry_cooldowns["ron"] = 3
        state.harry_tools_used.add("ron")

        outcome = ActionOutcome(
            success=True,
            outcome_type="ron_boost",
            details=f"Ron boost activated — Harry has {state.harry_action_budget_remaining} actions this turn.",
        )
        self._record_harry_action(state, action, outcome)
        return outcome

    # ------------------------------------------------------------------
    # Neville tool handler
    # ------------------------------------------------------------------

    def _execute_neville(
        self, action: HarryAction, state: GameState
    ) -> ActionOutcome:
        """Remove all decoys at the specified location.

        Decrements the active decoy count accordingly.
        Sets cooldown to 3 turns.
        Does NOT consume action budget (free tool).
        """
        location_name = action.target_location
        decoy_count = state.decoy_placements.get(location_name, 0)

        if decoy_count > 0:
            # Remove all decoys at this location.
            del state.decoy_placements[location_name]
            outcome = ActionOutcome(
                success=True,
                outcome_type="neville_cleared",
                details=f"Neville removed {decoy_count} decoy(s) from {location_name}.",
            )
        else:
            outcome = ActionOutcome(
                success=True,
                outcome_type="neville_empty",
                details=f"No decoys found at {location_name}.",
            )

        state.harry_cooldowns["neville"] = 3
        state.harry_tools_used.add("neville")
        self._record_harry_action(state, action, outcome)
        return outcome

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _record_harry_action(
        state: GameState,
        action: HarryAction,
        outcome: ActionOutcome,
    ) -> None:
        """Append an ActionRecord for this Harry action to the current turn."""
        # Determine if this is a tool action.
        tool_types = {
            HarryActionType.DUMBLEDORE,
            HarryActionType.HERMIONE,
            HarryActionType.RON,
            HarryActionType.NEVILLE,
        }
        is_tool = action.action_type in tool_types

        record = ActionRecord(
            agent="harry",
            action_type="tool" if is_tool else action.action_type.value,
            tool_name=action.action_type.value if is_tool else None,
            target_location=action.target_location,
            outcome=outcome.outcome_type,
            details=outcome.details,
        )

        # Ensure there is a TurnRecord for the current turn.
        if not state.turn_history or state.turn_history[-1].turn_number != state.turn_number:
            state.turn_history.append(
                TurnRecord(turn_number=state.turn_number)
            )

        state.turn_history[-1].harry_actions.append(record)

    # ==================================================================
    # Turn lifecycle management
    # ==================================================================

    def begin_turn_cleanup(self, state: GameState) -> None:
        """Perform start-of-turn housekeeping.

        1. Remove all protections (they last one turn only — Req 5.3).
        2. Remove expired cursed locations (3-turn limit — Req 18.3).
        3. Reset action budgets (Harry=1, Voldemort=2 — Req 12.1, 12.2).
        4. Decrement all cooldowns by 1; remove entries that reach 0 or below
           (Req 15.5, 17.6).
        """
        # 1. Clear protections.
        state.protected_locations.clear()

        # 2. Expire cursed locations past their turn limit.
        expired = [
            loc
            for loc, curse in state.cursed_locations.items()
            if curse.expires_on_turn <= state.turn_number
        ]
        for loc in expired:
            del state.cursed_locations[loc]

        # 3. Reset action budgets.
        state.harry_action_budget_remaining = state.config.harry_action_budget
        if state.turn_number % 2 == 0:
            state.voldemort_action_budget_remaining = state.config.voldemort_action_budget_even
        else:
            state.voldemort_action_budget_remaining = state.config.voldemort_action_budget_odd

        # 4. Decrement cooldowns and prune expired ones.
        for cooldowns in (state.harry_cooldowns, state.voldemort_cooldowns):
            to_remove: list[str] = []
            for tool_name in cooldowns:
                cooldowns[tool_name] -= 1
                if cooldowns[tool_name] <= 0:
                    to_remove.append(tool_name)
            for tool_name in to_remove:
                del cooldowns[tool_name]

    def end_turn(self, state: GameState) -> None:
        """Finalize the current turn by incrementing the turn counter (Req 2.5)."""
        state.turn_number += 1

    # ==================================================================
    # Voldemort action execution
    # ==================================================================

    # ------------------------------------------------------------------
    # Public dispatcher
    # ------------------------------------------------------------------

    def execute_voldemort_action(
        self, action: VoldemortAction, state: GameState
    ) -> ActionOutcome:
        """Execute a validated Voldemort action and mutate *state* in place.

        Routes to the appropriate handler based on ``action.action_type``.
        """
        dispatch = {
            VoldemortActionType.RELOCATE: self._execute_relocate,
            VoldemortActionType.PROTECT: self._execute_protect,
            VoldemortActionType.DEPLOY_DECOY: self._execute_deploy_decoy,
            VoldemortActionType.SNAPE: self._execute_snape,
            VoldemortActionType.BELLATRIX: self._execute_bellatrix,
            VoldemortActionType.DRACO: self._execute_draco,
            VoldemortActionType.LUCIUS: self._execute_lucius,
        }
        handler = dispatch[action.action_type]
        return handler(action, state)

    # ------------------------------------------------------------------
    # Relocate handler
    # ------------------------------------------------------------------

    def _execute_relocate(
        self, action: VoldemortAction, state: GameState
    ) -> ActionOutcome:
        """Move a horcrux from source_location to target_location.

        Removes the horcrux ID from the source placement list and adds it
        to the target placement list.  Consumes one Voldemort action.

        Includes a defensive cap check to ensure no location exceeds
        ``max_horcruxes_per_location`` even if the validator was bypassed.
        """
        source = action.source_location
        target = action.target_location

        # Defensive: ensure source actually has a horcrux to relocate.
        if not state.horcrux_placements.get(source):
            outcome = ActionOutcome(
                success=False,
                outcome_type="relocate_failed",
                details=f"No horcrux at source '{source}' to relocate.",
            )
            self._record_voldemort_action(state, action, outcome)
            return outcome

        # Defensive: enforce per-location cap at target.
        max_per_loc = state.config.max_horcruxes_per_location
        current_at_target = len(state.horcrux_placements.get(target, []))
        if current_at_target >= max_per_loc:
            outcome = ActionOutcome(
                success=False,
                outcome_type="relocate_failed",
                details=(
                    f"Target '{target}' already has {current_at_target} "
                    f"horcrux(es) (max {max_per_loc}). Relocation blocked."
                ),
            )
            self._record_voldemort_action(state, action, outcome)
            return outcome

        # Pop the first horcrux from the source location.
        horcrux_id = state.horcrux_placements[source].pop(0)
        if not state.horcrux_placements[source]:
            del state.horcrux_placements[source]

        # Add to target location.
        state.horcrux_placements.setdefault(target, []).append(horcrux_id)

        # Mark this horcrux as relocated (cannot be moved again).
        state.relocated_horcruxes.add(horcrux_id)

        # Increment total relocation counter.
        state.total_relocations += 1

        state.voldemort_action_budget_remaining -= 1

        outcome = ActionOutcome(
            success=True,
            outcome_type="relocated",
            details=f"Horcrux '{horcrux_id}' relocated from {source} to {target}.",
        )
        self._record_voldemort_action(state, action, outcome)
        return outcome

    # ------------------------------------------------------------------
    # Protect handler
    # ------------------------------------------------------------------

    def _execute_protect(
        self, action: VoldemortAction, state: GameState
    ) -> ActionOutcome:
        """Mark a location as protected for the current turn.

        Adds the target location to ``state.protected_locations``.
        Consumes one Voldemort action.
        """
        location_name = action.target_location
        state.protected_locations.add(location_name)
        state.voldemort_action_budget_remaining -= 1

        outcome = ActionOutcome(
            success=True,
            outcome_type="protected",
            details=f"Location {location_name} is now protected for this turn.",
        )
        self._record_voldemort_action(state, action, outcome)
        return outcome

    # ------------------------------------------------------------------
    # Deploy Decoy handler
    # ------------------------------------------------------------------

    def _execute_deploy_decoy(
        self, action: VoldemortAction, state: GameState
    ) -> ActionOutcome:
        """Place a decoy at the target location.

        Increments ``decoy_placements[target_location]`` by 1.
        Consumes one Voldemort action.
        """
        location_name = action.target_location
        state.decoy_placements[location_name] = (
            state.decoy_placements.get(location_name, 0) + 1
        )
        state.total_decoys_deployed += 1
        state.voldemort_action_budget_remaining -= 1

        outcome = ActionOutcome(
            success=True,
            outcome_type="decoy_deployed",
            details=f"Decoy deployed at {location_name}.",
        )
        self._record_voldemort_action(state, action, outcome)
        return outcome

    # ------------------------------------------------------------------
    # Snape tool handler
    # ------------------------------------------------------------------

    def _execute_snape(
        self, action: VoldemortAction, state: GameState
    ) -> ActionOutcome:
        """Return the location(s) with the highest probability in Harry's belief map.

        If there are ties, all tied locations are returned.
        Sets cooldown to 2 turns and consumes one Voldemort action.
        """
        belief_map = state.belief_map
        max_prob = max(belief_map.values())
        top_locations = sorted(
            loc for loc, prob in belief_map.items() if prob == max_prob
        )

        state.voldemort_cooldowns["snape"] = 4
        state.voldemort_action_budget_remaining -= 1
        state.voldemort_tool_usage[action.action_type.value] = state.voldemort_tool_usage.get(action.action_type.value, 0) + 1

        outcome = ActionOutcome(
            success=True,
            outcome_type="snape_intel",
            snape_locations=top_locations,
            details=(
                f"Snape reveals Harry's top target(s): {', '.join(top_locations)} "
                f"(probability {max_prob:.4f})."
            ),
        )
        self._record_voldemort_action(state, action, outcome)
        return outcome

    # ------------------------------------------------------------------
    # Bellatrix tool handler
    # ------------------------------------------------------------------

    def _execute_bellatrix(
        self, action: VoldemortAction, state: GameState
    ) -> ActionOutcome:
        """Mark a location as cursed with a 3-turn expiry.

        Adds a ``CurseInfo`` to ``state.cursed_locations``.
        Sets cooldown to 3 turns and consumes one Voldemort action.
        """
        location_name = action.target_location
        state.cursed_locations[location_name] = CurseInfo(
            placed_on_turn=state.turn_number,
            expires_on_turn=state.turn_number + 3,
        )

        state.voldemort_cooldowns["bellatrix"] = 3
        state.voldemort_action_budget_remaining -= 1
        state.voldemort_tool_usage[action.action_type.value] = state.voldemort_tool_usage.get(action.action_type.value, 0) + 1

        outcome = ActionOutcome(
            success=True,
            outcome_type="cursed",
            details=(
                f"Bellatrix cursed {location_name} (expires turn "
                f"{state.turn_number + 3})."
            ),
        )
        self._record_voldemort_action(state, action, outcome)
        return outcome

    # ------------------------------------------------------------------
    # Draco tool handler
    # ------------------------------------------------------------------

    def _execute_draco(
        self, action: VoldemortAction, state: GameState
    ) -> ActionOutcome:
        """Deploy decoys at two locations simultaneously.

        Increments ``decoy_placements`` for each of the two target locations.
        Sets cooldown to 3 turns and consumes one Voldemort action.
        """
        loc1, loc2 = action.target_locations
        state.decoy_placements[loc1] = state.decoy_placements.get(loc1, 0) + 1
        state.decoy_placements[loc2] = state.decoy_placements.get(loc2, 0) + 1

        state.voldemort_cooldowns["draco"] = 3
        state.voldemort_action_budget_remaining -= 1
        state.total_decoys_deployed += 2
        state.voldemort_tool_usage[action.action_type.value] = state.voldemort_tool_usage.get(action.action_type.value, 0) + 1

        outcome = ActionOutcome(
            success=True,
            outcome_type="draco_deployed",
            details=f"Draco deployed decoys at {loc1} and {loc2}.",
        )
        self._record_voldemort_action(state, action, outcome)
        return outcome

    # ------------------------------------------------------------------
    # Lucius tool handler
    # ------------------------------------------------------------------

    def _execute_lucius(
        self, action: VoldemortAction, state: GameState
    ) -> ActionOutcome:
        """Protect horcruxes at two locations simultaneously.

        Adds both locations to ``state.protected_locations``.
        Sets cooldown to 4 turns and consumes one Voldemort action.
        """
        loc1, loc2 = action.target_locations
        state.protected_locations.add(loc1)
        state.protected_locations.add(loc2)

        state.voldemort_cooldowns["lucius"] = 4
        state.voldemort_action_budget_remaining -= 1
        state.voldemort_tool_usage[action.action_type.value] = state.voldemort_tool_usage.get(action.action_type.value, 0) + 1

        outcome = ActionOutcome(
            success=True,
            outcome_type="lucius_protected",
            details=f"Lucius protected {loc1} and {loc2}.",
        )
        self._record_voldemort_action(state, action, outcome)
        return outcome

    # ------------------------------------------------------------------
    # Voldemort recording helper
    # ------------------------------------------------------------------

    @staticmethod
    def _record_voldemort_action(
        state: GameState,
        action: VoldemortAction,
        outcome: ActionOutcome,
    ) -> None:
        """Append an ActionRecord for this Voldemort action to the current turn."""
        tool_types = {
            VoldemortActionType.SNAPE,
            VoldemortActionType.BELLATRIX,
            VoldemortActionType.DRACO,
            VoldemortActionType.LUCIUS,
        }
        is_tool = action.action_type in tool_types

        record = ActionRecord(
            agent="voldemort",
            action_type="tool" if is_tool else action.action_type.value,
            tool_name=action.action_type.value if is_tool else None,
            target_location=action.target_location,
            target_locations=action.target_locations,
            outcome=outcome.outcome_type,
            details=outcome.details,
        )

        # Ensure there is a TurnRecord for the current turn.
        if not state.turn_history or state.turn_history[-1].turn_number != state.turn_number:
            state.turn_history.append(
                TurnRecord(turn_number=state.turn_number)
            )

        state.turn_history[-1].voldemort_actions.append(record)
