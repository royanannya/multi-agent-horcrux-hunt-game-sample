"""Action validation for Horcrux Hunt.

Validates Harry and Voldemort actions against the current game state,
enforcing action budgets, cooldown periods, target validity, and
tool-specific constraints.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from game_engine.interfaces import AgentAction
from game_engine.models import (
    GameState,
    HarryActionType,
    VoldemortActionType,
)


@dataclass
class HarryAction:
    """A validated action for the Harry agent.

    Wraps an action type from :class:`HarryActionType` with the target
    location(s) needed by the specific action or tool.

    Attributes:
        action_type: The Harry action/tool being used.
        target_location: Primary target for single-target actions
            (search, destroy, dumbledore, neville).
    """
    action_type: HarryActionType
    target_location: Optional[str] = None


@dataclass
class VoldemortAction:
    """A validated action for the Voldemort agent.

    Wraps an action type from :class:`VoldemortActionType` with the target
    location(s) needed by the specific action or tool.

    Attributes:
        action_type: The Voldemort action/tool being used.
        target_location: Primary target for single-target actions
            (relocate target, protect, deploy_decoy, bellatrix).
        target_locations: Two target locations for dual-target tools
            (draco, lucius).
        source_location: Source location for relocate (where the horcrux
            is being moved *from*).
    """
    action_type: VoldemortActionType
    target_location: Optional[str] = None
    target_locations: Optional[list[str]] = None
    source_location: Optional[str] = None


@dataclass
class ValidationResult:
    """Result of an action validation check.

    Attributes:
        success: ``True`` if the action is valid and may be executed.
        error_message: Human-readable explanation when ``success`` is ``False``.
    """
    success: bool
    error_message: Optional[str] = None


# ---------------------------------------------------------------------------
# Cooldown configuration
# ---------------------------------------------------------------------------

HARRY_COOLDOWNS: dict[HarryActionType, int] = {
    HarryActionType.DUMBLEDORE: 3,
    HarryActionType.HERMIONE: 1,
    HarryActionType.RON: 3,
    HarryActionType.NEVILLE: 3,
}

VOLDEMORT_COOLDOWNS: dict[VoldemortActionType, int] = {
    VoldemortActionType.SNAPE: 4,
    VoldemortActionType.BELLATRIX: 3,
    VoldemortActionType.DRACO: 3,
    VoldemortActionType.LUCIUS: 4,
}

# Per-game usage limit for each Voldemort character tool.
VOLDEMORT_TOOL_USAGE_LIMIT: int = 2

# Harry tools that do NOT consume the primary action budget.
_HARRY_FREE_TOOLS: set[HarryActionType] = {
    HarryActionType.RON,
    HarryActionType.NEVILLE,
}

# Harry action types that are "tools" (have cooldowns).
_HARRY_TOOL_TYPES: set[HarryActionType] = set(HARRY_COOLDOWNS.keys())

# Voldemort action types that are "tools" (have cooldowns).
_VOLDEMORT_TOOL_TYPES: set[VoldemortActionType] = set(VOLDEMORT_COOLDOWNS.keys())


class ActionValidator:
    """Validates agent actions against current game state and rules.

    The validator checks:
    * Action budget (remaining actions this turn).
    * Cooldown periods for character tools.
    * Target location existence.
    * Tool-specific constraints (decoy limits, horcrux placement caps, etc.).
    """

    # ------------------------------------------------------------------
    # Harry validation
    # ------------------------------------------------------------------

    def validate_harry_action(
        self, action: HarryAction, state: GameState
    ) -> ValidationResult:
        """Validate a Harry action against the current game state.

        Checks performed (in order):
        1. Action budget — free tools (Ron, Neville) bypass the budget check.
        2. Cooldown — tool must not be on cooldown.
        3. Target location — must exist in the game state when required.

        Args:
            action: The proposed Harry action.
            state: The current game state.

        Returns:
            A :class:`ValidationResult` indicating success or the reason
            for rejection.
        """
        # 1. Budget check — Ron and Neville are free; others consume budget.
        if action.action_type not in _HARRY_FREE_TOOLS:
            if state.harry_action_budget_remaining <= 0:
                return ValidationResult(
                    success=False,
                    error_message=(
                        "Harry has no remaining actions this turn. "
                        f"Budget exhausted (0 remaining)."
                    ),
                )

        # 2. Cooldown check for tools.
        if action.action_type in _HARRY_TOOL_TYPES:
            tool_name = action.action_type.value
            remaining = state.harry_cooldowns.get(tool_name, 0)
            if remaining > 0:
                return ValidationResult(
                    success=False,
                    error_message=(
                        f"{tool_name.capitalize()} is on cooldown for "
                        f"{remaining} more turn(s)."
                    ),
                )

        # 3. Target location validation.
        needs_target = action.action_type in {
            HarryActionType.SEARCH,
            HarryActionType.DESTROY,
            HarryActionType.DUMBLEDORE,
            HarryActionType.NEVILLE,
        }
        if needs_target:
            if action.target_location is None:
                return ValidationResult(
                    success=False,
                    error_message=(
                        f"{action.action_type.value.capitalize()} requires a "
                        f"target location."
                    ),
                )
            location_names = {loc.name for loc in state.locations}
            if action.target_location not in location_names:
                return ValidationResult(
                    success=False,
                    error_message=(
                        f"Target location '{action.target_location}' does not "
                        f"exist in the game state."
                    ),
                )

        return ValidationResult(success=True)

    # ------------------------------------------------------------------
    # Voldemort validation
    # ------------------------------------------------------------------

    def validate_voldemort_action(
        self, action: VoldemortAction, state: GameState
    ) -> ValidationResult:
        """Validate a Voldemort action against the current game state.

        Checks performed (in order):
        1. Action budget — all Voldemort tools consume 1 of 2 actions.
        2. Usage limit — tool must not have reached per-game usage limit.
        3. Cooldown — tool must not be on cooldown.
        4. Target location existence.
        5. Tool-specific constraints (decoy cap, horcrux placement cap,
           cursed location cap, dual-target distinctness, etc.).

        Args:
            action: The proposed Voldemort action.
            state: The current game state.

        Returns:
            A :class:`ValidationResult` indicating success or the reason
            for rejection.
        """
        # 1. Budget check — all Voldemort actions consume budget.
        if state.voldemort_action_budget_remaining <= 0:
            return ValidationResult(
                success=False,
                error_message=(
                    "Voldemort has no remaining actions this turn. "
                    f"Budget exhausted (0 remaining)."
                ),
            )

        # 2. Usage limit check for tools.
        if action.action_type in _VOLDEMORT_TOOL_TYPES:
            tool_name = action.action_type.value
            usage_count = state.voldemort_tool_usage.get(tool_name, 0)
            if usage_count >= VOLDEMORT_TOOL_USAGE_LIMIT:
                return ValidationResult(
                    success=False,
                    error_message=(
                        f"{tool_name.capitalize()} has been exhausted "
                        f"({usage_count}/{VOLDEMORT_TOOL_USAGE_LIMIT} uses "
                        f"consumed) for this game session."
                    ),
                )

        # 3. Cooldown check for tools.
        if action.action_type in _VOLDEMORT_TOOL_TYPES:
            tool_name = action.action_type.value
            remaining = state.voldemort_cooldowns.get(tool_name, 0)
            if remaining > 0:
                return ValidationResult(
                    success=False,
                    error_message=(
                        f"{tool_name.capitalize()} is on cooldown for "
                        f"{remaining} more turn(s)."
                    ),
                )

        # 4 & 5. Dispatch to type-specific validators.
        dispatch = {
            VoldemortActionType.RELOCATE: self._validate_relocate,
            VoldemortActionType.PROTECT: self._validate_protect,
            VoldemortActionType.DEPLOY_DECOY: self._validate_deploy_decoy,
            VoldemortActionType.SNAPE: self._validate_snape,
            VoldemortActionType.BELLATRIX: self._validate_bellatrix,
            VoldemortActionType.DRACO: self._validate_draco,
            VoldemortActionType.LUCIUS: self._validate_lucius,
        }
        handler = dispatch.get(action.action_type)
        if handler is None:
            return ValidationResult(
                success=False,
                error_message=f"Unknown Voldemort action type: {action.action_type}",
            )
        return handler(action, state)

    # ------------------------------------------------------------------
    # Voldemort — per-action-type validators
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_relocate(
        action: VoldemortAction, state: GameState
    ) -> ValidationResult:
        """Relocate: target must exist, not exceed 2 horcruxes, and horcrux must not have been relocated before. Total relocations per game capped."""
        if action.target_location is None:
            return ValidationResult(
                success=False,
                error_message="Relocate requires a target location.",
            )
        if action.source_location is None:
            return ValidationResult(
                success=False,
                error_message="Relocate requires a source location.",
            )
        location_names = {loc.name for loc in state.locations}
        if action.target_location not in location_names:
            return ValidationResult(
                success=False,
                error_message=(
                    f"Target location '{action.target_location}' does not "
                    f"exist in the game state."
                ),
            )
        # Check total relocation cap.
        if state.total_relocations >= state.config.max_total_relocations:
            return ValidationResult(
                success=False,
                error_message=(
                    f"Voldemort has used all {state.config.max_total_relocations} "
                    f"relocations allowed this game."
                ),
            )
        # Check that the horcrux at source hasn't already been relocated.
        horcruxes_at_source = state.horcrux_placements.get(action.source_location, [])
        if not horcruxes_at_source:
            return ValidationResult(
                success=False,
                error_message=(
                    f"Source location '{action.source_location}' has no "
                    f"horcruxes to relocate."
                ),
            )
        horcrux_id = horcruxes_at_source[0]
        if horcrux_id in state.relocated_horcruxes:
            return ValidationResult(
                success=False,
                error_message=(
                    f"Horcrux '{horcrux_id}' at '{action.source_location}' "
                    f"has already been relocated and cannot be moved again."
                ),
            )
        # Check horcrux cap at target.
        horcruxes_at_target = len(
            state.horcrux_placements.get(action.target_location, [])
        )
        if horcruxes_at_target >= state.config.max_horcruxes_per_location:
            return ValidationResult(
                success=False,
                error_message=(
                    f"Target location '{action.target_location}' already "
                    f"contains {horcruxes_at_target} horcrux(es) (max "
                    f"{state.config.max_horcruxes_per_location})."
                ),
            )
        return ValidationResult(success=True)

    @staticmethod
    def _validate_protect(
        action: VoldemortAction, state: GameState
    ) -> ValidationResult:
        """Protect: target must exist."""
        if action.target_location is None:
            return ValidationResult(
                success=False,
                error_message="Protect requires a target location.",
            )
        location_names = {loc.name for loc in state.locations}
        if action.target_location not in location_names:
            return ValidationResult(
                success=False,
                error_message=(
                    f"Target location '{action.target_location}' does not "
                    f"exist in the game state."
                ),
            )
        return ValidationResult(success=True)

    @staticmethod
    def _validate_deploy_decoy(
        action: VoldemortAction, state: GameState
    ) -> ValidationResult:
        """Deploy decoy: target must exist, active decoys must not exceed 3, total must not exceed cap."""
        if action.target_location is None:
            return ValidationResult(
                success=False,
                error_message="Deploy decoy requires a target location.",
            )
        location_names = {loc.name for loc in state.locations}
        if action.target_location not in location_names:
            return ValidationResult(
                success=False,
                error_message=(
                    f"Target location '{action.target_location}' does not "
                    f"exist in the game state."
                ),
            )
        active_decoys = sum(state.decoy_placements.values())
        if active_decoys >= state.config.max_decoys:
            return ValidationResult(
                success=False,
                error_message=(
                    f"Cannot deploy decoy: {active_decoys} active decoys "
                    f"already on the board (max {state.config.max_decoys})."
                ),
            )
        if state.total_decoys_deployed >= state.config.max_total_decoys:
            return ValidationResult(
                success=False,
                error_message=(
                    f"Cannot deploy decoy: {state.total_decoys_deployed} total "
                    f"decoys already deployed this game (max {state.config.max_total_decoys})."
                ),
            )
        return ValidationResult(success=True)

    @staticmethod
    def _validate_snape(
        action: VoldemortAction, state: GameState
    ) -> ValidationResult:
        """Snape: no additional constraints beyond budget and cooldown."""
        return ValidationResult(success=True)

    @staticmethod
    def _validate_bellatrix(
        action: VoldemortAction, state: GameState
    ) -> ValidationResult:
        """Bellatrix: target must exist, max 2 active cursed locations."""
        if action.target_location is None:
            return ValidationResult(
                success=False,
                error_message="Bellatrix requires a target location.",
            )
        location_names = {loc.name for loc in state.locations}
        if action.target_location not in location_names:
            return ValidationResult(
                success=False,
                error_message=(
                    f"Target location '{action.target_location}' does not "
                    f"exist in the game state."
                ),
            )
        if len(state.cursed_locations) >= state.config.max_cursed_locations:
            return ValidationResult(
                success=False,
                error_message=(
                    f"Cannot curse location: {len(state.cursed_locations)} "
                    f"cursed locations already active (max "
                    f"{state.config.max_cursed_locations})."
                ),
            )
        return ValidationResult(success=True)

    @staticmethod
    def _validate_draco(
        action: VoldemortAction, state: GameState
    ) -> ValidationResult:
        """Draco: two distinct locations, neither has a decoy, total won't exceed 5."""
        if action.target_locations is None or len(action.target_locations) != 2:
            return ValidationResult(
                success=False,
                error_message="Draco requires exactly two target locations.",
            )
        loc1, loc2 = action.target_locations
        if loc1 == loc2:
            return ValidationResult(
                success=False,
                error_message=(
                    "Draco requires two distinct locations, but both targets "
                    f"are '{loc1}'."
                ),
            )
        location_names = {loc.name for loc in state.locations}
        for loc in (loc1, loc2):
            if loc not in location_names:
                return ValidationResult(
                    success=False,
                    error_message=(
                        f"Target location '{loc}' does not exist in the "
                        f"game state."
                    ),
                )
        # Neither location should already have a decoy.
        for loc in (loc1, loc2):
            if state.decoy_placements.get(loc, 0) > 0:
                return ValidationResult(
                    success=False,
                    error_message=(
                        f"Location '{loc}' already has a decoy. Draco "
                        f"cannot deploy to a location with an existing decoy."
                    ),
                )
        # Total decoys after deployment must not exceed max.
        active_decoys = sum(state.decoy_placements.values())
        if active_decoys + 2 > state.config.max_decoys:
            return ValidationResult(
                success=False,
                error_message=(
                    f"Deploying 2 decoys would bring the active total to "
                    f"{active_decoys + 2}, exceeding the maximum of "
                    f"{state.config.max_decoys}."
                ),
            )
        if state.total_decoys_deployed + 2 > state.config.max_total_decoys:
            return ValidationResult(
                success=False,
                error_message=(
                    f"Deploying 2 decoys would bring the game total to "
                    f"{state.total_decoys_deployed + 2}, exceeding the maximum of "
                    f"{state.config.max_total_decoys}."
                ),
            )
        return ValidationResult(success=True)

    @staticmethod
    def _validate_lucius(
        action: VoldemortAction, state: GameState
    ) -> ValidationResult:
        """Lucius: two distinct locations, both must contain a horcrux."""
        if action.target_locations is None or len(action.target_locations) != 2:
            return ValidationResult(
                success=False,
                error_message="Lucius requires exactly two target locations.",
            )
        loc1, loc2 = action.target_locations
        if loc1 == loc2:
            return ValidationResult(
                success=False,
                error_message=(
                    "Lucius requires two distinct locations, but both targets "
                    f"are '{loc1}'."
                ),
            )
        location_names = {loc.name for loc in state.locations}
        for loc in (loc1, loc2):
            if loc not in location_names:
                return ValidationResult(
                    success=False,
                    error_message=(
                        f"Target location '{loc}' does not exist in the "
                        f"game state."
                    ),
                )
        # Both locations must contain at least one horcrux.
        for loc in (loc1, loc2):
            if not state.horcrux_placements.get(loc):
                return ValidationResult(
                    success=False,
                    error_message=(
                        f"Location '{loc}' does not contain a horcrux. "
                        f"Lucius can only protect locations with horcruxes."
                    ),
                )
        return ValidationResult(success=True)
