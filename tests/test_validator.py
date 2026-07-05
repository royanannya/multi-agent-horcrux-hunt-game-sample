"""Tests for ActionValidator — Harry and Voldemort action validation."""

from __future__ import annotations

import pytest

from game_engine.models import (
    CurseInfo,
    GameConfig,
    GameResult,
    GameState,
    HarryActionType,
    Location,
    TurnRecord,
    VoldemortActionType,
)
from game_engine.validator import (
    ActionValidator,
    HarryAction,
    ValidationResult,
    VoldemortAction,
)


# ---------------------------------------------------------------------------
# Helpers — use shared fixture from conftest.py
# ---------------------------------------------------------------------------

from tests.conftest import make_game_state as _make_state


validator = ActionValidator()


# ===================================================================
# Task 2.2 — Harry action validation
# ===================================================================

class TestHarryBudget:
    """Action budget enforcement for Harry."""

    def test_valid_search_with_budget(self):
        state = _make_state(harry_action_budget_remaining=1)
        action = HarryAction(action_type=HarryActionType.SEARCH, target_location="loc_0")
        result = validator.validate_harry_action(action, state)
        assert result.success is True

    def test_search_rejected_when_budget_exhausted(self):
        state = _make_state(harry_action_budget_remaining=0)
        action = HarryAction(action_type=HarryActionType.SEARCH, target_location="loc_0")
        result = validator.validate_harry_action(action, state)
        assert result.success is False
        assert "no remaining actions" in result.error_message.lower()

    def test_ron_does_not_consume_budget(self):
        """Ron is free — should pass even with 0 budget."""
        state = _make_state(harry_action_budget_remaining=0)
        action = HarryAction(action_type=HarryActionType.RON)
        result = validator.validate_harry_action(action, state)
        assert result.success is True

    def test_neville_does_not_consume_budget(self):
        """Neville is free — should pass even with 0 budget."""
        state = _make_state(harry_action_budget_remaining=0)
        action = HarryAction(action_type=HarryActionType.NEVILLE, target_location="loc_0")
        result = validator.validate_harry_action(action, state)
        assert result.success is True

    def test_destroy_with_budget_2_ron_boost(self):
        """With Ron boost, budget is 2 — destroy should work."""
        state = _make_state(harry_action_budget_remaining=2)
        action = HarryAction(action_type=HarryActionType.DESTROY, target_location="loc_0")
        result = validator.validate_harry_action(action, state)
        assert result.success is True


class TestHarryCooldowns:
    """Cooldown enforcement for Harry tools."""

    def test_dumbledore_on_cooldown_rejected(self):
        state = _make_state(harry_cooldowns={"dumbledore": 2})
        action = HarryAction(action_type=HarryActionType.DUMBLEDORE, target_location="loc_0")
        result = validator.validate_harry_action(action, state)
        assert result.success is False
        assert "cooldown" in result.error_message.lower()
        assert "2" in result.error_message

    def test_dumbledore_off_cooldown_accepted(self):
        state = _make_state(harry_cooldowns={"dumbledore": 0})
        action = HarryAction(action_type=HarryActionType.DUMBLEDORE, target_location="loc_0")
        result = validator.validate_harry_action(action, state)
        assert result.success is True

    def test_hermione_on_cooldown_rejected(self):
        state = _make_state(harry_cooldowns={"hermione": 3})
        action = HarryAction(action_type=HarryActionType.HERMIONE)
        result = validator.validate_harry_action(action, state)
        assert result.success is False
        assert "cooldown" in result.error_message.lower()

    def test_ron_on_cooldown_rejected(self):
        state = _make_state(harry_cooldowns={"ron": 4})
        action = HarryAction(action_type=HarryActionType.RON)
        result = validator.validate_harry_action(action, state)
        assert result.success is False

    def test_neville_on_cooldown_rejected(self):
        state = _make_state(harry_cooldowns={"neville": 1})
        action = HarryAction(action_type=HarryActionType.NEVILLE, target_location="loc_0")
        result = validator.validate_harry_action(action, state)
        assert result.success is False


class TestHarryTargetLocation:
    """Target location validation for Harry."""

    def test_search_invalid_location_rejected(self):
        state = _make_state()
        action = HarryAction(action_type=HarryActionType.SEARCH, target_location="nonexistent")
        result = validator.validate_harry_action(action, state)
        assert result.success is False
        assert "does not exist" in result.error_message.lower()

    def test_search_missing_target_rejected(self):
        state = _make_state()
        action = HarryAction(action_type=HarryActionType.SEARCH, target_location=None)
        result = validator.validate_harry_action(action, state)
        assert result.success is False
        assert "requires a target" in result.error_message.lower()

    def test_destroy_valid_location_accepted(self):
        """Destroy only checks location exists — not whether horcrux is there."""
        state = _make_state()
        action = HarryAction(action_type=HarryActionType.DESTROY, target_location="loc_5")
        result = validator.validate_harry_action(action, state)
        assert result.success is True

    def test_hermione_no_target_needed(self):
        """Hermione doesn't need a target location."""
        state = _make_state()
        action = HarryAction(action_type=HarryActionType.HERMIONE)
        result = validator.validate_harry_action(action, state)
        assert result.success is True

    def test_ron_no_target_needed(self):
        """Ron doesn't need a target location."""
        state = _make_state()
        action = HarryAction(action_type=HarryActionType.RON)
        result = validator.validate_harry_action(action, state)
        assert result.success is True


# ===================================================================
# Task 2.3 — Voldemort action validation
# ===================================================================

class TestVoldemortBudget:
    """Action budget enforcement for Voldemort."""

    def test_valid_relocate_with_budget(self):
        state = _make_state(
            voldemort_action_budget_remaining=2,
            horcrux_placements={"loc_1": ["h1"]},
        )
        action = VoldemortAction(
            action_type=VoldemortActionType.RELOCATE,
            source_location="loc_1",
            target_location="loc_0",
        )
        result = validator.validate_voldemort_action(action, state)
        assert result.success is True

    def test_action_rejected_when_budget_exhausted(self):
        state = _make_state(voldemort_action_budget_remaining=0)
        action = VoldemortAction(
            action_type=VoldemortActionType.PROTECT,
            target_location="loc_0",
        )
        result = validator.validate_voldemort_action(action, state)
        assert result.success is False
        assert "no remaining actions" in result.error_message.lower()


class TestVoldemortCooldowns:
    """Cooldown enforcement for Voldemort tools."""

    def test_snape_on_cooldown_rejected(self):
        state = _make_state(voldemort_cooldowns={"snape": 1})
        action = VoldemortAction(action_type=VoldemortActionType.SNAPE)
        result = validator.validate_voldemort_action(action, state)
        assert result.success is False
        assert "cooldown" in result.error_message.lower()

    def test_snape_off_cooldown_accepted(self):
        state = _make_state(voldemort_cooldowns={"snape": 0})
        action = VoldemortAction(action_type=VoldemortActionType.SNAPE)
        result = validator.validate_voldemort_action(action, state)
        assert result.success is True

    def test_bellatrix_on_cooldown_rejected(self):
        state = _make_state(voldemort_cooldowns={"bellatrix": 2})
        action = VoldemortAction(
            action_type=VoldemortActionType.BELLATRIX,
            target_location="loc_0",
        )
        result = validator.validate_voldemort_action(action, state)
        assert result.success is False

    def test_draco_on_cooldown_rejected(self):
        state = _make_state(voldemort_cooldowns={"draco": 1})
        action = VoldemortAction(
            action_type=VoldemortActionType.DRACO,
            target_locations=["loc_0", "loc_1"],
        )
        result = validator.validate_voldemort_action(action, state)
        assert result.success is False

    def test_lucius_on_cooldown_rejected(self):
        state = _make_state(voldemort_cooldowns={"lucius": 3})
        action = VoldemortAction(
            action_type=VoldemortActionType.LUCIUS,
            target_locations=["loc_0", "loc_1"],
        )
        result = validator.validate_voldemort_action(action, state)
        assert result.success is False


class TestRelocateValidation:
    """Relocate-specific validation."""

    def test_relocate_to_full_location_rejected(self):
        state = _make_state(
            horcrux_placements={"loc_0": ["h1", "h2"], "loc_1": ["h3"]},
        )
        action = VoldemortAction(
            action_type=VoldemortActionType.RELOCATE,
            source_location="loc_1",
            target_location="loc_0",
        )
        result = validator.validate_voldemort_action(action, state)
        assert result.success is False
        assert "already contains" in result.error_message.lower()

    def test_relocate_to_location_with_one_horcrux_accepted(self):
        state = _make_state(
            horcrux_placements={"loc_0": ["h1"], "loc_1": ["h2"]},
        )
        action = VoldemortAction(
            action_type=VoldemortActionType.RELOCATE,
            source_location="loc_1",
            target_location="loc_0",
        )
        result = validator.validate_voldemort_action(action, state)
        assert result.success is True

    def test_relocate_invalid_location_rejected(self):
        state = _make_state(
            horcrux_placements={"loc_0": ["h1"]},
        )
        action = VoldemortAction(
            action_type=VoldemortActionType.RELOCATE,
            source_location="loc_0",
            target_location="nonexistent",
        )
        result = validator.validate_voldemort_action(action, state)
        assert result.success is False
        assert "does not exist" in result.error_message.lower()

    def test_relocate_missing_target_rejected(self):
        state = _make_state()
        action = VoldemortAction(
            action_type=VoldemortActionType.RELOCATE,
            source_location="loc_0",
            target_location=None,
        )
        result = validator.validate_voldemort_action(action, state)
        assert result.success is False

    def test_relocate_already_relocated_horcrux_rejected(self):
        state = _make_state(
            horcrux_placements={"loc_0": ["h1"]},
            relocated_horcruxes={"h1"},
        )
        action = VoldemortAction(
            action_type=VoldemortActionType.RELOCATE,
            source_location="loc_0",
            target_location="loc_1",
        )
        result = validator.validate_voldemort_action(action, state)
        assert result.success is False
        assert "already been relocated" in result.error_message.lower()


class TestDeployDecoyValidation:
    """Deploy decoy validation."""

    def test_deploy_decoy_at_max_rejected(self):
        state = _make_state(
            decoy_placements={"loc_0": 1, "loc_1": 1, "loc_2": 1},
        )
        action = VoldemortAction(
            action_type=VoldemortActionType.DEPLOY_DECOY,
            target_location="loc_3",
        )
        result = validator.validate_voldemort_action(action, state)
        assert result.success is False
        assert "3" in result.error_message or "max" in result.error_message.lower()

    def test_deploy_decoy_under_max_accepted(self):
        state = _make_state(
            decoy_placements={"loc_0": 1, "loc_1": 1},
        )
        action = VoldemortAction(
            action_type=VoldemortActionType.DEPLOY_DECOY,
            target_location="loc_3",
        )
        result = validator.validate_voldemort_action(action, state)
        assert result.success is True


class TestBellatrixValidation:
    """Bellatrix-specific validation."""

    def test_bellatrix_at_max_cursed_rejected(self):
        state = _make_state(
            cursed_locations={
                "loc_0": CurseInfo(placed_on_turn=1, expires_on_turn=4),
                "loc_1": CurseInfo(placed_on_turn=1, expires_on_turn=4),
            },
        )
        action = VoldemortAction(
            action_type=VoldemortActionType.BELLATRIX,
            target_location="loc_2",
        )
        result = validator.validate_voldemort_action(action, state)
        assert result.success is False
        assert "cursed" in result.error_message.lower()

    def test_bellatrix_under_max_cursed_accepted(self):
        state = _make_state(
            cursed_locations={
                "loc_0": CurseInfo(placed_on_turn=1, expires_on_turn=4),
            },
        )
        action = VoldemortAction(
            action_type=VoldemortActionType.BELLATRIX,
            target_location="loc_2",
        )
        result = validator.validate_voldemort_action(action, state)
        assert result.success is True

    def test_bellatrix_invalid_location_rejected(self):
        state = _make_state()
        action = VoldemortAction(
            action_type=VoldemortActionType.BELLATRIX,
            target_location="nonexistent",
        )
        result = validator.validate_voldemort_action(action, state)
        assert result.success is False


class TestDracoValidation:
    """Draco-specific validation."""

    def test_draco_valid_two_locations(self):
        state = _make_state()
        action = VoldemortAction(
            action_type=VoldemortActionType.DRACO,
            target_locations=["loc_0", "loc_1"],
        )
        result = validator.validate_voldemort_action(action, state)
        assert result.success is True

    def test_draco_same_location_rejected(self):
        state = _make_state()
        action = VoldemortAction(
            action_type=VoldemortActionType.DRACO,
            target_locations=["loc_0", "loc_0"],
        )
        result = validator.validate_voldemort_action(action, state)
        assert result.success is False
        assert "distinct" in result.error_message.lower()

    def test_draco_location_already_has_decoy_rejected(self):
        state = _make_state(decoy_placements={"loc_0": 1})
        action = VoldemortAction(
            action_type=VoldemortActionType.DRACO,
            target_locations=["loc_0", "loc_1"],
        )
        result = validator.validate_voldemort_action(action, state)
        assert result.success is False
        assert "already has a decoy" in result.error_message.lower()

    def test_draco_would_exceed_max_decoys_rejected(self):
        state = _make_state(
            decoy_placements={"loc_2": 1, "loc_3": 1},  # 2 active, adding 2 would exceed 3
        )
        action = VoldemortAction(
            action_type=VoldemortActionType.DRACO,
            target_locations=["loc_0", "loc_1"],
        )
        result = validator.validate_voldemort_action(action, state)
        assert result.success is False
        assert "exceed" in result.error_message.lower()

    def test_draco_missing_locations_rejected(self):
        state = _make_state()
        action = VoldemortAction(
            action_type=VoldemortActionType.DRACO,
            target_locations=None,
        )
        result = validator.validate_voldemort_action(action, state)
        assert result.success is False

    def test_draco_invalid_location_rejected(self):
        state = _make_state()
        action = VoldemortAction(
            action_type=VoldemortActionType.DRACO,
            target_locations=["loc_0", "nonexistent"],
        )
        result = validator.validate_voldemort_action(action, state)
        assert result.success is False
        assert "does not exist" in result.error_message.lower()


class TestLuciusValidation:
    """Lucius-specific validation."""

    def test_lucius_valid_two_horcrux_locations(self):
        state = _make_state(
            horcrux_placements={"loc_0": ["h1"], "loc_1": ["h2"]},
        )
        action = VoldemortAction(
            action_type=VoldemortActionType.LUCIUS,
            target_locations=["loc_0", "loc_1"],
        )
        result = validator.validate_voldemort_action(action, state)
        assert result.success is True

    def test_lucius_same_location_rejected(self):
        state = _make_state(
            horcrux_placements={"loc_0": ["h1", "h2"]},
        )
        action = VoldemortAction(
            action_type=VoldemortActionType.LUCIUS,
            target_locations=["loc_0", "loc_0"],
        )
        result = validator.validate_voldemort_action(action, state)
        assert result.success is False
        assert "distinct" in result.error_message.lower()

    def test_lucius_location_without_horcrux_rejected(self):
        state = _make_state(
            horcrux_placements={"loc_0": ["h1"]},
        )
        action = VoldemortAction(
            action_type=VoldemortActionType.LUCIUS,
            target_locations=["loc_0", "loc_1"],
        )
        result = validator.validate_voldemort_action(action, state)
        assert result.success is False
        assert "does not contain a horcrux" in result.error_message.lower()

    def test_lucius_missing_locations_rejected(self):
        state = _make_state()
        action = VoldemortAction(
            action_type=VoldemortActionType.LUCIUS,
            target_locations=None,
        )
        result = validator.validate_voldemort_action(action, state)
        assert result.success is False

    def test_lucius_invalid_location_rejected(self):
        state = _make_state(
            horcrux_placements={"loc_0": ["h1"]},
        )
        action = VoldemortAction(
            action_type=VoldemortActionType.LUCIUS,
            target_locations=["loc_0", "nonexistent"],
        )
        result = validator.validate_voldemort_action(action, state)
        assert result.success is False
        assert "does not exist" in result.error_message.lower()
