"""Tests for TurnExecutor — Harry action execution."""

from __future__ import annotations

import pytest

from game_engine.executor import ActionOutcome, TurnExecutor
from game_engine.models import (
    ActionRecord,
    CurseInfo,
    GameConfig,
    GameState,
    HarryActionType,
    Location,
    Signal,
    TurnRecord,
    VoldemortActionType,
)
from game_engine.validator import HarryAction


# ---------------------------------------------------------------------------
# Helpers — use shared fixture from conftest.py
# ---------------------------------------------------------------------------

from tests.conftest import make_game_state as _make_state


executor = TurnExecutor()


# ===================================================================
# Search action tests
# ===================================================================

class TestSearchAction:
    """Search_Action execution."""

    def test_search_empty_location_returns_negative(self):
        state = _make_state()
        action = HarryAction(action_type=HarryActionType.SEARCH, target_location="loc_0")
        outcome = executor.execute_harry_action(action, state)

        assert outcome.signal == Signal.NEGATIVE
        assert outcome.outcome_type == "miss"
        assert state.harry_action_budget_remaining == 0

    def test_search_location_with_horcrux_returns_positive(self):
        state = _make_state(horcrux_placements={"loc_3": ["h1"]})
        action = HarryAction(action_type=HarryActionType.SEARCH, target_location="loc_3")
        outcome = executor.execute_harry_action(action, state)

        assert outcome.signal == Signal.DESTROYED
        assert outcome.outcome_type == "destroyed"
        # Combined search+destroy: horcrux should be destroyed.
        assert "h1" in state.destroyed_horcruxes
        assert "loc_3" not in state.horcrux_placements

    def test_search_location_with_decoy_returns_positive(self):
        state = _make_state(decoy_placements={"loc_5": 1})
        action = HarryAction(action_type=HarryActionType.SEARCH, target_location="loc_5")
        outcome = executor.execute_harry_action(action, state)

        assert outcome.signal == Signal.AUTO_CLEARED
        assert outcome.outcome_type == "auto_cleared"
        # Auto decoy clear: decoys should be removed.
        assert state.decoy_placements.get("loc_5", 0) == 0

    def test_search_cursed_location_returns_false_negative(self):
        state = _make_state(
            horcrux_placements={"loc_2": ["h1"]},
            cursed_locations={"loc_2": CurseInfo(placed_on_turn=1, expires_on_turn=4)},
        )
        action = HarryAction(action_type=HarryActionType.SEARCH, target_location="loc_2")
        outcome = executor.execute_harry_action(action, state)

        assert outcome.signal == Signal.NEGATIVE
        assert outcome.outcome_type == "cursed_miss"
        # Curse should be consumed.
        assert "loc_2" not in state.cursed_locations

    def test_search_marks_location_as_searched(self):
        state = _make_state()
        action = HarryAction(action_type=HarryActionType.SEARCH, target_location="loc_0")
        executor.execute_harry_action(action, state)

        loc = next(l for l in state.locations if l.name == "loc_0")
        assert loc.searched is True

    def test_search_records_action_in_turn_history(self):
        state = _make_state()
        action = HarryAction(action_type=HarryActionType.SEARCH, target_location="loc_0")
        executor.execute_harry_action(action, state)

        assert len(state.turn_history) == 1
        assert state.turn_history[0].turn_number == 1
        assert len(state.turn_history[0].harry_actions) == 1
        assert state.turn_history[0].harry_actions[0].action_type == "search"

    def test_search_consumes_budget(self):
        state = _make_state(harry_action_budget_remaining=2)
        action = HarryAction(action_type=HarryActionType.SEARCH, target_location="loc_0")
        executor.execute_harry_action(action, state)

        assert state.harry_action_budget_remaining == 1


# ===================================================================
# Destroy action tests
# ===================================================================

class TestDestroyAction:
    """Destroy_Action execution."""

    def test_destroy_unprotected_horcrux(self):
        state = _make_state(horcrux_placements={"loc_1": ["h1"]})
        action = HarryAction(action_type=HarryActionType.DESTROY, target_location="loc_1")
        outcome = executor.execute_harry_action(action, state)

        assert outcome.success is True
        assert outcome.outcome_type == "destroyed"
        assert "h1" in state.destroyed_horcruxes
        assert "loc_1" not in state.horcrux_placements

    def test_destroy_sets_destroyed_marker(self):
        state = _make_state(horcrux_placements={"loc_1": ["h1"]})
        action = HarryAction(action_type=HarryActionType.DESTROY, target_location="loc_1")
        executor.execute_harry_action(action, state)

        loc = next(l for l in state.locations if l.name == "loc_1")
        assert loc.destroyed_marker is True

    def test_destroy_protected_horcrux_blocked(self):
        state = _make_state(
            horcrux_placements={"loc_1": ["h1"]},
            protected_locations={"loc_1"},
        )
        action = HarryAction(action_type=HarryActionType.DESTROY, target_location="loc_1")
        outcome = executor.execute_harry_action(action, state)

        assert outcome.success is False
        assert outcome.outcome_type == "protected"
        # Horcrux should still be there.
        assert state.horcrux_placements["loc_1"] == ["h1"]

    def test_destroy_decoy_removes_decoy(self):
        state = _make_state(decoy_placements={"loc_4": 1})
        action = HarryAction(action_type=HarryActionType.DESTROY, target_location="loc_4")
        outcome = executor.execute_harry_action(action, state)

        assert outcome.outcome_type == "decoy"
        assert state.decoy_placements.get("loc_4", 0) == 0

    def test_destroy_empty_location(self):
        state = _make_state()
        action = HarryAction(action_type=HarryActionType.DESTROY, target_location="loc_0")
        outcome = executor.execute_harry_action(action, state)

        assert outcome.outcome_type == "empty"
        assert outcome.success is False

    def test_destroy_consumes_budget(self):
        state = _make_state(harry_action_budget_remaining=1)
        action = HarryAction(action_type=HarryActionType.DESTROY, target_location="loc_0")
        executor.execute_harry_action(action, state)

        assert state.harry_action_budget_remaining == 0

    def test_destroy_location_with_two_horcruxes_removes_first(self):
        state = _make_state(horcrux_placements={"loc_1": ["h1", "h2"]})
        action = HarryAction(action_type=HarryActionType.DESTROY, target_location="loc_1")
        executor.execute_harry_action(action, state)

        assert "h1" in state.destroyed_horcruxes
        assert state.horcrux_placements["loc_1"] == ["h2"]


# ===================================================================
# Dumbledore tool tests
# ===================================================================

class TestDumbledoreTool:
    """Dumbledore tool execution."""

    def test_dumbledore_detects_horcrux_in_cluster(self):
        state = _make_state(
            adjacency={"loc_0": ["loc_1", "loc_2", "loc_3"]},
            horcrux_placements={"loc_1": ["h1"]},
        )
        action = HarryAction(action_type=HarryActionType.DUMBLEDORE, target_location="loc_0")
        outcome = executor.execute_harry_action(action, state)

        assert outcome.cluster_signal is True
        assert outcome.outcome_type == "cluster_hit"

    def test_dumbledore_no_horcrux_in_cluster(self):
        state = _make_state(
            adjacency={"loc_0": ["loc_1", "loc_2", "loc_3"]},
        )
        action = HarryAction(action_type=HarryActionType.DUMBLEDORE, target_location="loc_0")
        outcome = executor.execute_harry_action(action, state)

        assert outcome.cluster_signal is False
        assert outcome.outcome_type == "cluster_miss"

    def test_dumbledore_sets_cooldown(self):
        state = _make_state(adjacency={"loc_0": ["loc_1", "loc_2"]})
        action = HarryAction(action_type=HarryActionType.DUMBLEDORE, target_location="loc_0")
        executor.execute_harry_action(action, state)

        assert state.harry_cooldowns["dumbledore"] == 3

    def test_dumbledore_consumes_budget(self):
        state = _make_state(adjacency={"loc_0": ["loc_1", "loc_2"]})
        action = HarryAction(action_type=HarryActionType.DUMBLEDORE, target_location="loc_0")
        executor.execute_harry_action(action, state)

        assert state.harry_action_budget_remaining == 0

    def test_dumbledore_horcrux_at_center_location(self):
        state = _make_state(
            adjacency={"loc_0": ["loc_1", "loc_2"]},
            horcrux_placements={"loc_0": ["h1"]},
        )
        action = HarryAction(action_type=HarryActionType.DUMBLEDORE, target_location="loc_0")
        outcome = executor.execute_harry_action(action, state)

        assert outcome.cluster_signal is True


# ===================================================================
# Hermione tool tests
# ===================================================================

class TestHermioneTool:
    """Hermione tool execution."""

    def test_hermione_finds_relocation(self):
        prev_turn = TurnRecord(
            turn_number=0,
            voldemort_actions=[
                ActionRecord(
                    agent="voldemort",
                    action_type="relocate",
                    target_location="loc_5",
                    outcome="relocated",
                ),
            ],
        )
        state = _make_state(turn_history=[prev_turn])
        action = HarryAction(action_type=HarryActionType.HERMIONE)
        outcome = executor.execute_harry_action(action, state)

        assert outcome.relocate_destination == "loc_5"
        assert outcome.outcome_type == "hermione_hit"

    def test_hermione_no_relocation(self):
        prev_turn = TurnRecord(
            turn_number=0,
            voldemort_actions=[
                ActionRecord(
                    agent="voldemort",
                    action_type="protect",
                    target_location="loc_3",
                    outcome="protected",
                ),
            ],
        )
        state = _make_state(turn_history=[prev_turn])
        action = HarryAction(action_type=HarryActionType.HERMIONE)
        outcome = executor.execute_harry_action(action, state)

        assert outcome.relocate_destination is None
        assert outcome.outcome_type == "hermione_miss"

    def test_hermione_no_previous_turn(self):
        state = _make_state()
        action = HarryAction(action_type=HarryActionType.HERMIONE)
        outcome = executor.execute_harry_action(action, state)

        assert outcome.relocate_destination is None

    def test_hermione_sets_cooldown(self):
        state = _make_state()
        action = HarryAction(action_type=HarryActionType.HERMIONE)
        executor.execute_harry_action(action, state)

        assert state.harry_cooldowns["hermione"] == 2

    def test_hermione_consumes_budget(self):
        state = _make_state()
        action = HarryAction(action_type=HarryActionType.HERMIONE)
        executor.execute_harry_action(action, state)

        assert state.harry_action_budget_remaining == 0


# ===================================================================
# Ron tool tests
# ===================================================================

class TestRonTool:
    """Ron tool execution."""

    def test_ron_sets_budget_to_2(self):
        state = _make_state(harry_action_budget_remaining=1)
        action = HarryAction(action_type=HarryActionType.RON)
        outcome = executor.execute_harry_action(action, state)

        assert state.harry_action_budget_remaining == 2
        assert outcome.outcome_type == "ron_boost"

    def test_ron_sets_cooldown(self):
        state = _make_state()
        action = HarryAction(action_type=HarryActionType.RON)
        executor.execute_harry_action(action, state)

        assert state.harry_cooldowns["ron"] == 3

    def test_ron_does_not_consume_budget(self):
        """Ron is free — budget should increase, not decrease."""
        state = _make_state(harry_action_budget_remaining=1)
        action = HarryAction(action_type=HarryActionType.RON)
        executor.execute_harry_action(action, state)

        # Budget should be 2 (set to 2, not decremented).
        assert state.harry_action_budget_remaining == 2


# ===================================================================
# Neville tool tests
# ===================================================================

class TestNevilleTool:
    """Neville tool execution."""

    def test_neville_removes_decoys(self):
        state = _make_state(decoy_placements={"loc_3": 2})
        action = HarryAction(action_type=HarryActionType.NEVILLE, target_location="loc_3")
        outcome = executor.execute_harry_action(action, state)

        assert outcome.outcome_type == "neville_cleared"
        assert state.decoy_placements.get("loc_3", 0) == 0

    def test_neville_no_decoys_at_location(self):
        state = _make_state()
        action = HarryAction(action_type=HarryActionType.NEVILLE, target_location="loc_0")
        outcome = executor.execute_harry_action(action, state)

        assert outcome.outcome_type == "neville_empty"

    def test_neville_sets_cooldown(self):
        state = _make_state()
        action = HarryAction(action_type=HarryActionType.NEVILLE, target_location="loc_0")
        executor.execute_harry_action(action, state)

        assert state.harry_cooldowns["neville"] == 3

    def test_neville_does_not_consume_budget(self):
        state = _make_state(harry_action_budget_remaining=1)
        action = HarryAction(action_type=HarryActionType.NEVILLE, target_location="loc_0")
        executor.execute_harry_action(action, state)

        assert state.harry_action_budget_remaining == 1

    def test_neville_decrements_active_decoy_count(self):
        """After clearing 2 decoys at loc_3, total active decoys should drop."""
        state = _make_state(decoy_placements={"loc_3": 2, "loc_5": 1})
        action = HarryAction(action_type=HarryActionType.NEVILLE, target_location="loc_3")
        executor.execute_harry_action(action, state)

        total_decoys = sum(state.decoy_placements.values())
        assert total_decoys == 1  # Only loc_5's decoy remains.


# ===================================================================
# Voldemort action tests — imports
# ===================================================================

from game_engine.validator import VoldemortAction


# ===================================================================
# Relocate action tests
# ===================================================================

class TestRelocateAction:
    """Relocate_Action execution."""

    def test_relocate_moves_horcrux_to_target(self):
        state = _make_state(horcrux_placements={"loc_0": ["h1"]})
        action = VoldemortAction(
            action_type=VoldemortActionType.RELOCATE,
            source_location="loc_0",
            target_location="loc_5",
        )
        outcome = executor.execute_voldemort_action(action, state)

        assert outcome.success is True
        assert outcome.outcome_type == "relocated"
        assert "loc_0" not in state.horcrux_placements
        assert state.horcrux_placements["loc_5"] == ["h1"]

    def test_relocate_consumes_budget(self):
        state = _make_state(horcrux_placements={"loc_0": ["h1"]})
        action = VoldemortAction(
            action_type=VoldemortActionType.RELOCATE,
            source_location="loc_0",
            target_location="loc_5",
        )
        executor.execute_voldemort_action(action, state)

        assert state.voldemort_action_budget_remaining == 1

    def test_relocate_records_action_in_turn_history(self):
        state = _make_state(horcrux_placements={"loc_0": ["h1"]})
        action = VoldemortAction(
            action_type=VoldemortActionType.RELOCATE,
            source_location="loc_0",
            target_location="loc_5",
        )
        executor.execute_voldemort_action(action, state)

        assert len(state.turn_history) == 1
        assert len(state.turn_history[0].voldemort_actions) == 1
        assert state.turn_history[0].voldemort_actions[0].action_type == "relocate"

    def test_relocate_source_with_two_horcruxes_moves_first(self):
        state = _make_state(horcrux_placements={"loc_0": ["h1", "h2"]})
        action = VoldemortAction(
            action_type=VoldemortActionType.RELOCATE,
            source_location="loc_0",
            target_location="loc_5",
        )
        executor.execute_voldemort_action(action, state)

        assert state.horcrux_placements["loc_0"] == ["h2"]
        assert state.horcrux_placements["loc_5"] == ["h1"]

    def test_relocate_to_location_with_existing_horcrux(self):
        state = _make_state(horcrux_placements={"loc_0": ["h1"], "loc_5": ["h2"]})
        action = VoldemortAction(
            action_type=VoldemortActionType.RELOCATE,
            source_location="loc_0",
            target_location="loc_5",
        )
        executor.execute_voldemort_action(action, state)

        assert state.horcrux_placements["loc_5"] == ["h2", "h1"]


# ===================================================================
# Protect action tests
# ===================================================================

class TestProtectAction:
    """Protect_Action execution."""

    def test_protect_adds_location_to_protected(self):
        state = _make_state()
        action = VoldemortAction(
            action_type=VoldemortActionType.PROTECT,
            target_location="loc_3",
        )
        outcome = executor.execute_voldemort_action(action, state)

        assert outcome.success is True
        assert outcome.outcome_type == "protected"
        assert "loc_3" in state.protected_locations

    def test_protect_consumes_budget(self):
        state = _make_state()
        action = VoldemortAction(
            action_type=VoldemortActionType.PROTECT,
            target_location="loc_3",
        )
        executor.execute_voldemort_action(action, state)

        assert state.voldemort_action_budget_remaining == 1

    def test_protect_records_action(self):
        state = _make_state()
        action = VoldemortAction(
            action_type=VoldemortActionType.PROTECT,
            target_location="loc_3",
        )
        executor.execute_voldemort_action(action, state)

        assert len(state.turn_history) == 1
        assert len(state.turn_history[0].voldemort_actions) == 1
        assert state.turn_history[0].voldemort_actions[0].action_type == "protect"


# ===================================================================
# Deploy Decoy action tests
# ===================================================================

class TestDeployDecoyAction:
    """Deploy_Decoy_Action execution."""

    def test_deploy_decoy_increments_count(self):
        state = _make_state()
        action = VoldemortAction(
            action_type=VoldemortActionType.DEPLOY_DECOY,
            target_location="loc_7",
        )
        outcome = executor.execute_voldemort_action(action, state)

        assert outcome.success is True
        assert outcome.outcome_type == "decoy_deployed"
        assert state.decoy_placements["loc_7"] == 1

    def test_deploy_decoy_stacks_on_existing(self):
        state = _make_state(decoy_placements={"loc_7": 1})
        action = VoldemortAction(
            action_type=VoldemortActionType.DEPLOY_DECOY,
            target_location="loc_7",
        )
        executor.execute_voldemort_action(action, state)

        assert state.decoy_placements["loc_7"] == 2

    def test_deploy_decoy_consumes_budget(self):
        state = _make_state()
        action = VoldemortAction(
            action_type=VoldemortActionType.DEPLOY_DECOY,
            target_location="loc_7",
        )
        executor.execute_voldemort_action(action, state)

        assert state.voldemort_action_budget_remaining == 1

    def test_deploy_decoy_records_action(self):
        state = _make_state()
        action = VoldemortAction(
            action_type=VoldemortActionType.DEPLOY_DECOY,
            target_location="loc_7",
        )
        executor.execute_voldemort_action(action, state)

        assert len(state.turn_history) == 1
        assert len(state.turn_history[0].voldemort_actions) == 1
        assert state.turn_history[0].voldemort_actions[0].action_type == "deploy_decoy"


# ===================================================================
# Snape tool tests
# ===================================================================

class TestSnapeTool:
    """Snape tool execution."""

    def test_snape_returns_highest_probability_location(self):
        belief = {"loc_0": 0.1, "loc_1": 0.5, "loc_2": 0.2, "loc_3": 0.2}
        state = _make_state(
            locations=[Location(name=n) for n in belief],
            belief_map=belief,
        )
        action = VoldemortAction(action_type=VoldemortActionType.SNAPE)
        outcome = executor.execute_voldemort_action(action, state)

        assert outcome.snape_locations == ["loc_1"]
        assert outcome.outcome_type == "snape_intel"

    def test_snape_returns_all_tied_locations(self):
        belief = {"loc_0": 0.3, "loc_1": 0.3, "loc_2": 0.2, "loc_3": 0.2}
        state = _make_state(
            locations=[Location(name=n) for n in belief],
            belief_map=belief,
        )
        action = VoldemortAction(action_type=VoldemortActionType.SNAPE)
        outcome = executor.execute_voldemort_action(action, state)

        assert outcome.snape_locations == ["loc_0", "loc_1"]

    def test_snape_sets_cooldown(self):
        state = _make_state()
        action = VoldemortAction(action_type=VoldemortActionType.SNAPE)
        executor.execute_voldemort_action(action, state)

        assert state.voldemort_cooldowns["snape"] == 4

    def test_snape_consumes_budget(self):
        state = _make_state()
        action = VoldemortAction(action_type=VoldemortActionType.SNAPE)
        executor.execute_voldemort_action(action, state)

        assert state.voldemort_action_budget_remaining == 1

    def test_snape_records_action_as_tool(self):
        state = _make_state()
        action = VoldemortAction(action_type=VoldemortActionType.SNAPE)
        executor.execute_voldemort_action(action, state)

        record = state.turn_history[0].voldemort_actions[0]
        assert record.action_type == "tool"
        assert record.tool_name == "snape"


# ===================================================================
# Bellatrix tool tests
# ===================================================================

class TestBellatrixTool:
    """Bellatrix tool execution."""

    def test_bellatrix_curses_location(self):
        state = _make_state(turn_number=5)
        action = VoldemortAction(
            action_type=VoldemortActionType.BELLATRIX,
            target_location="loc_4",
        )
        outcome = executor.execute_voldemort_action(action, state)

        assert outcome.success is True
        assert outcome.outcome_type == "cursed"
        assert "loc_4" in state.cursed_locations
        curse = state.cursed_locations["loc_4"]
        assert curse.placed_on_turn == 5
        assert curse.expires_on_turn == 8

    def test_bellatrix_sets_cooldown(self):
        state = _make_state()
        action = VoldemortAction(
            action_type=VoldemortActionType.BELLATRIX,
            target_location="loc_4",
        )
        executor.execute_voldemort_action(action, state)

        assert state.voldemort_cooldowns["bellatrix"] == 3

    def test_bellatrix_consumes_budget(self):
        state = _make_state()
        action = VoldemortAction(
            action_type=VoldemortActionType.BELLATRIX,
            target_location="loc_4",
        )
        executor.execute_voldemort_action(action, state)

        assert state.voldemort_action_budget_remaining == 1

    def test_bellatrix_records_action_as_tool(self):
        state = _make_state()
        action = VoldemortAction(
            action_type=VoldemortActionType.BELLATRIX,
            target_location="loc_4",
        )
        executor.execute_voldemort_action(action, state)

        record = state.turn_history[0].voldemort_actions[0]
        assert record.action_type == "tool"
        assert record.tool_name == "bellatrix"


# ===================================================================
# Draco tool tests
# ===================================================================

class TestDracoTool:
    """Draco tool execution."""

    def test_draco_deploys_two_decoys(self):
        state = _make_state()
        action = VoldemortAction(
            action_type=VoldemortActionType.DRACO,
            target_locations=["loc_2", "loc_8"],
        )
        outcome = executor.execute_voldemort_action(action, state)

        assert outcome.success is True
        assert outcome.outcome_type == "draco_deployed"
        assert state.decoy_placements["loc_2"] == 1
        assert state.decoy_placements["loc_8"] == 1

    def test_draco_sets_cooldown(self):
        state = _make_state()
        action = VoldemortAction(
            action_type=VoldemortActionType.DRACO,
            target_locations=["loc_2", "loc_8"],
        )
        executor.execute_voldemort_action(action, state)

        assert state.voldemort_cooldowns["draco"] == 3

    def test_draco_consumes_budget(self):
        state = _make_state()
        action = VoldemortAction(
            action_type=VoldemortActionType.DRACO,
            target_locations=["loc_2", "loc_8"],
        )
        executor.execute_voldemort_action(action, state)

        assert state.voldemort_action_budget_remaining == 1

    def test_draco_records_action_as_tool(self):
        state = _make_state()
        action = VoldemortAction(
            action_type=VoldemortActionType.DRACO,
            target_locations=["loc_2", "loc_8"],
        )
        executor.execute_voldemort_action(action, state)

        record = state.turn_history[0].voldemort_actions[0]
        assert record.action_type == "tool"
        assert record.tool_name == "draco"
        assert record.target_locations == ["loc_2", "loc_8"]


# ===================================================================
# Lucius tool tests
# ===================================================================

class TestLuciusTool:
    """Lucius tool execution."""

    def test_lucius_protects_two_locations(self):
        state = _make_state(
            horcrux_placements={"loc_1": ["h1"], "loc_6": ["h2"]},
        )
        action = VoldemortAction(
            action_type=VoldemortActionType.LUCIUS,
            target_locations=["loc_1", "loc_6"],
        )
        outcome = executor.execute_voldemort_action(action, state)

        assert outcome.success is True
        assert outcome.outcome_type == "lucius_protected"
        assert "loc_1" in state.protected_locations
        assert "loc_6" in state.protected_locations

    def test_lucius_sets_cooldown(self):
        state = _make_state(
            horcrux_placements={"loc_1": ["h1"], "loc_6": ["h2"]},
        )
        action = VoldemortAction(
            action_type=VoldemortActionType.LUCIUS,
            target_locations=["loc_1", "loc_6"],
        )
        executor.execute_voldemort_action(action, state)

        assert state.voldemort_cooldowns["lucius"] == 4

    def test_lucius_consumes_budget(self):
        state = _make_state(
            horcrux_placements={"loc_1": ["h1"], "loc_6": ["h2"]},
        )
        action = VoldemortAction(
            action_type=VoldemortActionType.LUCIUS,
            target_locations=["loc_1", "loc_6"],
        )
        executor.execute_voldemort_action(action, state)

        assert state.voldemort_action_budget_remaining == 1

    def test_lucius_records_action_as_tool(self):
        state = _make_state(
            horcrux_placements={"loc_1": ["h1"], "loc_6": ["h2"]},
        )
        action = VoldemortAction(
            action_type=VoldemortActionType.LUCIUS,
            target_locations=["loc_1", "loc_6"],
        )
        executor.execute_voldemort_action(action, state)

        record = state.turn_history[0].voldemort_actions[0]
        assert record.action_type == "tool"
        assert record.tool_name == "lucius"
        assert record.target_locations == ["loc_1", "loc_6"]


# ===================================================================
# Turn lifecycle tests
# ===================================================================


class TestBeginTurnCleanup:
    """begin_turn_cleanup lifecycle method."""

    def test_removes_all_protected_locations(self):
        state = _make_state(protected_locations={"loc_0", "loc_3", "loc_7"})
        executor.begin_turn_cleanup(state)

        assert len(state.protected_locations) == 0

    def test_removes_expired_cursed_locations(self):
        state = _make_state(
            turn_number=5,
            cursed_locations={
                "loc_1": CurseInfo(placed_on_turn=1, expires_on_turn=4),  # expired
                "loc_2": CurseInfo(placed_on_turn=2, expires_on_turn=5),  # expired (equal)
                "loc_3": CurseInfo(placed_on_turn=3, expires_on_turn=6),  # still active
            },
        )
        executor.begin_turn_cleanup(state)

        assert "loc_1" not in state.cursed_locations
        assert "loc_2" not in state.cursed_locations
        assert "loc_3" in state.cursed_locations

    def test_resets_harry_budget_to_1(self):
        state = _make_state(harry_action_budget_remaining=0)
        executor.begin_turn_cleanup(state)

        assert state.harry_action_budget_remaining == 1

    def test_resets_voldemort_budget_to_2(self):
        """On even turns, Voldemort gets 2 actions; on odd turns, 1."""
        # Odd turn (turn_number=1) → budget should be 1
        state = _make_state(voldemort_action_budget_remaining=0, turn_number=1)
        executor.begin_turn_cleanup(state)
        assert state.voldemort_action_budget_remaining == 1

        # Even turn (turn_number=2) → budget should be 2
        state = _make_state(voldemort_action_budget_remaining=0, turn_number=2)
        executor.begin_turn_cleanup(state)
        assert state.voldemort_action_budget_remaining == 2

    def test_decrements_cooldowns_by_1(self):
        state = _make_state(
            harry_cooldowns={"dumbledore": 3, "hermione": 2},
            voldemort_cooldowns={"snape": 2, "bellatrix": 1},
        )
        executor.begin_turn_cleanup(state)

        assert state.harry_cooldowns["dumbledore"] == 2
        assert state.harry_cooldowns["hermione"] == 1
        # bellatrix was 1 → 0 → removed
        assert "bellatrix" not in state.voldemort_cooldowns
        assert state.voldemort_cooldowns["snape"] == 1

    def test_removes_cooldowns_that_reach_zero(self):
        state = _make_state(
            harry_cooldowns={"ron": 1},
            voldemort_cooldowns={"draco": 1},
        )
        executor.begin_turn_cleanup(state)

        assert "ron" not in state.harry_cooldowns
        assert "draco" not in state.voldemort_cooldowns

    def test_handles_empty_cooldown_dicts(self):
        state = _make_state(harry_cooldowns={}, voldemort_cooldowns={})
        executor.begin_turn_cleanup(state)

        assert state.harry_cooldowns == {}
        assert state.voldemort_cooldowns == {}


class TestEndTurn:
    """end_turn lifecycle method."""

    def test_increments_turn_counter(self):
        state = _make_state(turn_number=5)
        executor.end_turn(state)

        assert state.turn_number == 6
