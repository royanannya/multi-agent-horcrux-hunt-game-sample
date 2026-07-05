"""Unit tests for ui.status — Game Status Panel rendering."""

from __future__ import annotations

from game_engine.models import (
    CurseInfo,
    GameConfig,
    GameState,
    Location,
)
from ui.status import (
    HARRY_TOOLS,
    VOLDEMORT_TOOLS,
    _active_curse_count,
    _active_decoy_count,
    _cooldown_label,
    _horcruxes_destroyed,
    _turns_remaining,
)


# ---------------------------------------------------------------------------
# Helper: build a minimal GameState for testing
# ---------------------------------------------------------------------------

def _make_state(
    destroyed: list[str] | None = None,
    turn_number: int = 0,
    max_turns: int = 50,
    decoy_placements: dict[str, int] | None = None,
    cursed_locations: dict[str, CurseInfo] | None = None,
    harry_cooldowns: dict[str, int] | None = None,
    voldemort_cooldowns: dict[str, int] | None = None,
) -> GameState:
    """Return a lightweight GameState with only the fields the status panel uses."""
    return GameState(
        session_id="test-session",
        config=GameConfig(),
        locations=[Location(name="Hogwarts"), Location(name="Diagon Alley")],
        adjacency={},
        horcrux_placements={},
        destroyed_horcruxes=destroyed or [],
        decoy_placements=decoy_placements or {},
        cursed_locations=cursed_locations or {},
        protected_locations=set(),
        belief_map={},
        turn_number=turn_number,
        max_turns=max_turns,
        turn_history=[],
        harry_cooldowns=harry_cooldowns or {},
        voldemort_cooldowns=voldemort_cooldowns or {},
        voldemort_tool_usage={},
        total_decoys_deployed=0,
        harry_tools_used=set(),
        relocated_horcruxes=set(),
        harry_action_budget_remaining=1,
        voldemort_action_budget_remaining=2,
        game_result=None,
        created_at="2025-01-01T00:00:00Z",
        updated_at="2025-01-01T00:00:00Z",
        ttl=0,
    )


# ---------------------------------------------------------------------------
# _cooldown_label
# ---------------------------------------------------------------------------

class TestCooldownLabel:
    def test_ready_when_absent(self):
        assert _cooldown_label({}, "dumbledore") == "Ready ✅"

    def test_ready_when_zero(self):
        assert _cooldown_label({"dumbledore": 0}, "dumbledore") == "Ready ✅"

    def test_active_cooldown(self):
        assert _cooldown_label({"hermione": 3}, "hermione") == "3 turns ⏳"

    def test_one_turn_remaining(self):
        assert _cooldown_label({"ron": 1}, "ron") == "1 turns ⏳"


# ---------------------------------------------------------------------------
# _horcruxes_destroyed
# ---------------------------------------------------------------------------

class TestHorcruxesDestroyed:
    def test_none_destroyed(self):
        state = _make_state(destroyed=[])
        assert _horcruxes_destroyed(state) == 0

    def test_some_destroyed(self):
        state = _make_state(destroyed=["h1", "h2", "h3"])
        assert _horcruxes_destroyed(state) == 3

    def test_all_destroyed(self):
        state = _make_state(destroyed=[f"h{i}" for i in range(7)])
        assert _horcruxes_destroyed(state) == 7


# ---------------------------------------------------------------------------
# _turns_remaining
# ---------------------------------------------------------------------------

class TestTurnsRemaining:
    def test_full_turns(self):
        state = _make_state(turn_number=0, max_turns=50)
        assert _turns_remaining(state) == 50

    def test_mid_game(self):
        state = _make_state(turn_number=20, max_turns=50)
        assert _turns_remaining(state) == 30

    def test_last_turn(self):
        state = _make_state(turn_number=49, max_turns=50)
        assert _turns_remaining(state) == 1

    def test_game_over(self):
        state = _make_state(turn_number=50, max_turns=50)
        assert _turns_remaining(state) == 0


# ---------------------------------------------------------------------------
# _active_decoy_count
# ---------------------------------------------------------------------------

class TestActiveDecoyCount:
    def test_no_decoys(self):
        state = _make_state(decoy_placements={})
        assert _active_decoy_count(state) == 0

    def test_single_location(self):
        state = _make_state(decoy_placements={"Hogwarts": 2})
        assert _active_decoy_count(state) == 2

    def test_multiple_locations(self):
        state = _make_state(decoy_placements={"Hogwarts": 1, "Diagon Alley": 3})
        assert _active_decoy_count(state) == 4

    def test_zero_value_locations(self):
        state = _make_state(decoy_placements={"Hogwarts": 0, "Diagon Alley": 2})
        assert _active_decoy_count(state) == 2


# ---------------------------------------------------------------------------
# _active_curse_count
# ---------------------------------------------------------------------------

class TestActiveCurseCount:
    def test_no_curses(self):
        state = _make_state(cursed_locations={})
        assert _active_curse_count(state) == 0

    def test_one_curse(self):
        state = _make_state(
            cursed_locations={"Hogwarts": CurseInfo(placed_on_turn=1, expires_on_turn=4)}
        )
        assert _active_curse_count(state) == 1

    def test_two_curses(self):
        state = _make_state(
            cursed_locations={
                "Hogwarts": CurseInfo(placed_on_turn=1, expires_on_turn=4),
                "Diagon Alley": CurseInfo(placed_on_turn=2, expires_on_turn=5),
            }
        )
        assert _active_curse_count(state) == 2


# ---------------------------------------------------------------------------
# Tool name constants
# ---------------------------------------------------------------------------

class TestToolConstants:
    def test_harry_tools(self):
        assert HARRY_TOOLS == ["dumbledore", "hermione", "ron", "neville"]

    def test_voldemort_tools(self):
        assert VOLDEMORT_TOOLS == ["snape", "bellatrix", "draco", "lucius"]
