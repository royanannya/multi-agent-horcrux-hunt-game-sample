"""Shared test fixtures for Horcrux Hunt test suite."""

from __future__ import annotations

import pytest

from game_engine.models import GameConfig, GameState, Location


def make_game_state(**overrides) -> GameState:
    """Build a minimal valid GameState, applying *overrides* on top.

    This is the canonical test state factory. All test files should use
    this instead of defining their own _make_state helpers.

    Usage:
        state = make_game_state(harry_action_budget_remaining=2)
        state = make_game_state(locations=[Location(name="a"), Location(name="b")])
    """
    locations = overrides.pop(
        "locations",
        [Location(name=f"loc_{i}") for i in range(15)],
    )
    defaults = dict(
        session_id="test-session",
        config=GameConfig(),
        locations=locations,
        adjacency={loc.name: [] for loc in locations},
        horcrux_placements={},
        destroyed_horcruxes=[],
        decoy_placements={},
        cursed_locations={},
        protected_locations=set(),
        belief_map={loc.name: 1.0 / len(locations) for loc in locations},
        turn_number=1,
        max_turns=50,
        turn_history=[],
        harry_cooldowns={},
        voldemort_cooldowns={},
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
    defaults.update(overrides)
    return GameState(**defaults)
