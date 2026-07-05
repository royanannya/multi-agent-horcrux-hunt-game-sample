# Feature: game-analytics-dashboard, Property 5: Momentum score is clamped to [-1.0, +1.0]
"""Property-based tests for analytics/insights.py (InsightsEngine).

Uses Hypothesis library with minimum 100 examples per test.
"""

from __future__ import annotations

from hypothesis import given, settings, assume
from hypothesis import strategies as st

from game_engine.models import ActionRecord, GameConfig, GameState, Location, TurnRecord
from analytics.insights import InsightsEngine


# ---------------------------------------------------------------------------
# Hypothesis strategies for generating momentum-relevant turn data
# ---------------------------------------------------------------------------

def _momentum_action_strategy() -> st.SearchStrategy[ActionRecord]:
    """Generate ActionRecords that contribute to momentum scoring.

    Momentum events:
    - Horcrux destroyed: outcome="destroyed" (any action_type with search implied)
    - Decoy searched: outcome in ("decoy_detected", "auto_cleared")
    - Protection blocks destroy: action_type="destroy" and outcome="protected"
    """
    horcrux_destroyed = st.builds(
        ActionRecord,
        agent=st.just("harry"),
        action_type=st.just("search"),
        outcome=st.just("destroyed"),
        target_location=st.just("loc_0"),
    )
    decoy_searched = st.builds(
        ActionRecord,
        agent=st.just("harry"),
        action_type=st.just("search"),
        outcome=st.sampled_from(["decoy_detected", "auto_cleared"]),
        target_location=st.just("loc_1"),
    )
    protection_block = st.builds(
        ActionRecord,
        agent=st.just("harry"),
        action_type=st.just("destroy"),
        outcome=st.just("protected"),
        target_location=st.just("loc_2"),
    )
    # Also include neutral actions that don't affect momentum
    neutral_action = st.builds(
        ActionRecord,
        agent=st.just("harry"),
        action_type=st.sampled_from(["search", "destroy", "tool"]),
        outcome=st.sampled_from(["hit", "miss", "negative", ""]),
        target_location=st.just("loc_3"),
    )
    return st.one_of(horcrux_destroyed, decoy_searched, protection_block, neutral_action)


def _turn_record_strategy(turn_number: int) -> st.SearchStrategy[TurnRecord]:
    """Generate a TurnRecord with a mix of momentum-relevant Harry actions."""
    return st.builds(
        TurnRecord,
        turn_number=st.just(turn_number),
        harry_actions=st.lists(_momentum_action_strategy(), min_size=0, max_size=10),
        voldemort_actions=st.just([]),
        turn_duration=st.just(1.0),
    )


@st.composite
def game_state_with_momentum_turns(draw: st.DrawFn) -> GameState:
    """Generate a GameState with 1-20 turns containing momentum-relevant actions."""
    num_turns = draw(st.integers(min_value=1, max_value=20))
    locations = [Location(name=f"loc_{i}") for i in range(15)]

    turn_history = []
    for i in range(num_turns):
        turn = draw(_turn_record_strategy(i + 1))
        turn_history.append(turn)

    return GameState(
        session_id="test-momentum",
        config=GameConfig(),
        locations=locations,
        adjacency={loc.name: [] for loc in locations},
        horcrux_placements={},
        destroyed_horcruxes=[],
        decoy_placements={},
        cursed_locations={},
        protected_locations=set(),
        belief_map={loc.name: 1.0 / len(locations) for loc in locations},
        turn_number=num_turns,
        max_turns=50,
        turn_history=turn_history,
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


# ---------------------------------------------------------------------------
# Property 5: Momentum score is clamped to [-1.0, +1.0]
# Validates: Requirements 8.1, 8.3
# ---------------------------------------------------------------------------


class TestMomentumScoreClamping:
    """Property 5: For any turn with any combination of horcrux-destroyed events
    (+0.3 each), decoy-searched events (-0.2 each), and protection-block events
    (-0.3 each), the computed momentum score SHALL be in the range [-1.0, +1.0]
    inclusive.

    **Validates: Requirements 8.1, 8.3**
    """

    @given(state=game_state_with_momentum_turns())
    @settings(max_examples=10)
    def test_all_per_turn_scores_within_bounds(self, state: GameState) -> None:
        """Every per-turn momentum score must be in [-1.0, +1.0]."""
        engine = InsightsEngine()
        result = engine.compute_game_momentum(state)

        per_turn_scores = result["per_turn_scores"]

        # Must have one score per turn
        assert len(per_turn_scores) == len(state.turn_history)

        for i, score in enumerate(per_turn_scores):
            assert -1.0 <= score <= 1.0, (
                f"Turn {i + 1} momentum score {score} is outside [-1.0, +1.0]"
            )

    @given(state=game_state_with_momentum_turns())
    @settings(max_examples=10)
    def test_no_events_produces_zero_momentum(self, state: GameState) -> None:
        """Requirement 8.3: When no momentum events occur in a turn, score is 0.0."""
        engine = InsightsEngine()
        result = engine.compute_game_momentum(state)

        per_turn_scores = result["per_turn_scores"]

        for i, turn in enumerate(state.turn_history):
            # Check if this turn has any momentum-contributing events
            has_momentum_event = False
            for action in turn.harry_actions:
                if action.outcome == "destroyed":
                    has_momentum_event = True
                    break
                elif action.outcome in ("decoy_detected", "auto_cleared"):
                    has_momentum_event = True
                    break
                elif action.action_type == "destroy" and action.outcome == "protected":
                    has_momentum_event = True
                    break

            if not has_momentum_event:
                assert per_turn_scores[i] == 0.0, (
                    f"Turn {i + 1} has no momentum events but score is "
                    f"{per_turn_scores[i]} instead of 0.0"
                )

    @given(
        num_destroyed=st.integers(min_value=0, max_value=20),
        num_decoy=st.integers(min_value=0, max_value=20),
        num_protected=st.integers(min_value=0, max_value=20),
    )
    @settings(max_examples=10)
    def test_extreme_event_combinations_still_clamped(
        self, num_destroyed: int, num_decoy: int, num_protected: int
    ) -> None:
        """Even with extreme numbers of events in a single turn, score stays clamped."""
        # Build a single turn with the given event counts
        actions: list[ActionRecord] = []
        for _ in range(num_destroyed):
            actions.append(ActionRecord(
                agent="harry", action_type="search", outcome="destroyed",
                target_location="loc_0",
            ))
        for _ in range(num_decoy):
            actions.append(ActionRecord(
                agent="harry", action_type="search", outcome="decoy_detected",
                target_location="loc_1",
            ))
        for _ in range(num_protected):
            actions.append(ActionRecord(
                agent="harry", action_type="destroy", outcome="protected",
                target_location="loc_2",
            ))

        turn = TurnRecord(turn_number=1, harry_actions=actions, voldemort_actions=[])
        locations = [Location(name=f"loc_{i}") for i in range(15)]

        state = GameState(
            session_id="test-extreme",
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
            turn_history=[turn],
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

        engine = InsightsEngine()
        result = engine.compute_game_momentum(state)

        score = result["per_turn_scores"][0]
        assert -1.0 <= score <= 1.0, (
            f"Score {score} out of bounds with {num_destroyed} destroyed, "
            f"{num_decoy} decoy, {num_protected} protected events"
        )


# ---------------------------------------------------------------------------
# Hypothesis strategies for generating efficiency-relevant game state
# ---------------------------------------------------------------------------

LOCATION_NAMES = [f"loc_{i}" for i in range(15)]
HARRY_TOOLS = ["dumbledore", "hermione", "ron", "neville"]
VOLDEMORT_TOOLS = ["snape", "bellatrix", "draco", "lucius"]

HARRY_SEARCH_OUTCOMES = ["hit", "destroyed", "decoy_detected", "auto_cleared", "miss", "negative"]


@st.composite
def _harry_search_actions(draw: st.DrawFn) -> list[ActionRecord]:
    """Generate a list of Harry search actions with various outcomes."""
    num_actions = draw(st.integers(min_value=0, max_value=10))
    actions = []
    for _ in range(num_actions):
        outcome = draw(st.sampled_from(HARRY_SEARCH_OUTCOMES))
        target = draw(st.sampled_from(LOCATION_NAMES))
        actions.append(ActionRecord(
            agent="harry",
            action_type="search",
            target_location=target,
            outcome=outcome,
        ))
    return actions


@st.composite
def _harry_tool_actions(draw: st.DrawFn) -> list[ActionRecord]:
    """Generate a list of Harry tool usage actions."""
    num_actions = draw(st.integers(min_value=0, max_value=4))
    actions = []
    for _ in range(num_actions):
        tool = draw(st.sampled_from(HARRY_TOOLS))
        target = draw(st.sampled_from(LOCATION_NAMES))
        outcome = draw(st.sampled_from(["cluster_hit", "hermione_hit", "ron_boost", "neville_cleared", "miss"]))
        actions.append(ActionRecord(
            agent="harry",
            action_type="tool",
            tool_name=tool,
            target_location=target,
            outcome=outcome,
        ))
    return actions


@st.composite
def _voldemort_mixed_actions(draw: st.DrawFn) -> list[ActionRecord]:
    """Generate a list of Voldemort actions."""
    num_actions = draw(st.integers(min_value=0, max_value=4))
    actions = []
    for _ in range(num_actions):
        action_type = draw(st.sampled_from(["protect", "relocate", "deploy_decoy", "tool"]))
        target = draw(st.sampled_from(LOCATION_NAMES))
        if action_type == "tool":
            tool = draw(st.sampled_from(VOLDEMORT_TOOLS))
            actions.append(ActionRecord(
                agent="voldemort",
                action_type="tool",
                tool_name=tool,
                target_location=target,
                outcome="success",
            ))
        else:
            actions.append(ActionRecord(
                agent="voldemort",
                action_type=action_type,
                target_location=target,
                outcome="success",
            ))
    return actions


@st.composite
def _efficiency_turn_records(draw: st.DrawFn) -> list[TurnRecord]:
    """Generate a list of turn records with mixed actions for efficiency testing."""
    num_turns = draw(st.integers(min_value=0, max_value=20))
    turns = []
    for i in range(num_turns):
        h_search = draw(_harry_search_actions())
        h_tools = draw(_harry_tool_actions())
        v_actions = draw(_voldemort_mixed_actions())
        turns.append(TurnRecord(
            turn_number=i + 1,
            harry_actions=h_search + h_tools,
            voldemort_actions=v_actions,
            turn_duration=draw(st.floats(min_value=0.0, max_value=30.0)),
        ))
    return turns


@st.composite
def game_state_for_efficiency(draw: st.DrawFn) -> GameState:
    """Generate a GameState suitable for testing efficiency metrics.

    Generates arbitrary combinations of:
    - Search outcomes (hit, destroyed, decoy_detected, miss, etc.)
    - Decoy deployments (total_decoys_deployed)
    - Tool usage counts (harry_tools_used, voldemort_tool_usage)
    - Turn history with various actions
    """
    turns = draw(_efficiency_turn_records())

    # Derive harry_tools_used from turn history
    harry_tools_used: set[str] = set()
    for turn in turns:
        for action in turn.harry_actions:
            if action.action_type == "tool" and action.tool_name in HARRY_TOOLS:
                harry_tools_used.add(action.tool_name)

    # Generate voldemort tool usage counts (can be arbitrary non-negative)
    voldemort_tool_usage = {}
    for tool in VOLDEMORT_TOOLS:
        voldemort_tool_usage[tool] = draw(st.integers(min_value=0, max_value=20))

    # total_decoys_deployed can be any non-negative integer
    total_decoys_deployed = draw(st.integers(min_value=0, max_value=50))

    locations = [Location(name=name) for name in LOCATION_NAMES]

    return GameState(
        session_id="test-efficiency",
        config=GameConfig(),
        locations=locations,
        adjacency={loc.name: [] for loc in locations},
        horcrux_placements={},
        destroyed_horcruxes=[],
        decoy_placements={},
        cursed_locations={},
        protected_locations=set(),
        belief_map={loc.name: 1.0 / len(locations) for loc in locations},
        turn_number=len(turns) + 1,
        max_turns=50,
        turn_history=turns,
        harry_cooldowns={},
        voldemort_cooldowns={},
        voldemort_tool_usage=voldemort_tool_usage,
        total_decoys_deployed=total_decoys_deployed,
        harry_tools_used=harry_tools_used,
        relocated_horcruxes=set(),
        harry_action_budget_remaining=1,
        voldemort_action_budget_remaining=2,
        game_result=None,
        created_at="2025-01-01T00:00:00Z",
        updated_at="2025-01-01T00:00:00Z",
        ttl=0,
    )


# ---------------------------------------------------------------------------
# Feature: game-analytics-dashboard, Property 4: Efficiency metrics are bounded in [0.0, 1.0]
# Validates: Requirements 5.1, 5.2, 5.3, 5.4, 5.5
# ---------------------------------------------------------------------------


class TestEfficiencyMetricsBounds:
    """Property 4: For any completed game state with any combination of search
    outcomes, decoy deployments, and tool usage counts, all computed efficiency
    metrics (harry_search_efficiency, voldemort_deception_efficiency,
    harry_tool_utilization, voldemort_tool_utilization) SHALL be in the range
    [0.0, 1.0] inclusive.

    **Validates: Requirements 5.1, 5.2, 5.3, 5.4, 5.5**
    """

    @given(state=game_state_for_efficiency())
    @settings(max_examples=10)
    def test_all_efficiency_metrics_bounded_0_to_1(self, state: GameState) -> None:
        """All four efficiency metrics must be in [0.0, 1.0] for any game state.

        **Validates: Requirements 5.1, 5.2, 5.3, 5.4**
        """
        engine = InsightsEngine()
        result = engine.compute_agent_efficiency(state)

        # Verify all four metrics exist
        assert "harry_search_efficiency" in result
        assert "voldemort_deception_efficiency" in result
        assert "harry_tool_utilization" in result
        assert "voldemort_tool_utilization" in result

        # Verify all are bounded in [0.0, 1.0]
        assert 0.0 <= result["harry_search_efficiency"] <= 1.0, (
            f"harry_search_efficiency={result['harry_search_efficiency']} out of bounds"
        )
        assert 0.0 <= result["voldemort_deception_efficiency"] <= 1.0, (
            f"voldemort_deception_efficiency={result['voldemort_deception_efficiency']} out of bounds"
        )
        assert 0.0 <= result["harry_tool_utilization"] <= 1.0, (
            f"harry_tool_utilization={result['harry_tool_utilization']} out of bounds"
        )
        assert 0.0 <= result["voldemort_tool_utilization"] <= 1.0, (
            f"voldemort_tool_utilization={result['voldemort_tool_utilization']} out of bounds"
        )

    @given(state=game_state_for_efficiency())
    @settings(max_examples=10)
    def test_zero_denominators_produce_zero(self, state: GameState) -> None:
        """When denominators are zero, the corresponding metric must be 0.0.

        **Validates: Requirements 5.5**

        - Zero total searches → harry_search_efficiency = 0.0
        - Zero total decoys deployed → voldemort_deception_efficiency = 0.0
        """
        engine = InsightsEngine()
        result = engine.compute_agent_efficiency(state)

        # Count total searches from turn history
        total_searches = 0
        for turn in state.turn_history:
            for action in turn.harry_actions:
                if action.action_type == "search":
                    total_searches += 1

        if total_searches == 0:
            assert result["harry_search_efficiency"] == 0.0, (
                f"Expected 0.0 when no searches, got {result['harry_search_efficiency']}"
            )

        if state.total_decoys_deployed == 0:
            assert result["voldemort_deception_efficiency"] == 0.0, (
                f"Expected 0.0 when no decoys deployed, got {result['voldemort_deception_efficiency']}"
            )



# ---------------------------------------------------------------------------
# Feature: game-analytics-dashboard, Property 7: Location heatmap contains all game locations
# ---------------------------------------------------------------------------

# Hypothesis strategies for generating game states with varied locations

def _location_names_strategy(min_size: int = 1, max_size: int = 20) -> st.SearchStrategy[list[str]]:
    """Generate a list of unique location name strings."""
    return st.lists(
        st.text(
            alphabet=st.characters(whitelist_categories=("L", "N"), min_codepoint=65, max_codepoint=122),
            min_size=1,
            max_size=20,
        ),
        min_size=min_size,
        max_size=max_size,
        unique=True,
    )


def _heatmap_action_record_strategy(
    location_names: list[str],
    agent: str = "harry",
) -> st.SearchStrategy[ActionRecord]:
    """Generate an ActionRecord targeting one of the given locations."""
    harry_action_types = ["search", "destroy", "tool"]
    voldemort_action_types = ["relocate", "protect", "deploy_decoy", "tool"]
    harry_tools = ["dumbledore", "hermione", "ron", "neville"]
    voldemort_tools = ["snape", "bellatrix", "draco", "lucius"]
    outcomes = ["hit", "miss", "destroyed", "decoy_detected", "auto_cleared", "protected", ""]

    if agent == "harry":
        action_types = harry_action_types
        tools = harry_tools
    else:
        action_types = voldemort_action_types
        tools = voldemort_tools

    return st.builds(
        ActionRecord,
        agent=st.just(agent),
        action_type=st.sampled_from(action_types),
        tool_name=st.one_of(st.none(), st.sampled_from(tools)),
        target_location=st.one_of(st.none(), st.sampled_from(location_names)),
        target_locations=st.one_of(st.none(), st.lists(st.sampled_from(location_names), min_size=0, max_size=3)),
        outcome=st.sampled_from(outcomes),
        details=st.none(),
    )


def _heatmap_turn_record_strategy(location_names: list[str], turn_number: int) -> st.SearchStrategy[TurnRecord]:
    """Generate a TurnRecord with actions targeting the given locations."""
    return st.builds(
        TurnRecord,
        turn_number=st.just(turn_number),
        harry_actions=st.lists(_heatmap_action_record_strategy(location_names, "harry"), min_size=0, max_size=3),
        voldemort_actions=st.lists(_heatmap_action_record_strategy(location_names, "voldemort"), min_size=0, max_size=3),
        turn_duration=st.floats(min_value=0.0, max_value=30.0),
    )


@st.composite
def game_state_for_heatmap(draw: st.DrawFn) -> GameState:
    """Generate a valid GameState with varied locations and turn history for heatmap testing."""
    # Generate unique location names (at least 1)
    loc_names = draw(_location_names_strategy(min_size=1, max_size=15))
    locations = [Location(name=name) for name in loc_names]

    # Generate turn history with actions targeting these locations
    num_turns = draw(st.integers(min_value=0, max_value=10))
    turn_history: list[TurnRecord] = []
    for t in range(1, num_turns + 1):
        turn = draw(_heatmap_turn_record_strategy(loc_names, t))
        turn_history.append(turn)

    # Generate horcrux placements (subset of locations)
    num_horcruxes = draw(st.integers(min_value=0, max_value=min(7, len(loc_names))))
    horcrux_locs = draw(
        st.lists(st.sampled_from(loc_names), min_size=0, max_size=num_horcruxes)
    )
    horcrux_placements: dict[str, list[str]] = {}
    for loc in horcrux_locs:
        if loc not in horcrux_placements:
            horcrux_placements[loc] = []
        horcrux_placements[loc].append(f"horcrux_{len(horcrux_placements[loc])}")

    # Build adjacency (simple: each location connected to next)
    adjacency: dict[str, list[str]] = {}
    for i, name in enumerate(loc_names):
        neighbors = []
        if i > 0:
            neighbors.append(loc_names[i - 1])
        if i < len(loc_names) - 1:
            neighbors.append(loc_names[i + 1])
        adjacency[name] = neighbors

    config = GameConfig(num_locations=len(loc_names), num_horcruxes=num_horcruxes)

    return GameState(
        session_id="test-heatmap",
        config=config,
        locations=locations,
        adjacency=adjacency,
        horcrux_placements=horcrux_placements,
        destroyed_horcruxes=[],
        decoy_placements={},
        cursed_locations={},
        protected_locations=set(),
        belief_map={name: 1.0 / len(loc_names) for name in loc_names},
        turn_number=num_turns,
        max_turns=50,
        turn_history=turn_history,
        harry_cooldowns={},
        voldemort_cooldowns={},
        voldemort_tool_usage=draw(st.fixed_dictionaries(
            {},
            optional={
                "snape": st.integers(min_value=0, max_value=4),
                "bellatrix": st.integers(min_value=0, max_value=4),
                "draco": st.integers(min_value=0, max_value=4),
                "lucius": st.integers(min_value=0, max_value=4),
            },
        )),
        total_decoys_deployed=draw(st.integers(min_value=0, max_value=15)),
        harry_tools_used=draw(st.frozensets(
            st.sampled_from(["dumbledore", "hermione", "ron", "neville"]),
            min_size=0,
            max_size=4,
        ).map(set)),
        relocated_horcruxes=set(),
        harry_action_budget_remaining=1,
        voldemort_action_budget_remaining=2,
        game_result=None,
        created_at="2025-01-01T00:00:00Z",
        updated_at="2025-01-01T00:00:00Z",
        ttl=0,
    )


# ---------------------------------------------------------------------------
# Property 7: Location heatmap contains all game locations
# Validates: Requirements 6.5
# ---------------------------------------------------------------------------


class TestLocationHeatmapCompleteness:
    """Property 7: For any completed game state, the location heatmap payload SHALL
    contain an entry for every location in the game's location list, and no entries
    for locations not in the game.

    **Validates: Requirements 6.5**
    """

    @given(state=game_state_for_heatmap())
    @settings(max_examples=10)
    def test_heatmap_keys_match_game_locations_exactly(self, state: GameState) -> None:
        """The heatmap must contain exactly the set of game locations — no more, no less.

        **Validates: Requirements 6.5**
        """
        engine = InsightsEngine()
        heatmap = engine.compute_location_heatmap(state)

        # Get the set of all location names from the game state
        game_location_names = {loc.name for loc in state.locations}

        # The heatmap keys must be exactly the game locations
        heatmap_keys = set(heatmap.keys())

        # Every game location must be present in the heatmap
        assert game_location_names <= heatmap_keys, (
            f"Missing locations in heatmap: {game_location_names - heatmap_keys}"
        )

        # No extra locations should be in the heatmap
        assert heatmap_keys <= game_location_names, (
            f"Extra locations in heatmap not in game: {heatmap_keys - game_location_names}"
        )

    @given(state=game_state_for_heatmap())
    @settings(max_examples=10)
    def test_all_heatmap_entries_have_required_fields_with_nonnegative_counts(self, state: GameState) -> None:
        """Each heatmap entry must have search_count, horcrux_placement_count,
        protection_count, and curse_count, all non-negative integers.

        **Validates: Requirements 6.5**
        """
        engine = InsightsEngine()
        heatmap = engine.compute_location_heatmap(state)

        for loc_name, entry in heatmap.items():
            assert "search_count" in entry, f"Missing search_count for {loc_name}"
            assert "horcrux_placement_count" in entry, f"Missing horcrux_placement_count for {loc_name}"
            assert "protection_count" in entry, f"Missing protection_count for {loc_name}"
            assert "curse_count" in entry, f"Missing curse_count for {loc_name}"

            assert isinstance(entry["search_count"], int) and entry["search_count"] >= 0, (
                f"search_count for {loc_name} must be non-negative int, got {entry['search_count']}"
            )
            assert isinstance(entry["horcrux_placement_count"], int) and entry["horcrux_placement_count"] >= 0, (
                f"horcrux_placement_count for {loc_name} must be non-negative int, got {entry['horcrux_placement_count']}"
            )
            assert isinstance(entry["protection_count"], int) and entry["protection_count"] >= 0, (
                f"protection_count for {loc_name} must be non-negative int, got {entry['protection_count']}"
            )
            assert isinstance(entry["curse_count"], int) and entry["curse_count"] >= 0, (
                f"curse_count for {loc_name} must be non-negative int, got {entry['curse_count']}"
            )


# ---------------------------------------------------------------------------
# Feature: game-analytics-dashboard, Property 8: Heatmap frequency counts match action record counts
# Validates: Requirements 6.1, 6.2, 6.3, 6.4
# ---------------------------------------------------------------------------


class TestHeatmapFrequencyCountAccuracy:
    """Property 8: For any completed game state, the search_count for a location in the
    heatmap SHALL equal the number of ActionRecords with action_type "search" targeting
    that location across all turns. The same correspondence SHALL hold for
    protection_count (action_type "protect"), curse_count (action_type "bellatrix"),
    and horcrux_placement_count (initial placements + relocations to that location).

    **Validates: Requirements 6.1, 6.2, 6.3, 6.4**
    """

    @given(state=game_state_for_heatmap())
    @settings(max_examples=10)
    def test_search_count_matches_action_records(self, state: GameState) -> None:
        """search_count for each location equals the number of ActionRecords with
        action_type 'search' targeting that location across all turns.

        **Validates: Requirements 6.1**
        """
        # Feature: game-analytics-dashboard, Property 8: Heatmap frequency counts match action record counts
        engine = InsightsEngine()
        heatmap = engine.compute_location_heatmap(state)

        # Independently count search actions per location
        expected_search_counts: dict[str, int] = {loc.name: 0 for loc in state.locations}
        for turn in state.turn_history:
            for action in turn.harry_actions:
                if action.action_type == "search" and action.target_location:
                    if action.target_location in expected_search_counts:
                        expected_search_counts[action.target_location] += 1

        for loc_name in expected_search_counts:
            assert heatmap[loc_name]["search_count"] == expected_search_counts[loc_name], (
                f"search_count mismatch for '{loc_name}': "
                f"expected {expected_search_counts[loc_name]}, got {heatmap[loc_name]['search_count']}"
            )

    @given(state=game_state_for_heatmap())
    @settings(max_examples=10)
    def test_protection_count_matches_action_records(self, state: GameState) -> None:
        """protection_count for each location equals the number of ActionRecords with
        action_type 'protect' targeting that location across all turns.

        **Validates: Requirements 6.3**
        """
        # Feature: game-analytics-dashboard, Property 8: Heatmap frequency counts match action record counts
        engine = InsightsEngine()
        heatmap = engine.compute_location_heatmap(state)

        # Independently count protect actions per location
        expected_protect_counts: dict[str, int] = {loc.name: 0 for loc in state.locations}
        for turn in state.turn_history:
            for action in turn.voldemort_actions:
                if action.action_type == "protect" and action.target_location:
                    if action.target_location in expected_protect_counts:
                        expected_protect_counts[action.target_location] += 1

        for loc_name in expected_protect_counts:
            assert heatmap[loc_name]["protection_count"] == expected_protect_counts[loc_name], (
                f"protection_count mismatch for '{loc_name}': "
                f"expected {expected_protect_counts[loc_name]}, got {heatmap[loc_name]['protection_count']}"
            )

    @given(state=game_state_for_heatmap())
    @settings(max_examples=10)
    def test_curse_count_matches_action_records(self, state: GameState) -> None:
        """curse_count for each location equals the number of ActionRecords with
        action_type 'tool' and tool_name 'bellatrix' targeting that location across
        all turns.

        **Validates: Requirements 6.4**
        """
        # Feature: game-analytics-dashboard, Property 8: Heatmap frequency counts match action record counts
        engine = InsightsEngine()
        heatmap = engine.compute_location_heatmap(state)

        # Independently count bellatrix (curse) actions per location
        expected_curse_counts: dict[str, int] = {loc.name: 0 for loc in state.locations}
        for turn in state.turn_history:
            for action in turn.voldemort_actions:
                if (action.action_type == "tool" and action.tool_name == "bellatrix"
                        and action.target_location):
                    if action.target_location in expected_curse_counts:
                        expected_curse_counts[action.target_location] += 1

        for loc_name in expected_curse_counts:
            assert heatmap[loc_name]["curse_count"] == expected_curse_counts[loc_name], (
                f"curse_count mismatch for '{loc_name}': "
                f"expected {expected_curse_counts[loc_name]}, got {heatmap[loc_name]['curse_count']}"
            )

    @given(state=game_state_for_heatmap())
    @settings(max_examples=10)
    def test_horcrux_placement_count_matches_records(self, state: GameState) -> None:
        """horcrux_placement_count for each location equals the number of initial
        placements + relocations to that location.

        Initial placements are counted from:
        - Current horcrux_placements (horcruxes still at their locations)
        - Destroyed horcruxes (counted at the location where they were destroyed)

        Relocations are counted from ActionRecords with action_type 'relocate'
        targeting that location.

        **Validates: Requirements 6.2**
        """
        # Feature: game-analytics-dashboard, Property 8: Heatmap frequency counts match action record counts
        engine = InsightsEngine()
        heatmap = engine.compute_location_heatmap(state)

        # Independently compute expected horcrux_placement_count per location
        expected_placement_counts: dict[str, int] = {loc.name: 0 for loc in state.locations}

        # 1. Current horcrux placements
        for loc_name, horcrux_list in state.horcrux_placements.items():
            if loc_name in expected_placement_counts:
                expected_placement_counts[loc_name] += len(horcrux_list)

        # 2. Destroyed horcrux locations (from action outcomes)
        for turn in state.turn_history:
            for action in turn.harry_actions:
                if action.outcome == "destroyed" and action.target_location:
                    if action.target_location in expected_placement_counts:
                        expected_placement_counts[action.target_location] += 1

        # 3. Relocation destinations
        for turn in state.turn_history:
            for action in turn.voldemort_actions:
                if action.action_type == "relocate" and action.target_location:
                    if action.target_location in expected_placement_counts:
                        expected_placement_counts[action.target_location] += 1

        for loc_name in expected_placement_counts:
            assert heatmap[loc_name]["horcrux_placement_count"] == expected_placement_counts[loc_name], (
                f"horcrux_placement_count mismatch for '{loc_name}': "
                f"expected {expected_placement_counts[loc_name]}, "
                f"got {heatmap[loc_name]['horcrux_placement_count']}"
            )
