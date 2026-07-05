# Feature: game-analytics-dashboard, Property 13: Deserialization ignores unrecognized attributes
"""Property-based tests for analytics data model deserialization.

Tests that deserialization ignores unrecognized attributes without raising errors.
"""

from decimal import Decimal

import pytest
from hypothesis import given, settings, assume
from hypothesis import strategies as st

from analytics.models import GameSummary, TurnDetail, InsightRecord, VALID_INSIGHT_TYPES


# --- Hypothesis Strategies ---

_iso_timestamp_strategy = st.datetimes(
    min_value=st.just(None).map(lambda _: __import__("datetime").datetime(2020, 1, 1)),
    max_value=st.just(None).map(lambda _: __import__("datetime").datetime(2030, 12, 31)),
).map(lambda dt: dt.strftime("%Y-%m-%dT%H:%M:%S+00:00"))

# Simpler timestamp strategy
_iso_timestamps = st.from_regex(
    r"20[2-3][0-9]-[01][0-9]-[0-3][0-9]T[0-2][0-9]:[0-5][0-9]:[0-5][0-9]\+00:00",
    fullmatch=True,
).filter(lambda s: _is_valid_iso(s))


def _is_valid_iso(s: str) -> bool:
    """Check if a string is a valid ISO 8601 timestamp."""
    try:
        from datetime import datetime, timezone
        dt = datetime.fromisoformat(s)
        return True
    except (ValueError, TypeError):
        return False


_valid_timestamps = st.sampled_from([
    "2024-01-15T10:30:00+00:00",
    "2024-06-20T14:45:30+00:00",
    "2024-12-01T08:00:00+00:00",
    "2025-03-10T22:15:45+00:00",
    "2023-07-04T16:20:10+00:00",
])

_harry_tools = st.lists(
    st.sampled_from(["dumbledore", "hermione", "ron", "neville"]),
    min_size=0,
    max_size=4,
)

_voldemort_tools = st.lists(
    st.sampled_from(["snape", "bellatrix", "draco", "lucius"]),
    min_size=0,
    max_size=4,
)

_insight_types = st.sampled_from(sorted(VALID_INSIGHT_TYPES))

# Strategy for generating extra attributes with various DynamoDB-compatible values
_extra_attr_values = st.one_of(
    st.text(min_size=1, max_size=50),
    st.integers(min_value=-1000, max_value=1000),
    st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False).map(lambda f: Decimal(str(round(f, 6)))),
    st.lists(st.text(min_size=1, max_size=20), min_size=0, max_size=5),
    st.dictionaries(
        keys=st.text(min_size=1, max_size=10, alphabet=st.characters(whitelist_categories=("L", "N"))),
        values=st.text(min_size=1, max_size=20),
        min_size=0,
        max_size=3,
    ),
    st.booleans(),
)

# Strategy for generating extra attribute names that don't collide with model fields
_game_summary_fields = frozenset([
    "game_id", "winner", "total_turns", "horcruxes_destroyed", "decoys_deployed",
    "total_game_duration_seconds", "harry_tools_used", "voldemort_tools_used",
    "created_at", "game_config", "ttl",
])

_turn_detail_fields = frozenset([
    "game_id", "turn_number", "harry_actions", "voldemort_actions",
    "turn_duration_seconds", "harry_budget_remaining", "voldemort_budget_remaining",
    "horcruxes_destroyed_this_turn", "decoys_deployed_this_turn", "timestamp", "ttl",
])

_insight_record_fields = frozenset([
    "game_id", "insight_type", "payload", "computed_at", "ttl",
])

_extra_attr_names = st.text(
    min_size=1,
    max_size=30,
    alphabet=st.characters(whitelist_categories=("L", "N"), whitelist_characters="_"),
).filter(lambda s: s[0].isalpha())


def _extra_attributes_strategy(excluded_fields: frozenset) -> st.SearchStrategy:
    """Generate a dict of 1-5 extra attributes not in the excluded fields."""
    return st.dictionaries(
        keys=_extra_attr_names.filter(lambda name: name not in excluded_fields),
        values=_extra_attr_values,
        min_size=1,
        max_size=5,
    )


# --- Strategy for valid DynamoDB items ---

@st.composite
def game_summary_dynamo_items(draw):
    """Generate a valid GameSummary DynamoDB item dict."""
    game_id = draw(st.text(min_size=1, max_size=30, alphabet=st.characters(whitelist_categories=("L", "N"))))
    winner = draw(st.sampled_from(["harry", "voldemort"]))
    total_turns = draw(st.integers(min_value=1, max_value=50))
    horcruxes_destroyed = draw(st.integers(min_value=0, max_value=7))
    decoys_deployed = draw(st.integers(min_value=0, max_value=15))
    total_game_duration_seconds = draw(
        st.floats(min_value=0.0, max_value=3000.0, allow_nan=False, allow_infinity=False)
    )
    harry_tools_used = draw(_harry_tools)
    voldemort_tools_used = draw(_voldemort_tools)
    created_at = draw(_valid_timestamps)
    game_config = draw(st.fixed_dictionaries({"max_turns": st.integers(1, 50)}))
    ttl = draw(st.integers(min_value=1000000000, max_value=2000000000))

    item = {
        "game_id": game_id,
        "winner": winner,
        "total_turns": total_turns,
        "horcruxes_destroyed": horcruxes_destroyed,
        "decoys_deployed": decoys_deployed,
        "total_game_duration_seconds": Decimal(str(round(total_game_duration_seconds, 6))),
        "harry_tools_used": harry_tools_used,
        "voldemort_tools_used": voldemort_tools_used,
        "created_at": created_at,
        "game_config": game_config,
        "ttl": ttl,
    }
    return item


@st.composite
def turn_detail_dynamo_items(draw):
    """Generate a valid TurnDetail DynamoDB item dict."""
    game_id = draw(st.text(min_size=1, max_size=30, alphabet=st.characters(whitelist_categories=("L", "N"))))
    turn_number = draw(st.integers(min_value=1, max_value=50))
    harry_actions = draw(st.lists(
        st.fixed_dictionaries({
            "agent": st.just("harry"),
            "action_type": st.sampled_from(["search", "destroy"]),
            "outcome": st.sampled_from(["success", "failure"]),
        }),
        min_size=0,
        max_size=1,
    ))
    voldemort_actions = draw(st.lists(
        st.fixed_dictionaries({
            "agent": st.just("voldemort"),
            "action_type": st.sampled_from(["protect", "relocate", "deploy_decoy"]),
            "outcome": st.sampled_from(["success", "failure"]),
        }),
        min_size=0,
        max_size=2,
    ))
    turn_duration_seconds = draw(
        st.floats(min_value=0.0, max_value=30.0, allow_nan=False, allow_infinity=False)
    )
    harry_budget_remaining = draw(st.integers(min_value=0, max_value=1))
    voldemort_budget_remaining = draw(st.integers(min_value=0, max_value=2))
    horcruxes_destroyed_this_turn = draw(st.integers(min_value=0, max_value=7))
    decoys_deployed_this_turn = draw(st.integers(min_value=0, max_value=3))
    timestamp = draw(_valid_timestamps)
    ttl = draw(st.integers(min_value=1000000000, max_value=2000000000))

    item = {
        "game_id": game_id,
        "turn_number": turn_number,
        "harry_actions": harry_actions,
        "voldemort_actions": voldemort_actions,
        "turn_duration_seconds": Decimal(str(round(turn_duration_seconds, 6))),
        "harry_budget_remaining": harry_budget_remaining,
        "voldemort_budget_remaining": voldemort_budget_remaining,
        "horcruxes_destroyed_this_turn": horcruxes_destroyed_this_turn,
        "decoys_deployed_this_turn": decoys_deployed_this_turn,
        "timestamp": timestamp,
        "ttl": ttl,
    }
    return item


@st.composite
def insight_record_dynamo_items(draw):
    """Generate a valid InsightRecord DynamoDB item dict."""
    game_id = draw(st.text(min_size=1, max_size=30, alphabet=st.characters(whitelist_categories=("L", "N"))))
    insight_type = draw(_insight_types)
    payload = draw(st.fixed_dictionaries({
        "metric_a": st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False).map(lambda f: Decimal(str(round(f, 6)))),
    }))
    computed_at = draw(_valid_timestamps)
    ttl = draw(st.integers(min_value=1000000000, max_value=2000000000))

    item = {
        "game_id": game_id,
        "insight_type": insight_type,
        "payload": payload,
        "computed_at": computed_at,
        "ttl": ttl,
    }
    return item


# --- Property 13 Tests ---
# **Validates: Requirements 14.7**


class TestDeserializationIgnoresExtraAttributes:
    """Property 13: Deserialization ignores unrecognized attributes.

    For any valid DynamoDB item dict with additional attributes not defined in
    the target data model, deserialization SHALL succeed and produce a valid
    model object, ignoring the extra attributes without raising an error.
    """

    @given(
        item=game_summary_dynamo_items(),
        extra_attrs=_extra_attributes_strategy(_game_summary_fields),
    )
    @settings(max_examples=10)
    def test_game_summary_ignores_extra_attributes(self, item, extra_attrs):
        """GameSummary.from_dynamo_item ignores unrecognized attributes.

        **Validates: Requirements 14.7**
        """
        # Add extra attributes to the valid item
        item_with_extras = {**item, **extra_attrs}

        # Deserialization should succeed without error
        result = GameSummary.from_dynamo_item(item_with_extras)

        # Result should be a valid GameSummary
        assert isinstance(result, GameSummary)
        assert result.game_id == item["game_id"]
        assert result.winner == item["winner"]
        assert result.total_turns == int(item["total_turns"])
        assert result.horcruxes_destroyed == int(item["horcruxes_destroyed"])
        assert result.decoys_deployed == int(item["decoys_deployed"])
        assert result.harry_tools_used == item["harry_tools_used"]
        assert result.voldemort_tools_used == item["voldemort_tools_used"]
        assert result.created_at == item["created_at"]
        assert result.game_config == item["game_config"]
        assert result.ttl == int(item["ttl"])

    @given(
        item=turn_detail_dynamo_items(),
        extra_attrs=_extra_attributes_strategy(_turn_detail_fields),
    )
    @settings(max_examples=10)
    def test_turn_detail_ignores_extra_attributes(self, item, extra_attrs):
        """TurnDetail.from_dynamo_item ignores unrecognized attributes.

        **Validates: Requirements 14.7**
        """
        # Add extra attributes to the valid item
        item_with_extras = {**item, **extra_attrs}

        # Deserialization should succeed without error
        result = TurnDetail.from_dynamo_item(item_with_extras)

        # Result should be a valid TurnDetail
        assert isinstance(result, TurnDetail)
        assert result.game_id == item["game_id"]
        assert result.turn_number == int(item["turn_number"])
        assert result.harry_actions == item["harry_actions"]
        assert result.voldemort_actions == item["voldemort_actions"]
        assert result.harry_budget_remaining == int(item["harry_budget_remaining"])
        assert result.voldemort_budget_remaining == int(item["voldemort_budget_remaining"])
        assert result.horcruxes_destroyed_this_turn == int(item["horcruxes_destroyed_this_turn"])
        assert result.decoys_deployed_this_turn == int(item["decoys_deployed_this_turn"])
        assert result.timestamp == item["timestamp"]
        assert result.ttl == int(item["ttl"])

    @given(
        item=insight_record_dynamo_items(),
        extra_attrs=_extra_attributes_strategy(_insight_record_fields),
    )
    @settings(max_examples=10)
    def test_insight_record_ignores_extra_attributes(self, item, extra_attrs):
        """InsightRecord.from_dynamo_item ignores unrecognized attributes.

        **Validates: Requirements 14.7**
        """
        # Add extra attributes to the valid item
        item_with_extras = {**item, **extra_attrs}

        # Deserialization should succeed without error
        result = InsightRecord.from_dynamo_item(item_with_extras)

        # Result should be a valid InsightRecord
        assert isinstance(result, InsightRecord)
        assert result.game_id == item["game_id"]
        assert result.insight_type == item["insight_type"]
        assert result.computed_at == item["computed_at"]
        assert result.ttl == int(item["ttl"])


# ---------------------------------------------------------------------------
# Feature: game-analytics-dashboard, Property 3: Insight type validation rejects invalid types
# ---------------------------------------------------------------------------

# **Validates: Requirements 3.2**
# Property 3: For any string that is not one of "agent_efficiency", "location_heatmap",
# "tool_effectiveness", "decision_patterns", or "game_momentum", attempting to create an
# InsightRecord with that insight_type SHALL raise a validation error. For any string
# that IS one of those five values, creation SHALL succeed.


# Strategy for invalid insight types: any string NOT in the valid set
_invalid_insight_types = st.text(min_size=0, max_size=100).filter(
    lambda s: s not in VALID_INSIGHT_TYPES
)

# Strategy for valid insight types: one of the 5 allowed values
_valid_insight_types_strategy = st.sampled_from(sorted(VALID_INSIGHT_TYPES))


class TestInsightTypeValidation:
    """Property 3: Insight type validation rejects invalid types.

    For any string that is not one of the 5 valid insight types, attempting to
    create an InsightRecord with that insight_type SHALL raise a validation error.
    For any string that IS one of those five values, creation SHALL succeed.
    """

    @given(
        invalid_type=_invalid_insight_types,
        game_id=st.text(
            min_size=1,
            max_size=30,
            alphabet=st.characters(whitelist_categories=("L", "N")),
        ),
        payload=st.fixed_dictionaries({
            "metric": st.floats(
                min_value=0.0, max_value=1.0,
                allow_nan=False, allow_infinity=False,
            ).map(lambda f: round(f, 6)),
        }),
        computed_at=_valid_timestamps,
        ttl=st.integers(min_value=1000000000, max_value=2000000000),
    )
    @settings(max_examples=10)
    def test_invalid_insight_type_raises_validation_error(
        self, invalid_type, game_id, payload, computed_at, ttl
    ):
        """For any string NOT in the 5 valid insight types, creating an
        InsightRecord SHALL raise a ValueError.

        **Validates: Requirements 3.2**
        """
        # Feature: game-analytics-dashboard, Property 3: Insight type validation rejects invalid types
        with pytest.raises(ValueError, match="Invalid insight_type"):
            InsightRecord(
                game_id=game_id,
                insight_type=invalid_type,
                payload=payload,
                computed_at=computed_at,
                ttl=ttl,
            )

    @given(
        valid_type=_valid_insight_types_strategy,
        game_id=st.text(
            min_size=1,
            max_size=30,
            alphabet=st.characters(whitelist_categories=("L", "N")),
        ),
        payload=st.fixed_dictionaries({
            "metric": st.floats(
                min_value=0.0, max_value=1.0,
                allow_nan=False, allow_infinity=False,
            ).map(lambda f: round(f, 6)),
        }),
        computed_at=_valid_timestamps,
        ttl=st.integers(min_value=1000000000, max_value=2000000000),
    )
    @settings(max_examples=10)
    def test_valid_insight_type_creation_succeeds(
        self, valid_type, game_id, payload, computed_at, ttl
    ):
        """For any string that IS one of the 5 valid insight types, creating
        an InsightRecord SHALL succeed.

        **Validates: Requirements 3.2**
        """
        # Feature: game-analytics-dashboard, Property 3: Insight type validation rejects invalid types
        record = InsightRecord(
            game_id=game_id,
            insight_type=valid_type,
            payload=payload,
            computed_at=computed_at,
            ttl=ttl,
        )
        assert record.insight_type == valid_type
        assert record.game_id == game_id
        assert record.payload == payload
        assert record.computed_at == computed_at
        assert record.ttl == ttl
