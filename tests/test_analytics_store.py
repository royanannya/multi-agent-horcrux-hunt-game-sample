"""Property-based and integration tests for analytics/store.py (AnalyticsStore).

Uses Hypothesis for property-based testing and moto to mock DynamoDB.
Integration tests validate CRUD operations against mocked DynamoDB tables.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal

import boto3
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from moto import mock_aws

from analytics.models import GameSummary, InsightRecord, TurnDetail, _compute_ttl
from analytics.store import AnalyticsStore


# ---------------------------------------------------------------------------
# Hypothesis strategies
# ---------------------------------------------------------------------------

def _iso_timestamp_strategy():
    """Generate ISO 8601 UTC timestamps within a reasonable range."""
    return st.datetimes(
        min_value=datetime(2020, 1, 1),
        max_value=datetime(2030, 12, 31),
    ).map(lambda dt: dt.strftime("%Y-%m-%dT%H:%M:%SZ"))


def _game_summary_strategy():
    """Generate a valid GameSummary with a random created_at timestamp."""
    return st.builds(
        GameSummary,
        game_id=st.uuids().map(str),
        winner=st.sampled_from(["harry", "voldemort"]),
        total_turns=st.integers(min_value=1, max_value=50),
        horcruxes_destroyed=st.integers(min_value=0, max_value=7),
        decoys_deployed=st.integers(min_value=0, max_value=15),
        total_game_duration_seconds=st.floats(
            min_value=0.0, max_value=3600.0, allow_nan=False, allow_infinity=False
        ),
        harry_tools_used=st.lists(
            st.sampled_from(["dumbledore", "hermione", "ron", "neville"]),
            max_size=4,
        ),
        voldemort_tools_used=st.lists(
            st.sampled_from(["snape", "bellatrix", "draco", "lucius"]),
            max_size=4,
        ),
        created_at=_iso_timestamp_strategy(),
        game_config=st.just({"max_turns": 50}),
        ttl=st.just(0),
    ).map(_fix_ttl)


def _fix_ttl(summary: GameSummary) -> GameSummary:
    """Set the TTL based on created_at."""
    summary.ttl = _compute_ttl(summary.created_at)
    return summary


# ---------------------------------------------------------------------------
# Helpers — Table creation
# ---------------------------------------------------------------------------

def _create_summary_table(dynamodb_resource):
    """Create the Horcrux_GT_GameSummary table in moto-mocked DynamoDB."""
    dynamodb_resource.create_table(
        TableName="Horcrux_GT_GameSummary",
        KeySchema=[
            {"AttributeName": "game_id", "KeyType": "HASH"},
        ],
        AttributeDefinitions=[
            {"AttributeName": "game_id", "AttributeType": "S"},
            {"AttributeName": "winner", "AttributeType": "S"},
        ],
        BillingMode="PAY_PER_REQUEST",
        GlobalSecondaryIndexes=[
            {
                "IndexName": "WinnerIndex",
                "KeySchema": [
                    {"AttributeName": "winner", "KeyType": "HASH"},
                ],
                "Projection": {"ProjectionType": "ALL"},
            }
        ],
    )


def _create_turn_detail_table(dynamodb_resource):
    """Create the Horcrux_GT_TurnDetail table in moto-mocked DynamoDB."""
    dynamodb_resource.create_table(
        TableName="Horcrux_GT_TurnDetail",
        KeySchema=[
            {"AttributeName": "game_id", "KeyType": "HASH"},
            {"AttributeName": "turn_number", "KeyType": "RANGE"},
        ],
        AttributeDefinitions=[
            {"AttributeName": "game_id", "AttributeType": "S"},
            {"AttributeName": "turn_number", "AttributeType": "N"},
        ],
        BillingMode="PAY_PER_REQUEST",
    )


def _create_insights_table(dynamodb_resource):
    """Create the Horcrux_GT_GameInsights table in moto-mocked DynamoDB."""
    dynamodb_resource.create_table(
        TableName="Horcrux_GT_GameInsights",
        KeySchema=[
            {"AttributeName": "game_id", "KeyType": "HASH"},
            {"AttributeName": "insight_type", "KeyType": "RANGE"},
        ],
        AttributeDefinitions=[
            {"AttributeName": "game_id", "AttributeType": "S"},
            {"AttributeName": "insight_type", "AttributeType": "S"},
        ],
        BillingMode="PAY_PER_REQUEST",
    )


def _create_all_tables(dynamodb_resource):
    """Create all three analytics tables."""
    _create_summary_table(dynamodb_resource)
    _create_turn_detail_table(dynamodb_resource)
    _create_insights_table(dynamodb_resource)


# ---------------------------------------------------------------------------
# Fixtures for integration tests
# ---------------------------------------------------------------------------

@pytest.fixture
def dynamodb_resource():
    """Provide a moto-mocked DynamoDB resource with all tables created."""
    with mock_aws():
        resource = boto3.resource("dynamodb", region_name="us-east-1")
        _create_all_tables(resource)
        yield resource


@pytest.fixture
def store(dynamodb_resource):
    """Provide an AnalyticsStore backed by moto-mocked DynamoDB."""
    return AnalyticsStore(
        summary_table_name="Horcrux_GT_GameSummary",
        turn_detail_table_name="Horcrux_GT_TurnDetail",
        insights_table_name="Horcrux_GT_GameInsights",
        dynamodb_resource=dynamodb_resource,
    )


# ---------------------------------------------------------------------------
# Test data factories
# ---------------------------------------------------------------------------

def _make_game_summary(
    game_id: str = "game-001",
    winner: str = "harry",
    created_at: str = "2025-01-15T10:30:00Z",
    **overrides,
) -> GameSummary:
    """Create a GameSummary with sensible defaults."""
    defaults = dict(
        game_id=game_id,
        winner=winner,
        total_turns=10,
        horcruxes_destroyed=3,
        decoys_deployed=5,
        total_game_duration_seconds=120.5,
        harry_tools_used=["dumbledore", "hermione"],
        voldemort_tools_used=["snape", "bellatrix"],
        created_at=created_at,
        game_config={"max_turns": 50},
        ttl=_compute_ttl(created_at),
    )
    defaults.update(overrides)
    return GameSummary(**defaults)


def _make_turn_detail(
    game_id: str = "game-001",
    turn_number: int = 1,
    timestamp: str = "2025-01-15T10:30:00Z",
    **overrides,
) -> TurnDetail:
    """Create a TurnDetail with sensible defaults.

    Note: None values are omitted during serialization per design spec,
    so we use non-None values in test data to ensure round-trip equality.
    """
    defaults = dict(
        game_id=game_id,
        turn_number=turn_number,
        harry_actions=[
            {"agent": "harry", "action_type": "search",
             "target_location": "Hogwarts", "outcome": "negative"}
        ],
        voldemort_actions=[
            {"agent": "voldemort", "action_type": "protect",
             "target_location": "Diagon Alley", "outcome": "success"}
        ],
        turn_duration_seconds=2.5,
        harry_budget_remaining=0,
        voldemort_budget_remaining=1,
        horcruxes_destroyed_this_turn=0,
        decoys_deployed_this_turn=1,
        timestamp=timestamp,
        ttl=_compute_ttl(timestamp),
    )
    defaults.update(overrides)
    return TurnDetail(**defaults)


def _make_insight_record(
    game_id: str = "game-001",
    insight_type: str = "agent_efficiency",
    computed_at: str = "2025-01-15T10:35:00Z",
    **overrides,
) -> InsightRecord:
    """Create an InsightRecord with sensible defaults."""
    defaults = dict(
        game_id=game_id,
        insight_type=insight_type,
        payload={"harry_search_efficiency": 0.75, "voldemort_deception_efficiency": 0.5},
        computed_at=computed_at,
        ttl=_compute_ttl(computed_at),
    )
    defaults.update(overrides)
    return InsightRecord(**defaults)


# ===========================================================================
# Integration Tests — GameSummary CRUD
# Requirements: 1.1, 1.4, 1.5, 1.6
# ===========================================================================

class TestGameSummaryIntegration:
    """Integration tests for GameSummary write and read operations."""

    def test_write_and_read_game_summary(self, store):
        """Write a GameSummary and read it back via list_game_summaries.

        Validates: Requirements 1.1, 1.4
        """
        summary = _make_game_summary()
        store.write_game_summary(summary)

        results = store.list_game_summaries()
        assert len(results) == 1

        result = results[0]
        assert result.game_id == summary.game_id
        assert result.winner == summary.winner
        assert result.total_turns == summary.total_turns
        assert result.horcruxes_destroyed == summary.horcruxes_destroyed
        assert result.decoys_deployed == summary.decoys_deployed
        assert abs(result.total_game_duration_seconds - summary.total_game_duration_seconds) < 1e-6
        assert result.harry_tools_used == summary.harry_tools_used
        assert result.voldemort_tools_used == summary.voldemort_tools_used
        assert result.created_at == summary.created_at
        assert result.game_config == summary.game_config
        assert result.ttl == summary.ttl

    def test_ttl_attribute_present_in_game_summary(self, store, dynamodb_resource):
        """Verify TTL attribute is stored in the DynamoDB item.

        Validates: Requirements 1.4
        """
        summary = _make_game_summary()
        store.write_game_summary(summary)

        table = dynamodb_resource.Table("Horcrux_GT_GameSummary")
        response = table.get_item(Key={"game_id": summary.game_id})
        item = response["Item"]

        assert "ttl" in item
        assert int(item["ttl"]) == summary.ttl

    def test_overwrite_game_summary_with_duplicate_key(self, store):
        """Writing a GameSummary with the same game_id overwrites the existing record.

        Validates: Requirements 1.6
        """
        summary_v1 = _make_game_summary(game_id="game-dup", winner="harry", total_turns=5)
        summary_v2 = _make_game_summary(game_id="game-dup", winner="voldemort", total_turns=20)

        store.write_game_summary(summary_v1)
        store.write_game_summary(summary_v2)

        results = store.list_game_summaries()
        assert len(results) == 1
        assert results[0].winner == "voldemort"
        assert results[0].total_turns == 20

    def test_gsi_query_on_winner_attribute(self, store, dynamodb_resource):
        """Query the WinnerIndex GSI to find games by winner.

        Validates: Requirements 1.5
        """
        store.write_game_summary(_make_game_summary(game_id="g1", winner="harry"))
        store.write_game_summary(_make_game_summary(game_id="g2", winner="voldemort"))
        store.write_game_summary(_make_game_summary(game_id="g3", winner="harry"))

        # Query the GSI directly
        table = dynamodb_resource.Table("Horcrux_GT_GameSummary")
        response = table.query(
            IndexName="WinnerIndex",
            KeyConditionExpression=boto3.dynamodb.conditions.Key("winner").eq("harry"),
        )

        items = response["Items"]
        assert len(items) == 2
        game_ids = {item["game_id"] for item in items}
        assert game_ids == {"g1", "g3"}

    def test_list_game_summaries_sorted_descending(self, store):
        """list_game_summaries returns records sorted by created_at descending.

        Validates: Requirements 1.1 (via 10.1)
        """
        store.write_game_summary(_make_game_summary(game_id="g1", created_at="2025-01-10T00:00:00Z"))
        store.write_game_summary(_make_game_summary(game_id="g2", created_at="2025-01-15T00:00:00Z"))
        store.write_game_summary(_make_game_summary(game_id="g3", created_at="2025-01-12T00:00:00Z"))

        results = store.list_game_summaries()
        assert len(results) == 3
        assert results[0].game_id == "g2"
        assert results[1].game_id == "g3"
        assert results[2].game_id == "g1"


# ===========================================================================
# Integration Tests — TurnDetail CRUD
# Requirements: 2.1, 2.4, 2.5
# ===========================================================================

class TestTurnDetailIntegration:
    """Integration tests for TurnDetail write and read operations."""

    def test_write_and_read_turn_detail(self, store):
        """Write a TurnDetail and read it back via get_turn_details.

        Validates: Requirements 2.1
        """
        detail = _make_turn_detail(game_id="game-001", turn_number=1)
        store.write_turn_detail(detail)

        results = store.get_turn_details("game-001")
        assert len(results) == 1

        result = results[0]
        assert result.game_id == detail.game_id
        assert result.turn_number == detail.turn_number
        assert result.harry_actions == detail.harry_actions
        assert result.voldemort_actions == detail.voldemort_actions
        assert abs(result.turn_duration_seconds - detail.turn_duration_seconds) < 1e-6
        assert result.harry_budget_remaining == detail.harry_budget_remaining
        assert result.voldemort_budget_remaining == detail.voldemort_budget_remaining
        assert result.horcruxes_destroyed_this_turn == detail.horcruxes_destroyed_this_turn
        assert result.decoys_deployed_this_turn == detail.decoys_deployed_this_turn
        assert result.timestamp == detail.timestamp
        assert result.ttl == detail.ttl

    def test_turn_detail_composite_key(self, store):
        """Multiple turns for the same game are stored and retrieved correctly.

        Validates: Requirements 2.1
        """
        for turn in range(1, 6):
            detail = _make_turn_detail(game_id="game-001", turn_number=turn)
            store.write_turn_detail(detail)

        results = store.get_turn_details("game-001")
        assert len(results) == 5
        # Verify ascending order by turn_number
        for i, result in enumerate(results):
            assert result.turn_number == i + 1

    def test_turn_detail_ttl_attribute_present(self, store, dynamodb_resource):
        """Verify TTL attribute is stored in the DynamoDB item for TurnDetail.

        Validates: Requirements 2.4
        """
        detail = _make_turn_detail()
        store.write_turn_detail(detail)

        table = dynamodb_resource.Table("Horcrux_GT_TurnDetail")
        response = table.get_item(
            Key={"game_id": detail.game_id, "turn_number": detail.turn_number}
        )
        item = response["Item"]

        assert "ttl" in item
        assert int(item["ttl"]) == detail.ttl

    def test_turn_detail_overwrite_duplicate_key(self, store):
        """Writing a TurnDetail with the same game_id+turn_number overwrites.

        Validates: Requirements 2.5
        """
        detail_v1 = _make_turn_detail(
            game_id="game-001", turn_number=1, turn_duration_seconds=1.0
        )
        detail_v2 = _make_turn_detail(
            game_id="game-001", turn_number=1, turn_duration_seconds=9.9
        )

        store.write_turn_detail(detail_v1)
        store.write_turn_detail(detail_v2)

        results = store.get_turn_details("game-001")
        assert len(results) == 1
        assert abs(results[0].turn_duration_seconds - 9.9) < 1e-6

    def test_get_turn_details_returns_empty_for_unknown_game(self, store):
        """get_turn_details returns empty list for a game_id with no records.

        Validates: Requirements 2.1
        """
        results = store.get_turn_details("nonexistent-game")
        assert results == []

    def test_turn_details_isolated_by_game_id(self, store):
        """Turn details for different games are isolated.

        Validates: Requirements 2.1
        """
        store.write_turn_detail(_make_turn_detail(game_id="game-A", turn_number=1))
        store.write_turn_detail(_make_turn_detail(game_id="game-A", turn_number=2))
        store.write_turn_detail(_make_turn_detail(game_id="game-B", turn_number=1))

        results_a = store.get_turn_details("game-A")
        results_b = store.get_turn_details("game-B")

        assert len(results_a) == 2
        assert len(results_b) == 1


# ===========================================================================
# Integration Tests — InsightRecord CRUD
# Requirements: 3.4, 3.5
# ===========================================================================

class TestInsightRecordIntegration:
    """Integration tests for InsightRecord write and read operations."""

    def test_write_and_read_insight_record(self, store):
        """Write an InsightRecord and read it back via get_insights.

        Validates: Requirements 3.4
        """
        insight = _make_insight_record(
            game_id="game-001",
            insight_type="agent_efficiency",
            payload={"harry_search_efficiency": 0.8, "voldemort_deception_efficiency": 0.6},
        )
        store.write_insight(insight)

        results = store.get_insights("game-001")
        assert "agent_efficiency" in results

        result = results["agent_efficiency"]
        assert result.game_id == insight.game_id
        assert result.insight_type == insight.insight_type
        assert abs(result.payload["harry_search_efficiency"] - 0.8) < 1e-6
        assert abs(result.payload["voldemort_deception_efficiency"] - 0.6) < 1e-6
        assert result.computed_at == insight.computed_at
        assert result.ttl == insight.ttl

    def test_write_all_five_insight_types(self, store):
        """Write all five insight types for a game and read them back.

        Validates: Requirements 3.4
        """
        insight_types = [
            "agent_efficiency",
            "location_heatmap",
            "tool_effectiveness",
            "decision_patterns",
            "game_momentum",
        ]
        for itype in insight_types:
            insight = _make_insight_record(game_id="game-001", insight_type=itype)
            store.write_insight(insight)

        results = store.get_insights("game-001")
        assert len(results) == 5
        assert set(results.keys()) == set(insight_types)

    def test_insight_ttl_attribute_present(self, store, dynamodb_resource):
        """Verify TTL attribute is stored in the DynamoDB item for InsightRecord.

        Validates: Requirements 3.5
        """
        insight = _make_insight_record()
        store.write_insight(insight)

        table = dynamodb_resource.Table("Horcrux_GT_GameInsights")
        response = table.get_item(
            Key={"game_id": insight.game_id, "insight_type": insight.insight_type}
        )
        item = response["Item"]

        assert "ttl" in item
        assert int(item["ttl"]) == insight.ttl

    def test_insight_overwrite_duplicate_key(self, store):
        """Writing an InsightRecord with the same game_id+insight_type overwrites.

        Validates: Requirements 3.4
        """
        insight_v1 = _make_insight_record(
            game_id="game-001",
            insight_type="agent_efficiency",
            payload={"harry_search_efficiency": 0.5},
        )
        insight_v2 = _make_insight_record(
            game_id="game-001",
            insight_type="agent_efficiency",
            payload={"harry_search_efficiency": 0.99},
        )

        store.write_insight(insight_v1)
        store.write_insight(insight_v2)

        results = store.get_insights("game-001")
        assert len(results) == 1
        assert abs(results["agent_efficiency"].payload["harry_search_efficiency"] - 0.99) < 1e-6

    def test_get_insights_returns_empty_for_unknown_game(self, store):
        """get_insights returns empty dict for a game_id with no records.

        Validates: Requirements 3.4
        """
        results = store.get_insights("nonexistent-game")
        assert results == {}

    def test_insights_isolated_by_game_id(self, store):
        """Insights for different games are isolated.

        Validates: Requirements 3.4
        """
        store.write_insight(_make_insight_record(game_id="game-A", insight_type="agent_efficiency"))
        store.write_insight(_make_insight_record(game_id="game-B", insight_type="game_momentum"))

        results_a = store.get_insights("game-A")
        results_b = store.get_insights("game-B")

        assert len(results_a) == 1
        assert "agent_efficiency" in results_a
        assert len(results_b) == 1
        assert "game_momentum" in results_b


# ===========================================================================
# Property 9: Game summary list is sorted by created_at descending
# Feature: game-analytics-dashboard, Property 9: Game summary list is sorted by created_at descending
# ===========================================================================


class TestGameSummaryListOrdering:
    """Property 9: Game summary list is sorted by created_at descending.

    **Validates: Requirements 10.1**
    """

    @settings(max_examples=10, deadline=None)
    @given(summaries=st.lists(_game_summary_strategy(), min_size=0, max_size=50))
    def test_list_game_summaries_sorted_descending(self, summaries: list[GameSummary]):
        """For any set of GameSummary records returned by list_game_summaries(),
        the records SHALL be ordered such that each record's created_at timestamp
        is greater than or equal to the next record's created_at timestamp.

        **Validates: Requirements 10.1**
        """
        # Feature: game-analytics-dashboard, Property 9: Game summary list is sorted by created_at descending
        with mock_aws():
            dynamodb = boto3.resource("dynamodb", region_name="us-east-1")
            _create_summary_table(dynamodb)

            store = AnalyticsStore(
                summary_table_name="Horcrux_GT_GameSummary",
                turn_detail_table_name="Horcrux_GT_TurnDetail",
                insights_table_name="Horcrux_GT_GameInsights",
                dynamodb_resource=dynamodb,
            )

            for summary in summaries:
                store.write_game_summary(summary)

            result = store.list_game_summaries()

            for i in range(len(result) - 1):
                current_ts = result[i].created_at
                next_ts = result[i + 1].created_at
                assert current_ts >= next_ts, (
                    f"Game summaries not sorted descending at index {i}: "
                    f"{current_ts} < {next_ts}"
                )

    @settings(max_examples=10, deadline=None)
    @given(summaries=st.lists(_game_summary_strategy(), min_size=0, max_size=150))
    def test_list_game_summaries_max_100_items(self, summaries: list[GameSummary]):
        """For any set of GameSummary records, list_game_summaries() SHALL
        contain at most 100 items.

        **Validates: Requirements 10.1**
        """
        # Feature: game-analytics-dashboard, Property 9: Game summary list is sorted by created_at descending
        with mock_aws():
            dynamodb = boto3.resource("dynamodb", region_name="us-east-1")
            _create_summary_table(dynamodb)

            store = AnalyticsStore(
                summary_table_name="Horcrux_GT_GameSummary",
                turn_detail_table_name="Horcrux_GT_TurnDetail",
                insights_table_name="Horcrux_GT_GameInsights",
                dynamodb_resource=dynamodb,
            )

            for summary in summaries:
                store.write_game_summary(summary)

            result = store.list_game_summaries()

            assert len(result) <= 100, (
                f"list_game_summaries() returned {len(result)} items, "
                f"expected at most 100"
            )
