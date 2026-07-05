"""Tests for the DynamoDB StateStore persistence layer."""

from __future__ import annotations

import json
import time
from unittest.mock import MagicMock, patch

import boto3
import pytest
from moto import mock_aws

from game_engine.models import (
    CurseInfo,
    GameConfig,
    GameResult,
    GameState,
    Location,
)
from persistence.state_store import StateStore, StateStoreError


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

TABLE_NAME = "test-horcrux-hunt"


def _create_table(dynamodb_resource):
    """Create the DynamoDB table used by StateStore."""
    dynamodb_resource.create_table(
        TableName=TABLE_NAME,
        KeySchema=[{"AttributeName": "session_id", "KeyType": "HASH"}],
        AttributeDefinitions=[
            {"AttributeName": "session_id", "AttributeType": "S"}
        ],
        BillingMode="PAY_PER_REQUEST",
    )


def _sample_state(session_id: str = "sess-001") -> GameState:
    """Build a minimal but complete GameState for testing."""
    locations = [Location(name=f"loc_{i}") for i in range(12)]
    adjacency = {loc.name: [] for loc in locations}
    belief_map = {loc.name: 1.0 / len(locations) for loc in locations}

    return GameState(
        session_id=session_id,
        config=GameConfig(num_locations=12),
        locations=locations,
        adjacency=adjacency,
        horcrux_placements={"loc_0": ["h1", "h2"], "loc_3": ["h3"]},
        destroyed_horcruxes=["h4"],
        decoy_placements={"loc_5": 1},
        cursed_locations={"loc_7": CurseInfo(placed_on_turn=2, expires_on_turn=5)},
        protected_locations={"loc_1"},
        belief_map=belief_map,
        turn_number=3,
        max_turns=50,
        turn_history=[],
        harry_cooldowns={"dumbledore": 2},
        voldemort_cooldowns={"snape": 0},
        voldemort_tool_usage={},
        total_decoys_deployed=0,
        harry_tools_used=set(),
        relocated_horcruxes=set(),
        harry_action_budget_remaining=1,
        voldemort_action_budget_remaining=2,
        game_result=None,
        created_at="2025-01-01T00:00:00+00:00",
        updated_at="2025-01-01T00:00:00+00:00",
        ttl=0,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@mock_aws
class TestStateStoreSaveAndLoad:
    """Round-trip save/load tests using moto-mocked DynamoDB."""

    def _make_store(self):
        resource = boto3.resource("dynamodb", region_name="us-east-1")
        _create_table(resource)
        return StateStore(TABLE_NAME, ttl_days=30, dynamodb_resource=resource)

    def test_save_and_load_round_trip(self):
        store = self._make_store()
        state = _sample_state()

        store.save_state(state.session_id, state)
        loaded = store.load_state(state.session_id)

        assert loaded.session_id == state.session_id
        assert loaded.turn_number == state.turn_number
        assert loaded.horcrux_placements == state.horcrux_placements
        assert loaded.destroyed_horcruxes == state.destroyed_horcruxes
        assert loaded.decoy_placements == state.decoy_placements
        assert loaded.protected_locations == state.protected_locations
        assert loaded.belief_map == state.belief_map
        assert loaded.config.num_locations == state.config.num_locations

    def test_save_stores_top_level_attributes(self):
        store = self._make_store()
        state = _sample_state()

        store.save_state(state.session_id, state)

        # Read the raw DynamoDB item to verify top-level attributes.
        table = store._table
        raw = table.get_item(Key={"session_id": state.session_id})["Item"]

        assert raw["status"] == "active"
        assert "winner" not in raw  # No winner yet
        assert raw["created_at"] == state.created_at
        assert "updated_at" in raw
        # DynamoDB returns numbers as Decimal, so check it's numeric.
        assert int(raw["ttl"]) > 0

    def test_save_completed_game_stores_winner(self):
        store = self._make_store()
        state = _sample_state()
        state.game_result = GameResult(
            winner="harry",
            total_turns=25,
            horcruxes_destroyed=7,
            decoys_deployed=3,
            summary="Harry wins!",
        )

        store.save_state(state.session_id, state)

        raw = store._table.get_item(Key={"session_id": state.session_id})["Item"]
        assert raw["status"] == "completed"
        assert raw["winner"] == "harry"

    def test_ttl_is_approximately_30_days_from_now(self):
        store = self._make_store()
        state = _sample_state()

        before = int(time.time())
        store.save_state(state.session_id, state)
        after = int(time.time())

        raw = store._table.get_item(Key={"session_id": state.session_id})["Item"]
        ttl_value = int(raw["ttl"])

        thirty_days = 30 * 86_400
        assert before + thirty_days <= ttl_value <= after + thirty_days + 1

    def test_load_nonexistent_session_raises(self):
        store = self._make_store()

        with pytest.raises(StateStoreError, match="No game state found"):
            store.load_state("does-not-exist")

    def test_delete_state(self):
        store = self._make_store()
        state = _sample_state()

        store.save_state(state.session_id, state)
        store.delete_state(state.session_id)

        with pytest.raises(StateStoreError, match="No game state found"):
            store.load_state(state.session_id)

    def test_save_overwrites_existing(self):
        store = self._make_store()
        state = _sample_state()

        store.save_state(state.session_id, state)

        state.turn_number = 10
        store.save_state(state.session_id, state)

        loaded = store.load_state(state.session_id)
        assert loaded.turn_number == 10


class TestStateStoreRetryLogic:
    """Test retry and error handling without a real DynamoDB."""

    def test_save_retries_on_client_error(self):
        """save_state should retry up to 3 times on ClientError."""
        mock_table = MagicMock()
        error_response = {"Error": {"Code": "InternalServerError", "Message": "oops"}}
        mock_table.put_item.side_effect = [
            boto3.client("dynamodb").exceptions.ClientError  # won't actually be used
        ]
        # Use a real ClientError instance
        from botocore.exceptions import ClientError

        mock_table.put_item.side_effect = [
            ClientError(error_response, "PutItem"),
            ClientError(error_response, "PutItem"),
            None,  # Third attempt succeeds
        ]

        store = StateStore.__new__(StateStore)
        store._ttl_days = 30
        store._table = mock_table

        state = _sample_state()

        with patch("persistence.state_store.time.sleep"):
            store.save_state(state.session_id, state)

        assert mock_table.put_item.call_count == 3

    def test_save_raises_after_max_retries(self):
        """save_state should raise StateStoreError after 3 failed attempts."""
        from botocore.exceptions import ClientError

        mock_table = MagicMock()
        error_response = {"Error": {"Code": "InternalServerError", "Message": "oops"}}
        mock_table.put_item.side_effect = ClientError(error_response, "PutItem")

        store = StateStore.__new__(StateStore)
        store._ttl_days = 30
        store._table = mock_table

        state = _sample_state()

        with patch("persistence.state_store.time.sleep"):
            with pytest.raises(StateStoreError, match="after 3 attempts"):
                store.save_state(state.session_id, state)

        assert mock_table.put_item.call_count == 3

    def test_load_raises_on_client_error(self):
        """load_state should raise StateStoreError on DynamoDB read failure."""
        from botocore.exceptions import ClientError

        mock_table = MagicMock()
        error_response = {"Error": {"Code": "InternalServerError", "Message": "oops"}}
        mock_table.get_item.side_effect = ClientError(error_response, "GetItem")

        store = StateStore.__new__(StateStore)
        store._ttl_days = 30
        store._table = mock_table

        with pytest.raises(StateStoreError, match="Failed to read state"):
            store.load_state("sess-001")

    def test_delete_raises_on_client_error(self):
        """delete_state should raise StateStoreError on DynamoDB failure."""
        from botocore.exceptions import ClientError

        mock_table = MagicMock()
        error_response = {"Error": {"Code": "InternalServerError", "Message": "oops"}}
        mock_table.delete_item.side_effect = ClientError(error_response, "DeleteItem")

        store = StateStore.__new__(StateStore)
        store._ttl_days = 30
        store._table = mock_table

        with pytest.raises(StateStoreError, match="Failed to delete state"):
            store.delete_state("sess-001")
