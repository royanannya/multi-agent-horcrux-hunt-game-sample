"""Analytics data models with DynamoDB serialization/deserialization.

Defines GameSummary, TurnDetail, and InsightRecord dataclasses with
to_dynamo_item() and from_dynamo_item() class methods for each model.

Serialization rules:
- Python sets → sorted lists
- Float values → DynamoDB Number type with precision up to 6 decimal places
- None values → omitted attributes (not stored as DynamoDB NULL)
- TTL = reference timestamp + 2,592,000 seconds (30 days)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

# 30 days in seconds
TTL_SECONDS = 2_592_000

VALID_INSIGHT_TYPES = frozenset([
    "agent_efficiency",
    "location_heatmap",
    "tool_effectiveness",
    "decision_patterns",
    "game_momentum",
])


def _compute_ttl(iso_timestamp: str) -> int:
    """Compute TTL as Unix epoch seconds = reference timestamp + 30 days."""
    dt = datetime.fromisoformat(iso_timestamp.replace("Z", "+00:00"))
    epoch_seconds = int(dt.timestamp())
    return epoch_seconds + TTL_SECONDS


def _serialize_value(value: Any) -> Any:
    """Serialize a Python value to a DynamoDB-compatible value.

    Rules:
    - None → skip (caller must omit the attribute)
    - set → sorted list
    - float → Decimal with up to 6 decimal places
    - int → Decimal (DynamoDB Number)
    - dict → recursively serialize (omitting None values)
    - list → recursively serialize each element
    - str → str
    """
    if value is None:
        return None
    if isinstance(value, set):
        return sorted(_serialize_value(v) for v in value)
    if isinstance(value, float):
        # Round to 6 decimal places
        quantized = Decimal(str(value)).quantize(
            Decimal("0.000001"), rounding=ROUND_HALF_UP
        )
        return quantized
    if isinstance(value, int):
        return value
    if isinstance(value, dict):
        result = {}
        for k, v in value.items():
            serialized = _serialize_value(v)
            if serialized is None:
                continue
            result[k] = serialized
        return result
    if isinstance(value, list):
        return [_serialize_value(item) for item in value]
    if isinstance(value, str):
        return value
    if isinstance(value, Decimal):
        return value
    # Fallback: return as-is
    return value


def _deserialize_value(value: Any) -> Any:
    """Deserialize a DynamoDB value back to Python types.

    - Decimal → int if integer value, else float
    - dict → recursively deserialize
    - list → recursively deserialize each element
    """
    if isinstance(value, Decimal):
        if value == value.to_integral_value():
            return int(value)
        return float(value)
    if isinstance(value, dict):
        return {k: _deserialize_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_deserialize_value(item) for item in value]
    return value


def _require_attr(item: dict, attr: str, game_id: str) -> Any:
    """Get a required attribute from a DynamoDB item, raising ValueError if missing."""
    if attr not in item:
        raise ValueError(
            f"Missing required attribute '{attr}' in record with game_id='{game_id}'"
        )
    return item[attr]


@dataclass
class GameSummary:
    """Per-game summary record stored in Horcrux_GT_GameSummary table."""

    game_id: str
    winner: str
    total_turns: int
    horcruxes_destroyed: int
    decoys_deployed: int
    total_game_duration_seconds: float
    harry_tools_used: list[str]
    voldemort_tools_used: list[str]
    created_at: str
    game_config: dict
    ttl: int

    def to_dynamo_item(self) -> dict:
        """Serialize this GameSummary to a DynamoDB item dict."""
        item = {}
        item["game_id"] = _serialize_value(self.game_id)
        item["winner"] = _serialize_value(self.winner)
        item["total_turns"] = _serialize_value(self.total_turns)
        item["horcruxes_destroyed"] = _serialize_value(self.horcruxes_destroyed)
        item["decoys_deployed"] = _serialize_value(self.decoys_deployed)
        item["total_game_duration_seconds"] = _serialize_value(
            self.total_game_duration_seconds
        )
        item["harry_tools_used"] = _serialize_value(self.harry_tools_used)
        item["voldemort_tools_used"] = _serialize_value(self.voldemort_tools_used)
        item["created_at"] = _serialize_value(self.created_at)

        serialized_config = _serialize_value(self.game_config)
        if serialized_config is not None:
            item["game_config"] = serialized_config

        item["ttl"] = _serialize_value(self.ttl)
        return item

    @classmethod
    def from_dynamo_item(cls, item: dict) -> GameSummary:
        """Deserialize a DynamoDB item dict into a GameSummary.

        Raises ValueError if required attributes are missing.
        Ignores unrecognized attributes.
        """
        game_id = _deserialize_value(_require_attr(item, "game_id", item.get("game_id", "unknown")))
        winner = _deserialize_value(_require_attr(item, "winner", game_id))
        total_turns = _deserialize_value(_require_attr(item, "total_turns", game_id))
        horcruxes_destroyed = _deserialize_value(
            _require_attr(item, "horcruxes_destroyed", game_id)
        )
        decoys_deployed = _deserialize_value(
            _require_attr(item, "decoys_deployed", game_id)
        )
        total_game_duration_seconds = _deserialize_value(
            _require_attr(item, "total_game_duration_seconds", game_id)
        )
        harry_tools_used = _deserialize_value(
            _require_attr(item, "harry_tools_used", game_id)
        )
        voldemort_tools_used = _deserialize_value(
            _require_attr(item, "voldemort_tools_used", game_id)
        )
        created_at = _deserialize_value(_require_attr(item, "created_at", game_id))
        game_config = _deserialize_value(_require_attr(item, "game_config", game_id))
        ttl = _deserialize_value(_require_attr(item, "ttl", game_id))

        return cls(
            game_id=game_id,
            winner=winner,
            total_turns=int(total_turns),
            horcruxes_destroyed=int(horcruxes_destroyed),
            decoys_deployed=int(decoys_deployed),
            total_game_duration_seconds=float(total_game_duration_seconds),
            harry_tools_used=harry_tools_used,
            voldemort_tools_used=voldemort_tools_used,
            created_at=created_at,
            game_config=game_config,
            ttl=int(ttl),
        )


@dataclass
class TurnDetail:
    """Per-turn action record stored in Horcrux_GT_TurnDetail table."""

    game_id: str
    turn_number: int
    harry_actions: list[dict]
    voldemort_actions: list[dict]
    turn_duration_seconds: float
    harry_budget_remaining: int
    voldemort_budget_remaining: int
    horcruxes_destroyed_this_turn: int
    decoys_deployed_this_turn: int
    timestamp: str
    ttl: int

    def to_dynamo_item(self) -> dict:
        """Serialize this TurnDetail to a DynamoDB item dict."""
        item = {}
        item["game_id"] = _serialize_value(self.game_id)
        item["turn_number"] = _serialize_value(self.turn_number)
        item["harry_actions"] = _serialize_value(self.harry_actions)
        item["voldemort_actions"] = _serialize_value(self.voldemort_actions)
        item["turn_duration_seconds"] = _serialize_value(self.turn_duration_seconds)
        item["harry_budget_remaining"] = _serialize_value(self.harry_budget_remaining)
        item["voldemort_budget_remaining"] = _serialize_value(
            self.voldemort_budget_remaining
        )
        item["horcruxes_destroyed_this_turn"] = _serialize_value(
            self.horcruxes_destroyed_this_turn
        )
        item["decoys_deployed_this_turn"] = _serialize_value(
            self.decoys_deployed_this_turn
        )
        item["timestamp"] = _serialize_value(self.timestamp)
        item["ttl"] = _serialize_value(self.ttl)
        return item

    @classmethod
    def from_dynamo_item(cls, item: dict) -> TurnDetail:
        """Deserialize a DynamoDB item dict into a TurnDetail.

        Raises ValueError if required attributes are missing.
        Ignores unrecognized attributes.
        """
        game_id = _deserialize_value(_require_attr(item, "game_id", item.get("game_id", "unknown")))
        turn_number = _deserialize_value(_require_attr(item, "turn_number", game_id))
        harry_actions = _deserialize_value(
            _require_attr(item, "harry_actions", game_id)
        )
        voldemort_actions = _deserialize_value(
            _require_attr(item, "voldemort_actions", game_id)
        )
        turn_duration_seconds = _deserialize_value(
            _require_attr(item, "turn_duration_seconds", game_id)
        )
        harry_budget_remaining = _deserialize_value(
            _require_attr(item, "harry_budget_remaining", game_id)
        )
        voldemort_budget_remaining = _deserialize_value(
            _require_attr(item, "voldemort_budget_remaining", game_id)
        )
        horcruxes_destroyed_this_turn = _deserialize_value(
            _require_attr(item, "horcruxes_destroyed_this_turn", game_id)
        )
        decoys_deployed_this_turn = _deserialize_value(
            _require_attr(item, "decoys_deployed_this_turn", game_id)
        )
        timestamp = _deserialize_value(_require_attr(item, "timestamp", game_id))
        ttl = _deserialize_value(_require_attr(item, "ttl", game_id))

        return cls(
            game_id=game_id,
            turn_number=int(turn_number),
            harry_actions=harry_actions,
            voldemort_actions=voldemort_actions,
            turn_duration_seconds=float(turn_duration_seconds),
            harry_budget_remaining=int(harry_budget_remaining),
            voldemort_budget_remaining=int(voldemort_budget_remaining),
            horcruxes_destroyed_this_turn=int(horcruxes_destroyed_this_turn),
            decoys_deployed_this_turn=int(decoys_deployed_this_turn),
            timestamp=timestamp,
            ttl=int(ttl),
        )


@dataclass
class InsightRecord:
    """Derived insight record stored in Horcrux_GT_GameInsights table."""

    game_id: str
    insight_type: str
    payload: dict
    computed_at: str
    ttl: int

    def __post_init__(self) -> None:
        """Validate insight_type on creation."""
        if self.insight_type not in VALID_INSIGHT_TYPES:
            raise ValueError(
                f"Invalid insight_type '{self.insight_type}'. "
                f"Must be one of: {', '.join(sorted(VALID_INSIGHT_TYPES))}"
            )

    def to_dynamo_item(self) -> dict:
        """Serialize this InsightRecord to a DynamoDB item dict."""
        item = {}
        item["game_id"] = _serialize_value(self.game_id)
        item["insight_type"] = _serialize_value(self.insight_type)
        item["payload"] = _serialize_value(self.payload)
        item["computed_at"] = _serialize_value(self.computed_at)
        item["ttl"] = _serialize_value(self.ttl)
        return item

    @classmethod
    def from_dynamo_item(cls, item: dict) -> InsightRecord:
        """Deserialize a DynamoDB item dict into an InsightRecord.

        Raises ValueError if required attributes are missing or insight_type is invalid.
        Ignores unrecognized attributes.
        """
        game_id = _deserialize_value(_require_attr(item, "game_id", item.get("game_id", "unknown")))
        insight_type = _deserialize_value(
            _require_attr(item, "insight_type", game_id)
        )
        payload = _deserialize_value(_require_attr(item, "payload", game_id))
        computed_at = _deserialize_value(_require_attr(item, "computed_at", game_id))
        ttl = _deserialize_value(_require_attr(item, "ttl", game_id))

        return cls(
            game_id=game_id,
            insight_type=insight_type,
            payload=payload,
            computed_at=computed_at,
            ttl=int(ttl),
        )
