"""Core data models and enums for Horcrux Hunt.

This module is the single source of truth for all data types used across the project.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class Signal(Enum):
    """Observation returned to Harry after a search action."""
    POSITIVE = "positive"
    NEGATIVE = "negative"
    DECOY_DETECTED = "decoy_detected"
    DESTROYED = "destroyed"
    AUTO_CLEARED = "auto_cleared"


class HarryActionType(Enum):
    """Action types available to the Harry agent."""
    SEARCH = "search"
    DESTROY = "destroy"
    DUMBLEDORE = "dumbledore"
    HERMIONE = "hermione"
    RON = "ron"
    NEVILLE = "neville"


class VoldemortActionType(Enum):
    """Action types available to the Voldemort agent."""
    RELOCATE = "relocate"
    PROTECT = "protect"
    DEPLOY_DECOY = "deploy_decoy"
    SNAPE = "snape"
    BELLATRIX = "bellatrix"
    DRACO = "draco"
    LUCIUS = "lucius"


@dataclass
class GameConfig:
    """Configurable parameters for a game session."""
    num_locations: int = 15
    num_horcruxes: int = 7
    max_horcruxes_per_location: int = 2
    max_turns: int = 60
    max_decoys: int = 2
    max_total_decoys: int = 8
    max_cursed_locations: int = 2
    harry_action_budget: int = 2
    voldemort_action_budget_even: int = 2
    voldemort_action_budget_odd: int = 1
    decoy_detection_probability: float = 0.4
    max_total_relocations: int = 4
    agent_timeout_seconds: int = 30
    exploration_factor: float = 0.1
    dynamo_table_name: str = "horcrux-hunt-game-state"
    ttl_days: int = 30


@dataclass
class Location:
    """A named node on the game board."""
    name: str
    searched: bool = False
    destroyed_marker: bool = False


@dataclass
class CurseInfo:
    """Tracks a Bellatrix curse on a location."""
    placed_on_turn: int
    expires_on_turn: int  # placed_on_turn + 3


@dataclass
class ActionRecord:
    """Record of a single agent action within a turn."""
    agent: str  # "harry" or "voldemort"
    action_type: str  # "search", "destroy", "relocate", "protect", "deploy_decoy", "tool"
    tool_name: Optional[str] = None
    target_location: Optional[str] = None
    target_locations: Optional[list[str]] = None
    outcome: str = ""
    details: Optional[str] = None


@dataclass
class TurnRecord:
    """Record of all actions in a single turn."""
    turn_number: int
    harry_actions: list[ActionRecord] = field(default_factory=list)
    voldemort_actions: list[ActionRecord] = field(default_factory=list)
    turn_duration: float = 0.0  # wall-clock seconds for this turn


@dataclass
class GameResult:
    """Final result of a completed game session."""
    winner: str  # "harry" or "voldemort"
    total_turns: int
    horcruxes_destroyed: int
    decoys_deployed: int
    summary: str


@dataclass
class GameState:
    """Complete state of a game session.

    This is the authoritative representation persisted to DynamoDB and passed
    between the Game Engine and agents each turn.
    """
    session_id: str
    config: GameConfig
    locations: list[Location]
    adjacency: dict[str, list[str]]
    horcrux_placements: dict[str, list[str]]
    destroyed_horcruxes: list[str]
    decoy_placements: dict[str, int]
    cursed_locations: dict[str, CurseInfo]
    protected_locations: set[str]
    belief_map: dict[str, float]
    turn_number: int
    max_turns: int
    turn_history: list[TurnRecord]
    harry_cooldowns: dict[str, int]
    voldemort_cooldowns: dict[str, int]
    voldemort_tool_usage: dict[str, int]
    total_decoys_deployed: int
    total_relocations: int
    harry_tools_used: set[str]
    relocated_horcruxes: set[str]
    harry_action_budget_remaining: int
    voldemort_action_budget_remaining: int
    game_result: Optional[GameResult]
    created_at: str  # ISO 8601 timestamp
    updated_at: str  # ISO 8601 timestamp
    ttl: int  # DynamoDB TTL epoch seconds

    # ------------------------------------------------------------------
    # Serialization helpers
    # ------------------------------------------------------------------

    def to_json(self) -> str:
        """Serialize the entire GameState to a JSON string.

        Sets are converted to sorted lists, enums to their ``.value``,
        and nested dataclasses to plain dicts so the output is valid JSON.
        """
        return json.dumps(self._to_dict(), ensure_ascii=False)

    # ------------------------------------------------------------------
    # Deserialization helpers
    # ------------------------------------------------------------------

    @classmethod
    def from_json(cls, json_str: str) -> "GameState":
        """Deserialize a JSON string back into a GameState instance.

        Raises ``ValueError`` with a descriptive message on malformed input.
        """
        try:
            data = json.loads(json_str)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON: {exc}") from exc

        if not isinstance(data, dict):
            raise ValueError(
                f"Expected a JSON object at top level, got {type(data).__name__}"
            )

        try:
            return cls._from_dict(data)
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Invalid GameState structure: {exc}") from exc

    # ------------------------------------------------------------------
    # Internal conversion helpers
    # ------------------------------------------------------------------

    def _to_dict(self) -> dict:
        """Convert GameState to a plain dict suitable for ``json.dumps``."""
        return {
            "session_id": self.session_id,
            "config": _config_to_dict(self.config),
            "locations": [_location_to_dict(loc) for loc in self.locations],
            "adjacency": self.adjacency,
            "horcrux_placements": self.horcrux_placements,
            "destroyed_horcruxes": self.destroyed_horcruxes,
            "decoy_placements": self.decoy_placements,
            "cursed_locations": {
                k: _curse_info_to_dict(v) for k, v in self.cursed_locations.items()
            },
            "protected_locations": sorted(self.protected_locations),
            "belief_map": self.belief_map,
            "turn_number": self.turn_number,
            "max_turns": self.max_turns,
            "turn_history": [_turn_record_to_dict(tr) for tr in self.turn_history],
            "harry_cooldowns": self.harry_cooldowns,
            "voldemort_cooldowns": self.voldemort_cooldowns,
            "voldemort_tool_usage": self.voldemort_tool_usage,
            "total_decoys_deployed": self.total_decoys_deployed,
            "total_relocations": self.total_relocations,
            "harry_tools_used": sorted(self.harry_tools_used),
            "relocated_horcruxes": sorted(self.relocated_horcruxes),
            "harry_action_budget_remaining": self.harry_action_budget_remaining,
            "voldemort_action_budget_remaining": self.voldemort_action_budget_remaining,
            "game_result": _game_result_to_dict(self.game_result),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "ttl": self.ttl,
        }

    @classmethod
    def _from_dict(cls, d: dict) -> "GameState":
        """Reconstruct a GameState from a plain dict."""
        return cls(
            session_id=d["session_id"],
            config=_config_from_dict(d["config"]),
            locations=[_location_from_dict(loc) for loc in d["locations"]],
            adjacency=d["adjacency"],
            horcrux_placements=d["horcrux_placements"],
            destroyed_horcruxes=d["destroyed_horcruxes"],
            decoy_placements=d["decoy_placements"],
            cursed_locations={
                k: _curse_info_from_dict(v) for k, v in d["cursed_locations"].items()
            },
            protected_locations=set(d["protected_locations"]),
            belief_map=d["belief_map"],
            turn_number=d["turn_number"],
            max_turns=d["max_turns"],
            turn_history=[_turn_record_from_dict(tr) for tr in d["turn_history"]],
            harry_cooldowns=d["harry_cooldowns"],
            voldemort_cooldowns=d["voldemort_cooldowns"],
            voldemort_tool_usage=d.get("voldemort_tool_usage", {}),
            total_decoys_deployed=d.get("total_decoys_deployed", 0),
            total_relocations=d.get("total_relocations", 0),
            harry_tools_used=set(d.get("harry_tools_used", [])),
            relocated_horcruxes=set(d.get("relocated_horcruxes", [])),
            harry_action_budget_remaining=d["harry_action_budget_remaining"],
            voldemort_action_budget_remaining=d["voldemort_action_budget_remaining"],
            game_result=_game_result_from_dict(d["game_result"]),
            created_at=d["created_at"],
            updated_at=d["updated_at"],
            ttl=d["ttl"],
        )


# ======================================================================
# Private serialization / deserialization helpers for nested dataclasses
# ======================================================================

def _config_to_dict(cfg: GameConfig) -> dict:
    return {
        "num_locations": cfg.num_locations,
        "num_horcruxes": cfg.num_horcruxes,
        "max_horcruxes_per_location": cfg.max_horcruxes_per_location,
        "max_turns": cfg.max_turns,
        "max_decoys": cfg.max_decoys,
        "max_total_decoys": cfg.max_total_decoys,
        "max_cursed_locations": cfg.max_cursed_locations,
        "harry_action_budget": cfg.harry_action_budget,
        "voldemort_action_budget_even": cfg.voldemort_action_budget_even,
        "voldemort_action_budget_odd": cfg.voldemort_action_budget_odd,
        "decoy_detection_probability": cfg.decoy_detection_probability,
        "max_total_relocations": cfg.max_total_relocations,
        "agent_timeout_seconds": cfg.agent_timeout_seconds,
        "exploration_factor": cfg.exploration_factor,
        "dynamo_table_name": cfg.dynamo_table_name,
        "ttl_days": cfg.ttl_days,
    }


def _config_from_dict(d: dict) -> GameConfig:
    return GameConfig(
        num_locations=d["num_locations"],
        num_horcruxes=d["num_horcruxes"],
        max_horcruxes_per_location=d["max_horcruxes_per_location"],
        max_turns=d["max_turns"],
        max_decoys=d["max_decoys"],
        max_total_decoys=d.get("max_total_decoys", 10),
        max_cursed_locations=d["max_cursed_locations"],
        harry_action_budget=d["harry_action_budget"],
        voldemort_action_budget_even=d.get("voldemort_action_budget_even", 2),
        voldemort_action_budget_odd=d.get("voldemort_action_budget_odd", 1),
        decoy_detection_probability=d.get("decoy_detection_probability", 0.4),
        max_total_relocations=d.get("max_total_relocations", 4),
        agent_timeout_seconds=d["agent_timeout_seconds"],
        exploration_factor=d["exploration_factor"],
        dynamo_table_name=d["dynamo_table_name"],
        ttl_days=d["ttl_days"],
    )


def _location_to_dict(loc: Location) -> dict:
    return {
        "name": loc.name,
        "searched": loc.searched,
        "destroyed_marker": loc.destroyed_marker,
    }


def _location_from_dict(d: dict) -> Location:
    return Location(
        name=d["name"],
        searched=d.get("searched", False),
        destroyed_marker=d.get("destroyed_marker", False),
    )


def _curse_info_to_dict(ci: CurseInfo) -> dict:
    return {
        "placed_on_turn": ci.placed_on_turn,
        "expires_on_turn": ci.expires_on_turn,
    }


def _curse_info_from_dict(d: dict) -> CurseInfo:
    return CurseInfo(
        placed_on_turn=d["placed_on_turn"],
        expires_on_turn=d["expires_on_turn"],
    )


def _action_record_to_dict(ar: ActionRecord) -> dict:
    return {
        "agent": ar.agent,
        "action_type": ar.action_type,
        "tool_name": ar.tool_name,
        "target_location": ar.target_location,
        "target_locations": ar.target_locations,
        "outcome": ar.outcome,
        "details": ar.details,
    }


def _action_record_from_dict(d: dict) -> ActionRecord:
    return ActionRecord(
        agent=d["agent"],
        action_type=d["action_type"],
        tool_name=d.get("tool_name"),
        target_location=d.get("target_location"),
        target_locations=d.get("target_locations"),
        outcome=d.get("outcome", ""),
        details=d.get("details"),
    )


def _turn_record_to_dict(tr: TurnRecord) -> dict:
    return {
        "turn_number": tr.turn_number,
        "harry_actions": [_action_record_to_dict(a) for a in tr.harry_actions],
        "voldemort_actions": [_action_record_to_dict(a) for a in tr.voldemort_actions],
        "turn_duration": round(tr.turn_duration, 3),
    }


def _turn_record_from_dict(d: dict) -> TurnRecord:
    return TurnRecord(
        turn_number=d["turn_number"],
        harry_actions=[_action_record_from_dict(a) for a in d.get("harry_actions", [])],
        voldemort_actions=[_action_record_from_dict(a) for a in d.get("voldemort_actions", [])],
        turn_duration=d.get("turn_duration", 0.0),
    )


def _game_result_to_dict(gr: Optional[GameResult]) -> Optional[dict]:
    if gr is None:
        return None
    return {
        "winner": gr.winner,
        "total_turns": gr.total_turns,
        "horcruxes_destroyed": gr.horcruxes_destroyed,
        "decoys_deployed": gr.decoys_deployed,
        "summary": gr.summary,
    }


def _game_result_from_dict(d: Optional[dict]) -> Optional[GameResult]:
    if d is None:
        return None
    return GameResult(
        winner=d["winner"],
        total_turns=d["total_turns"],
        horcruxes_destroyed=d["horcruxes_destroyed"],
        decoys_deployed=d["decoys_deployed"],
        summary=d["summary"],
    )
