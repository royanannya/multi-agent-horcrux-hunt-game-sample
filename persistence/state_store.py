"""DynamoDB persistence layer for Horcrux Hunt game state.

Implements the StateStoreProtocol expected by the Game Engine, providing
save, load, and delete operations with retry logic and TTL management.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Any

import boto3
from botocore.exceptions import ClientError

from game_engine.models import GameState

logger = logging.getLogger(__name__)

_SECONDS_PER_DAY = 86_400
_MAX_RETRIES = 3
_BASE_BACKOFF_SECONDS = 0.5


class StateStoreError(Exception):
    """Raised when a persistence operation fails after all retries."""


class StateStore:
    """DynamoDB persistence layer for game state.

    Each game session is stored as a single item keyed by ``session_id``.
    The full ``GameState`` is serialized to JSON and stored in the
    ``game_state`` attribute.  Top-level attributes (``status``, ``winner``,
    ``created_at``, ``updated_at``, ``ttl``) are stored alongside for
    querying and DynamoDB TTL expiration.

    Parameters
    ----------
    table_name:
        Name of the DynamoDB table.
    ttl_days:
        Number of days before a record expires via DynamoDB TTL.
    dynamodb_resource:
        Optional pre-configured ``boto3.resource('dynamodb')`` instance.
        When *None* a default resource is created.  Passing an explicit
        resource is useful for testing (e.g. with *moto*).
    """

    def __init__(
        self,
        table_name: str,
        ttl_days: int = 30,
        dynamodb_resource: Any = None,
    ) -> None:
        self._ttl_days = ttl_days
        resource = dynamodb_resource or boto3.resource("dynamodb")
        self._table = resource.Table(table_name)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def save_state(self, session_id: str, state: GameState) -> None:
        """Serialize *state* to JSON and write it to DynamoDB.

        The write is retried up to 3 times with exponential back-off on
        transient failures.  ``status``, ``winner``, ``created_at``,
        ``updated_at``, and ``ttl`` are stored as top-level DynamoDB
        attributes for filtering and TTL expiration.

        Raises
        ------
        StateStoreError
            If all retry attempts are exhausted.
        """
        now_iso = datetime.now(timezone.utc).isoformat()
        ttl_epoch = int(time.time()) + (self._ttl_days * _SECONDS_PER_DAY)

        # Derive top-level status fields from the game state.
        status = "completed" if state.game_result is not None else "active"
        winner = state.game_result.winner if state.game_result else None

        item: dict[str, Any] = {
            "session_id": session_id,
            "game_state": state.to_json(),
            "status": status,
            "created_at": state.created_at,
            "updated_at": state.updated_at or now_iso,
            "ttl": ttl_epoch,
        }
        if winner is not None:
            item["winner"] = winner

        last_error: Exception | None = None
        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                self._table.put_item(Item=item)
                logger.debug(
                    "Saved state for session %s (attempt %d)", session_id, attempt
                )
                return
            except ClientError as exc:
                last_error = exc
                logger.warning(
                    "DynamoDB put_item failed for session %s (attempt %d/%d): %s",
                    session_id,
                    attempt,
                    _MAX_RETRIES,
                    exc,
                )
                if attempt < _MAX_RETRIES:
                    backoff = _BASE_BACKOFF_SECONDS * (2 ** (attempt - 1))
                    time.sleep(backoff)

        raise StateStoreError(
            f"Failed to save state for session {session_id} after "
            f"{_MAX_RETRIES} attempts: {last_error}"
        )

    def load_state(self, session_id: str) -> GameState:
        """Read and deserialize a ``GameState`` from DynamoDB.

        Raises
        ------
        StateStoreError
            If the item is not found or the read fails.
        ValueError
            If the stored JSON is malformed (propagated from
            ``GameState.from_json``).
        """
        try:
            response = self._table.get_item(Key={"session_id": session_id})
        except ClientError as exc:
            raise StateStoreError(
                f"Failed to read state for session {session_id}: {exc}"
            ) from exc

        item = response.get("Item")
        if item is None:
            raise StateStoreError(
                f"No game state found for session {session_id}"
            )

        game_state_json = item.get("game_state")
        if game_state_json is None:
            raise StateStoreError(
                f"Session {session_id} record is missing the game_state attribute"
            )

        # GameState.from_json raises ValueError on malformed data.
        return GameState.from_json(game_state_json)

    def delete_state(self, session_id: str) -> None:
        """Remove a game state record from DynamoDB.

        Raises
        ------
        StateStoreError
            If the delete operation fails.
        """
        try:
            self._table.delete_item(Key={"session_id": session_id})
            logger.debug("Deleted state for session %s", session_id)
        except ClientError as exc:
            raise StateStoreError(
                f"Failed to delete state for session {session_id}: {exc}"
            ) from exc
