"""AWS Lambda handler for the Harry Agent.

Receives a game state and agent context from the Game Engine, invokes
the :class:`HarryAgentService`, and returns the selected actions along
with the updated belief map.

Requirements: 9.1, 9.2, 9.4
"""

from __future__ import annotations

import logging
import os
from typing import Any

from game_engine.interfaces import AgentContext
from harry_agent.agent import HarryAgentService

logger = logging.getLogger(__name__)
logger.setLevel(os.environ.get("LOG_LEVEL", "INFO"))

# ---------------------------------------------------------------------------
# Module-level agent instance — reused across warm Lambda invocations.
# ---------------------------------------------------------------------------
_agent_instance: HarryAgentService | None = None


def _get_agent() -> HarryAgentService:
    """Return (or lazily create) the singleton HarryAgentService."""
    global _agent_instance
    if _agent_instance is None:
        use_strands = os.environ.get("USE_STRANDS", "true").lower() == "true"
        model_id = os.environ.get("MODEL_ID") or None
        _agent_instance = HarryAgentService(
            use_strands=use_strands,
            model_id=model_id,
        )
    return _agent_instance


def handler(event: dict[str, Any], _context: Any) -> dict[str, Any]:
    """AWS Lambda entry point for the Harry Agent.

    Parameters
    ----------
    event:
        Must contain:
        - ``game_state`` (dict): The visible game state (horcrux positions
          removed).
        - ``agent_context`` (dict): Turn metadata with keys
          ``turn_number``, ``remaining_budget``, ``available_tools``,
          and ``cooldown_states``.
    _context:
        AWS Lambda context object (unused).

    Returns
    -------
    dict
        ``actions`` – list of action dicts, each with ``action_type`` and
        optional ``target_location`` / ``target_locations`` /
        ``source_location``.
        ``reasoning`` – the agent's explanation string.
        ``updated_belief_map`` – the belief map after this turn's decision.
    """
    try:
        game_state = event.get("game_state")
        agent_context_raw = event.get("agent_context")

        if game_state is None or agent_context_raw is None:
            return _error_response(
                "Missing required fields: 'game_state' and 'agent_context'."
            )

        # Deserialise the agent context.
        context = AgentContext(
            turn_number=agent_context_raw.get("turn_number", 0),
            remaining_budget=agent_context_raw.get("remaining_budget", 1),
            available_tools=agent_context_raw.get("available_tools", []),
            cooldown_states=agent_context_raw.get("cooldown_states", {}),
        )

        agent = _get_agent()
        response = agent.select_action(game_state, context)

        actions_out = [
            _action_to_dict(a) for a in response.actions
        ]

        return {
            "statusCode": 200,
            "actions": actions_out,
            "reasoning": response.reasoning,
            "updated_belief_map": agent.get_belief_map(),
        }

    except Exception as exc:
        logger.exception("Unhandled error in Harry Agent Lambda handler")
        return _error_response(str(exc))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _action_to_dict(action: Any) -> dict[str, Any]:
    """Convert an AgentAction to a plain dict."""
    d: dict[str, Any] = {"action_type": action.action_type}
    if action.target_location is not None:
        d["target_location"] = action.target_location
    if action.target_locations is not None:
        d["target_locations"] = action.target_locations
    if getattr(action, "source_location", None) is not None:
        d["source_location"] = action.source_location
    return d


def _error_response(message: str) -> dict[str, Any]:
    """Return a structured error payload."""
    return {
        "statusCode": 400,
        "error": message,
        "actions": [],
        "reasoning": "",
        "updated_belief_map": {},
    }
