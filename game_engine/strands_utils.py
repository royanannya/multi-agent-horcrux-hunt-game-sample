"""Shared utilities for extracting actions from Strands SDK agent results.

Both Harry and Voldemort agents use the same pattern to parse tool call
results from the Strands Agent response. This module provides a single
implementation to avoid duplication.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Set

from game_engine.interfaces import AgentAction

logger = logging.getLogger(__name__)


def extract_actions_from_strands_result(
    result: Any,
    valid_action_types: Optional[Set[str]] = None,
) -> list[AgentAction]:
    """Extract AgentAction objects from a Strands agent result.

    Iterates over result messages, finds content blocks with
    ``toolResult`` key, and extracts JSON dicts with ``action_type``.

    Parameters
    ----------
    result:
        The Strands agent invocation result object.
    valid_action_types:
        Optional set of valid action type strings. If provided, only
        actions whose ``action_type`` is in this set are included.
        If None, all actions with an ``action_type`` key are included.

    Returns
    -------
    list[AgentAction]
        Extracted actions, possibly empty if parsing fails.
    """
    actions: list[AgentAction] = []

    try:
        if hasattr(result, "messages"):
            messages = result.messages
        elif hasattr(result, "message"):
            messages = [result.message]
        else:
            messages = []

        for msg in messages:
            if isinstance(msg, dict):
                content_list = msg.get("content", [])
            elif hasattr(msg, "content"):
                content_list = msg.content if isinstance(msg.content, list) else [msg.content]
            else:
                continue

            for content_block in content_list:
                if isinstance(content_block, dict) and "toolResult" in content_block:
                    tool_result = content_block["toolResult"]
                    result_content = tool_result.get("content", [])
                    for item in result_content:
                        if isinstance(item, dict) and "json" in item:
                            action_dict = item["json"]
                            if isinstance(action_dict, dict) and "action_type" in action_dict:
                                action_type = action_dict["action_type"]
                                # Validate action type if filter provided.
                                if valid_action_types and action_type not in valid_action_types:
                                    continue
                                actions.append(
                                    AgentAction(
                                        action_type=action_type,
                                        target_location=action_dict.get("target_location"),
                                        target_locations=action_dict.get("target_locations"),
                                        source_location=action_dict.get("source_location"),
                                    )
                                )
    except Exception:
        logger.debug("Could not extract actions from Strands result.", exc_info=True)

    return actions
