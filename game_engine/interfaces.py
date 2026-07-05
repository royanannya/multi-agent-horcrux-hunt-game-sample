"""Agent interfaces and action types for Horcrux Hunt.

This module defines the abstract base class that both agents implement,
along with the context, response, and action dataclasses exchanged between
the Game Engine and agents each turn.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class AgentContext:
    """Context provided to an agent at the start of its turn.

    Attributes:
        turn_number: The current turn number (1-based).
        remaining_budget: How many actions the agent may still take this turn.
        available_tools: Names of tools that are **not** on cooldown.
        cooldown_states: Mapping of tool name → remaining cooldown turns for
            tools that are currently on cooldown.
        tool_usage_remaining: Mapping of tool name → remaining activations
            for Voldemort tools (e.g. ``{"snape": 2, "bellatrix": 1}``).
            Only populated for the Voldemort agent's context.
        exhausted_tools: Names of tools that have reached their per-game
            usage limit and can no longer be activated.
    """
    turn_number: int
    remaining_budget: int
    available_tools: list[str] = field(default_factory=list)
    cooldown_states: dict[str, int] = field(default_factory=dict)
    tool_usage_remaining: dict[str, int] = field(default_factory=dict)
    exhausted_tools: list[str] = field(default_factory=list)


@dataclass
class AgentAction:
    """A single action selected by an agent.

    Attributes:
        action_type: The type of action (e.g. ``"search"``, ``"destroy"``,
            ``"relocate"``, ``"protect"``, ``"deploy_decoy"``, or a tool name
            such as ``"dumbledore"``, ``"snape"``).
        target_location: Primary target location for single-target actions
            (search, destroy, protect, deploy_decoy, dumbledore, hermione,
            neville, bellatrix).
        target_locations: Two target locations for dual-target tools
            (Draco deploys two decoys, Lucius protects two horcruxes).
        source_location: Source location for relocate actions (the location
            the horcrux is being moved *from*).
    """
    action_type: str
    target_location: Optional[str] = None
    target_locations: Optional[list[str]] = None
    source_location: Optional[str] = None


@dataclass
class AgentResponse:
    """Response returned by an agent after selecting actions for a turn.

    Attributes:
        actions: The list of actions the agent wishes to perform this turn.
            Harry normally returns 1 action (or 2 when Ron boost is active).
            Voldemort may return up to 2 actions.
        reasoning: Free-text explanation of the agent's strategy, used for
            logging and UI display.
    """
    actions: list[AgentAction] = field(default_factory=list)
    reasoning: str = ""


class AgentInterface(ABC):
    """Common interface that both Harry and Voldemort agents must implement.

    The Game Engine invokes ``select_action`` each turn, passing the visible
    game state (as a plain dict) and an :class:`AgentContext` describing the
    current turn constraints.  The agent returns an :class:`AgentResponse`
    containing one or more actions and an optional reasoning string.
    """

    @abstractmethod
    def select_action(self, state: dict, context: AgentContext) -> AgentResponse:
        """Choose action(s) for the current turn.

        Args:
            state: The game state visible to this agent, serialized as a dict.
                Harry receives a filtered view (no horcrux positions);
                Voldemort receives the full state.
            context: Turn metadata including budget, available tools, and
                cooldown information.

        Returns:
            An :class:`AgentResponse` with the selected actions and reasoning.
        """
        ...
