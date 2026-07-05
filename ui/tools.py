"""Tool Activation Display — shows agent-tool node graphs.

Displays Harry and Voldemort as root nodes connected to their respective
tool nodes via edges, with cumulative usage counts on edges.

Harry tools are rendered with a gold root node (#f59e0b).
Voldemort tools are rendered with a green root node (#22c55e).
Tool nodes use slate grey (#64748b).

Requirements: 1.1, 1.2, 1.3, 1.4, 2.1, 2.2, 2.3, 2.4, 3.2
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from game_engine.models import GameState, TurnRecord

# ---------------------------------------------------------------------------
# Graceful fallback for streamlit-agraph
# ---------------------------------------------------------------------------

_AGRAPH_AVAILABLE = True
try:
    from streamlit_agraph import Node, Edge, agraph, Config  # type: ignore[import-untyped]
except ImportError:
    _AGRAPH_AVAILABLE = False

    # Provide stub classes so pure functions can still be tested without
    # the streamlit-agraph library installed.
    class Node:  # type: ignore[no-redef]
        """Stub Node when streamlit-agraph is not installed."""

        def __init__(self, id: str, label: str, color: str = "", size: int = 20, **kwargs: Any) -> None:
            self.id = id
            self.label = label
            self.color = color
            self.size = size
            for k, v in kwargs.items():
                setattr(self, k, v)

    class Edge:  # type: ignore[no-redef]
        """Stub Edge when streamlit-agraph is not installed."""

        def __init__(self, source: str, target: str, label: str = "", **kwargs: Any) -> None:
            self.source = source
            # streamlit-agraph stores target as 'to'
            setattr(self, "to", target)
            self.label = label
            for k, v in kwargs.items():
                setattr(self, k, v)


# ---------------------------------------------------------------------------
# Constants — Agent-Tool Graph
# ---------------------------------------------------------------------------

HARRY_TOOLS: list[str] = ["search", "destroy", "dumbledore", "hermione", "ron", "neville"]
VOLDEMORT_TOOLS: list[str] = ["relocate", "protect", "deploy_decoy", "snape", "bellatrix", "draco", "lucius"]

HARRY_ROOT_COLOR = "#f59e0b"      # Gold
VOLDEMORT_ROOT_COLOR = "#22c55e"   # Green
TOOL_NODE_COLOR = "#64748b"        # Slate
ROOT_NODE_SIZE = 30
TOOL_NODE_SIZE = 20


# ---------------------------------------------------------------------------
# Pure functions — Agent-Tool Graph
# ---------------------------------------------------------------------------

def compute_tool_usage_counts(
    agent: str,
    tools: list[str],
    turn_history: list[TurnRecord],
) -> dict[str, int]:
    """Count how many times each tool was used across all turns.

    Returns a dict mapping tool_name -> cumulative count.
    Counts ActionRecords where action_type or tool_name matches.

    Parameters
    ----------
    agent:
        Either "harry" or "voldemort".
    tools:
        List of tool name strings to count (e.g. HARRY_TOOLS).
    turn_history:
        List of TurnRecord instances from GameState.
    """
    counts: dict[str, int] = {tool: 0 for tool in tools}

    for turn in turn_history:
        if agent == "harry":
            actions = turn.harry_actions
        elif agent == "voldemort":
            actions = turn.voldemort_actions
        else:
            continue

        for action in actions:
            for tool in tools:
                if action.action_type == tool or action.tool_name == tool:
                    counts[tool] += 1
                    break  # Each action counts for at most one tool

    return counts


def build_agent_tool_graph(
    agent: str,
    tools: list[str],
    turn_history: list[TurnRecord],
) -> tuple[list[Any], list[Any]]:
    """Build agraph nodes and edges for one agent's tool graph.

    Returns (nodes, edges) where:
    - nodes[0] is the agent root node
    - nodes[1:] are tool nodes
    - edges connect root to each tool with usage count labels

    Parameters
    ----------
    agent:
        Either "harry" or "voldemort".
    tools:
        List of tool name strings (e.g. HARRY_TOOLS).
    turn_history:
        List of TurnRecord instances from GameState.
    """
    # Determine root node properties
    if agent == "harry":
        root_label = "Harry"
        root_color = HARRY_ROOT_COLOR
    else:
        root_label = "Voldemort"
        root_color = VOLDEMORT_ROOT_COLOR

    root_id = f"{agent}_root"

    # Compute usage counts
    counts = compute_tool_usage_counts(agent, tools, turn_history)

    # Build nodes
    nodes: list[Any] = []
    root_node = Node(id=root_id, label=root_label, color=root_color, size=ROOT_NODE_SIZE)
    nodes.append(root_node)

    for tool in tools:
        tool_node = Node(id=f"{agent}_{tool}", label=tool, color=TOOL_NODE_COLOR, size=TOOL_NODE_SIZE)
        nodes.append(tool_node)

    # Build edges
    edges: list[Any] = []
    for tool in tools:
        edge = Edge(source=root_id, target=f"{agent}_{tool}", label=str(counts[tool]))
        edges.append(edge)

    return (nodes, edges)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def render_tool_activations(state: GameState) -> None:
    """Render Harry and Voldemort agent-tool graphs side by side.

    Parameters
    ----------
    state:
        Current ``GameState`` whose turn_history is used to compute
        cumulative tool usage counts for each agent.
    """
    st.subheader("🔮 Tool Activations")

    if not _AGRAPH_AVAILABLE:
        st.warning(
            "streamlit-agraph is not installed. "
            "Please install it with: pip install streamlit-agraph"
        )
        return

    config = Config(width=400, height=300, directed=True)

    col_left, col_right = st.columns([1, 1])

    with col_left:
        harry_nodes, harry_edges = build_agent_tool_graph(
            "harry", HARRY_TOOLS, state.turn_history
        )
        agraph(nodes=harry_nodes, edges=harry_edges, config=config)

    with col_right:
        voldemort_nodes, voldemort_edges = build_agent_tool_graph(
            "voldemort", VOLDEMORT_TOOLS, state.turn_history
        )
        agraph(nodes=voldemort_nodes, edges=voldemort_edges, config=config)
