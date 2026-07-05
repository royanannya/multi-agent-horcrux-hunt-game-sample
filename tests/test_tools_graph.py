"""Unit tests for ui.tools — Agent-Tool Graph pure functions.

Tests compute_tool_usage_counts and build_agent_tool_graph.
"""

from __future__ import annotations

from game_engine.models import ActionRecord, TurnRecord
from ui.tools import (
    HARRY_ROOT_COLOR,
    HARRY_TOOLS,
    ROOT_NODE_SIZE,
    TOOL_NODE_COLOR,
    TOOL_NODE_SIZE,
    VOLDEMORT_ROOT_COLOR,
    VOLDEMORT_TOOLS,
    build_agent_tool_graph,
    compute_tool_usage_counts,
)


# ---------------------------------------------------------------------------
# compute_tool_usage_counts
# ---------------------------------------------------------------------------


class TestComputeToolUsageCounts:
    def test_empty_turn_history(self):
        counts = compute_tool_usage_counts("harry", HARRY_TOOLS, [])
        assert counts == {tool: 0 for tool in HARRY_TOOLS}

    def test_harry_single_action(self):
        turn = TurnRecord(
            turn_number=1,
            harry_actions=[
                ActionRecord(agent="harry", action_type="search", target_location="Hogwarts", outcome="positive"),
            ],
        )
        counts = compute_tool_usage_counts("harry", HARRY_TOOLS, [turn])
        assert counts["search"] == 1
        assert counts["destroy"] == 0

    def test_voldemort_single_action(self):
        turn = TurnRecord(
            turn_number=1,
            voldemort_actions=[
                ActionRecord(agent="voldemort", action_type="relocate", target_location="Diagon Alley", outcome="moved"),
            ],
        )
        counts = compute_tool_usage_counts("voldemort", VOLDEMORT_TOOLS, [turn])
        assert counts["relocate"] == 1
        assert counts["protect"] == 0

    def test_counts_tool_name_match(self):
        """ActionRecords with tool_name matching should be counted."""
        turn = TurnRecord(
            turn_number=1,
            harry_actions=[
                ActionRecord(agent="harry", action_type="tool", tool_name="dumbledore", outcome="positive"),
            ],
        )
        counts = compute_tool_usage_counts("harry", HARRY_TOOLS, [turn])
        assert counts["dumbledore"] == 1

    def test_multiple_turns_accumulate(self):
        turns = [
            TurnRecord(
                turn_number=1,
                harry_actions=[
                    ActionRecord(agent="harry", action_type="search", target_location="Hogwarts", outcome="positive"),
                ],
            ),
            TurnRecord(
                turn_number=2,
                harry_actions=[
                    ActionRecord(agent="harry", action_type="search", target_location="Diagon Alley", outcome="negative"),
                    ActionRecord(agent="harry", action_type="destroy", target_location="Hogwarts", outcome="destroyed"),
                ],
            ),
        ]
        counts = compute_tool_usage_counts("harry", HARRY_TOOLS, turns)
        assert counts["search"] == 2
        assert counts["destroy"] == 1

    def test_harry_does_not_count_voldemort_actions(self):
        turn = TurnRecord(
            turn_number=1,
            harry_actions=[],
            voldemort_actions=[
                ActionRecord(agent="voldemort", action_type="relocate", outcome="moved"),
            ],
        )
        counts = compute_tool_usage_counts("harry", HARRY_TOOLS, [turn])
        assert all(v == 0 for v in counts.values())

    def test_unknown_agent_returns_zeros(self):
        turn = TurnRecord(
            turn_number=1,
            harry_actions=[
                ActionRecord(agent="harry", action_type="search", outcome="positive"),
            ],
        )
        counts = compute_tool_usage_counts("unknown", HARRY_TOOLS, [turn])
        assert all(v == 0 for v in counts.values())


# ---------------------------------------------------------------------------
# build_agent_tool_graph
# ---------------------------------------------------------------------------


class TestBuildAgentToolGraph:
    def test_harry_graph_structure(self):
        nodes, edges = build_agent_tool_graph("harry", HARRY_TOOLS, [])
        # 1 root + 6 tool nodes
        assert len(nodes) == 7
        assert len(edges) == 6

    def test_voldemort_graph_structure(self):
        nodes, edges = build_agent_tool_graph("voldemort", VOLDEMORT_TOOLS, [])
        # 1 root + 7 tool nodes
        assert len(nodes) == 8
        assert len(edges) == 7

    def test_harry_root_node_properties(self):
        nodes, _ = build_agent_tool_graph("harry", HARRY_TOOLS, [])
        root = nodes[0]
        assert root.id == "harry_root"
        assert root.label == "Harry"
        assert root.color == HARRY_ROOT_COLOR
        assert root.size == ROOT_NODE_SIZE

    def test_voldemort_root_node_properties(self):
        nodes, _ = build_agent_tool_graph("voldemort", VOLDEMORT_TOOLS, [])
        root = nodes[0]
        assert root.id == "voldemort_root"
        assert root.label == "Voldemort"
        assert root.color == VOLDEMORT_ROOT_COLOR
        assert root.size == ROOT_NODE_SIZE

    def test_tool_node_properties(self):
        nodes, _ = build_agent_tool_graph("harry", HARRY_TOOLS, [])
        for tool_node in nodes[1:]:
            assert tool_node.color == TOOL_NODE_COLOR
            assert tool_node.size == TOOL_NODE_SIZE

    def test_tool_node_labels(self):
        nodes, _ = build_agent_tool_graph("harry", HARRY_TOOLS, [])
        tool_labels = [n.label for n in nodes[1:]]
        assert tool_labels == HARRY_TOOLS

    def test_edges_connect_root_to_tools(self):
        nodes, edges = build_agent_tool_graph("harry", HARRY_TOOLS, [])
        for edge in edges:
            assert edge.source == "harry_root"
            assert getattr(edge, "to").startswith("harry_")

    def test_edge_labels_are_zero_for_empty_history(self):
        _, edges = build_agent_tool_graph("harry", HARRY_TOOLS, [])
        for edge in edges:
            assert edge.label == "0"

    def test_edge_labels_reflect_usage_counts(self):
        turns = [
            TurnRecord(
                turn_number=1,
                harry_actions=[
                    ActionRecord(agent="harry", action_type="search", outcome="positive"),
                    ActionRecord(agent="harry", action_type="search", outcome="negative"),
                ],
            ),
        ]
        _, edges = build_agent_tool_graph("harry", HARRY_TOOLS, turns)
        # Find the search edge
        search_edge = next(e for e in edges if getattr(e, "to") == "harry_search")
        assert search_edge.label == "2"

    def test_graceful_with_empty_tools_list(self):
        nodes, edges = build_agent_tool_graph("harry", [], [])
        # Only root node, no tool nodes, no edges
        assert len(nodes) == 1
        assert len(edges) == 0
