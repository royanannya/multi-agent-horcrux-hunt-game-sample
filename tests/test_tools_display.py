"""Unit tests for ui.tools — render_tool_activations rendering."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from game_engine.models import (
    ActionRecord,
    GameConfig,
    GameState,
    Location,
    TurnRecord,
)


# ---------------------------------------------------------------------------
# Helper: build a minimal GameState for testing
# ---------------------------------------------------------------------------

def _make_state(
    turn_history: list[TurnRecord] | None = None,
) -> GameState:
    """Return a lightweight GameState with only the fields the tools panel uses."""
    return GameState(
        session_id="test-session",
        config=GameConfig(),
        locations=[Location(name="Hogwarts"), Location(name="Diagon Alley")],
        adjacency={},
        horcrux_placements={},
        destroyed_horcruxes=[],
        decoy_placements={},
        cursed_locations={},
        protected_locations=set(),
        belief_map={},
        turn_number=1,
        max_turns=50,
        turn_history=turn_history or [],
        harry_cooldowns={},
        voldemort_cooldowns={},
        voldemort_tool_usage={},
        total_decoys_deployed=0,
        harry_tools_used=set(),
        relocated_horcruxes=set(),
        harry_action_budget_remaining=1,
        voldemort_action_budget_remaining=2,
        game_result=None,
        created_at="2025-01-01T00:00:00Z",
        updated_at="2025-01-01T00:00:00Z",
        ttl=0,
    )


# ---------------------------------------------------------------------------
# render_tool_activations tests
# ---------------------------------------------------------------------------

class TestRenderToolActivations:
    """Tests for the new graph-based render_tool_activations."""

    @patch("ui.tools.st")
    @patch("ui.tools._AGRAPH_AVAILABLE", False)
    def test_shows_warning_when_agraph_not_available(self, mock_st: MagicMock):
        """When streamlit-agraph is not installed, show a warning."""
        from ui.tools import render_tool_activations

        state = _make_state()
        render_tool_activations(state)

        mock_st.subheader.assert_called_once_with("🔮 Tool Activations")
        mock_st.warning.assert_called_once()
        warning_msg = mock_st.warning.call_args[0][0]
        assert "streamlit-agraph" in warning_msg
        assert "pip install" in warning_msg

    @patch("ui.tools.agraph")
    @patch("ui.tools.st")
    @patch("ui.tools._AGRAPH_AVAILABLE", True)
    def test_renders_subheader(self, mock_st: MagicMock, mock_agraph: MagicMock):
        """Always renders the subheader."""
        from ui.tools import render_tool_activations

        state = _make_state()
        # Mock columns context manager
        mock_col = MagicMock()
        mock_col.__enter__ = MagicMock(return_value=mock_col)
        mock_col.__exit__ = MagicMock(return_value=False)
        mock_st.columns.return_value = [mock_col, mock_col]

        render_tool_activations(state)

        mock_st.subheader.assert_called_once_with("🔮 Tool Activations")

    @patch("ui.tools.agraph")
    @patch("ui.tools.st")
    @patch("ui.tools._AGRAPH_AVAILABLE", True)
    def test_renders_two_columns(self, mock_st: MagicMock, mock_agraph: MagicMock):
        """Renders Harry and Voldemort graphs in two columns."""
        from ui.tools import render_tool_activations

        state = _make_state()
        mock_col = MagicMock()
        mock_col.__enter__ = MagicMock(return_value=mock_col)
        mock_col.__exit__ = MagicMock(return_value=False)
        mock_st.columns.return_value = [mock_col, mock_col]

        render_tool_activations(state)

        mock_st.columns.assert_called_once_with([1, 1])
        # agraph should be called twice (once per agent)
        assert mock_agraph.call_count == 2

    @patch("ui.tools.agraph")
    @patch("ui.tools.st")
    @patch("ui.tools._AGRAPH_AVAILABLE", True)
    def test_works_with_empty_turn_history(self, mock_st: MagicMock, mock_agraph: MagicMock):
        """When turn_history is empty, graphs still render with 0 counts."""
        from ui.tools import render_tool_activations

        state = _make_state(turn_history=[])
        mock_col = MagicMock()
        mock_col.__enter__ = MagicMock(return_value=mock_col)
        mock_col.__exit__ = MagicMock(return_value=False)
        mock_st.columns.return_value = [mock_col, mock_col]

        render_tool_activations(state)

        # Should still call agraph twice (no early return)
        assert mock_agraph.call_count == 2

    @patch("ui.tools.agraph")
    @patch("ui.tools.st")
    @patch("ui.tools._AGRAPH_AVAILABLE", True)
    def test_works_with_populated_turn_history(self, mock_st: MagicMock, mock_agraph: MagicMock):
        """When turn_history has data, graphs render with correct counts."""
        from ui.tools import render_tool_activations

        turn = TurnRecord(
            turn_number=1,
            harry_actions=[
                ActionRecord(agent="harry", action_type="search",
                             target_location="Hogwarts", outcome="positive"),
            ],
            voldemort_actions=[
                ActionRecord(agent="voldemort", action_type="relocate",
                             target_location="Diagon Alley", outcome="moved"),
            ],
        )
        state = _make_state(turn_history=[turn])
        mock_col = MagicMock()
        mock_col.__enter__ = MagicMock(return_value=mock_col)
        mock_col.__exit__ = MagicMock(return_value=False)
        mock_st.columns.return_value = [mock_col, mock_col]

        render_tool_activations(state)

        # agraph called twice
        assert mock_agraph.call_count == 2

        # Verify the first call (Harry) has correct nodes/edges
        harry_call = mock_agraph.call_args_list[0]
        harry_nodes = harry_call[1]["nodes"]
        harry_edges = harry_call[1]["edges"]
        assert len(harry_nodes) == 7  # 1 root + 6 tools
        assert len(harry_edges) == 6

        # Verify the second call (Voldemort) has correct nodes/edges
        voldemort_call = mock_agraph.call_args_list[1]
        voldemort_nodes = voldemort_call[1]["nodes"]
        voldemort_edges = voldemort_call[1]["edges"]
        assert len(voldemort_nodes) == 8  # 1 root + 7 tools
        assert len(voldemort_edges) == 7
