"""Unit tests for the Analytics Dashboard UI module (ui/analytics.py).

Tests cover:
- Tab structure and default selection (Req 9.1)
- Analytics dashboard renders without active game (Req 9.2)
- Game summary display with all required fields (Req 10.2)
- Empty state messages (Req 10.3, 11.4, 12.5)
- Error message display on retrieval failure (Req 10.5)
- Game selection callback loading turn details and insights (Req 10.4)

Requirements: 9.1, 9.2, 10.2, 10.3, 10.5, 11.4, 12.5
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch, call

import pytest

from analytics.models import GameSummary, InsightRecord, TurnDetail


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_game_summary(
    game_id: str = "game-001",
    winner: str = "harry",
    total_turns: int = 10,
    horcruxes_destroyed: int = 7,
    decoys_deployed: int = 3,
    total_game_duration_seconds: float = 120.5,
    created_at: str = "2024-01-15T10:30:00Z",
) -> GameSummary:
    return GameSummary(
        game_id=game_id,
        winner=winner,
        total_turns=total_turns,
        horcruxes_destroyed=horcruxes_destroyed,
        decoys_deployed=decoys_deployed,
        total_game_duration_seconds=total_game_duration_seconds,
        harry_tools_used=["dumbledore", "hermione"],
        voldemort_tools_used=["snape", "bellatrix"],
        created_at=created_at,
        game_config={"max_turns": 50},
        ttl=1705312200 + 2592000,
    )


def _make_turn_detail(game_id: str = "game-001", turn_number: int = 1) -> TurnDetail:
    return TurnDetail(
        game_id=game_id,
        turn_number=turn_number,
        harry_actions=[{"agent": "harry", "action_type": "search", "outcome": "miss"}],
        voldemort_actions=[
            {"agent": "voldemort", "action_type": "protect", "outcome": "success"}
        ],
        turn_duration_seconds=2.5,
        harry_budget_remaining=1,
        voldemort_budget_remaining=2,
        horcruxes_destroyed_this_turn=0,
        decoys_deployed_this_turn=0,
        timestamp="2024-01-15T10:30:05Z",
        ttl=1705312205 + 2592000,
    )


def _make_insight_record(
    game_id: str = "game-001", insight_type: str = "agent_efficiency"
) -> InsightRecord:
    return InsightRecord(
        game_id=game_id,
        insight_type=insight_type,
        payload={"harry_search_efficiency": 0.5},
        computed_at="2024-01-15T10:35:00Z",
        ttl=1705312500 + 2592000,
    )


# ---------------------------------------------------------------------------
# Tests for _load_game_summaries
# ---------------------------------------------------------------------------


class TestLoadGameSummaries:
    """Tests for the _load_game_summaries helper."""

    def test_returns_summaries_on_success(self):
        from ui.analytics_dashboard import _load_game_summaries

        mock_store = MagicMock()
        summaries = [_make_game_summary()]
        mock_store.list_game_summaries.return_value = summaries

        result = _load_game_summaries(mock_store)
        assert result == summaries
        mock_store.list_game_summaries.assert_called_once_with(limit=100)

    def test_returns_none_on_failure(self):
        from ui.analytics_dashboard import _load_game_summaries

        mock_store = MagicMock()
        mock_store.list_game_summaries.side_effect = RuntimeError("DynamoDB error")

        result = _load_game_summaries(mock_store)
        assert result is None

    def test_returns_empty_list_when_no_games(self):
        from ui.analytics_dashboard import _load_game_summaries

        mock_store = MagicMock()
        mock_store.list_game_summaries.return_value = []

        result = _load_game_summaries(mock_store)
        assert result == []


# ---------------------------------------------------------------------------
# Tests for _load_turn_details
# ---------------------------------------------------------------------------


class TestLoadTurnDetails:
    """Tests for the _load_turn_details helper."""

    def test_returns_details_on_success(self):
        from ui.analytics_dashboard import _load_turn_details

        mock_store = MagicMock()
        details = [_make_turn_detail()]
        mock_store.get_turn_details.return_value = details

        result = _load_turn_details(mock_store, "game-001")
        assert result == details

    def test_returns_none_on_failure(self):
        from ui.analytics_dashboard import _load_turn_details

        mock_store = MagicMock()
        mock_store.get_turn_details.side_effect = RuntimeError("DynamoDB error")

        result = _load_turn_details(mock_store, "game-001")
        assert result is None


# ---------------------------------------------------------------------------
# Tests for _load_insights
# ---------------------------------------------------------------------------


class TestLoadInsights:
    """Tests for the _load_insights helper."""

    def test_returns_insights_on_success(self):
        from ui.analytics_dashboard import _load_insights

        mock_store = MagicMock()
        insights = {"agent_efficiency": _make_insight_record()}
        mock_store.get_insights.return_value = insights

        result = _load_insights(mock_store, "game-001")
        assert result == insights

    def test_returns_none_on_failure(self):
        from ui.analytics_dashboard import _load_insights

        mock_store = MagicMock()
        mock_store.get_insights.side_effect = RuntimeError("DynamoDB error")

        result = _load_insights(mock_store, "game-001")
        assert result is None

    def test_returns_empty_dict_when_no_insights(self):
        from ui.analytics_dashboard import _load_insights

        mock_store = MagicMock()
        mock_store.get_insights.return_value = {}

        result = _load_insights(mock_store, "game-001")
        assert result == {}


# ---------------------------------------------------------------------------
# Tests for turn-by-turn analysis helpers (Task 8.2)
# ---------------------------------------------------------------------------


class TestFormatActions:
    """Tests for the _format_actions helper."""

    def test_empty_actions_shows_no_actions(self):
        from ui.analytics_dashboard import _format_actions

        result = _format_actions([], "Harry")
        assert "No actions" in result
        assert "Harry" in result

    def test_single_action_formatted(self):
        from ui.analytics_dashboard import _format_actions

        actions = [
            {
                "agent": "harry",
                "action_type": "search",
                "target_location": "Hogwarts",
                "outcome": "miss",
            }
        ]
        result = _format_actions(actions, "Harry")
        assert "search" in result
        assert "Hogwarts" in result
        assert "miss" in result

    def test_multiple_actions_formatted(self):
        from ui.analytics_dashboard import _format_actions

        actions = [
            {
                "agent": "voldemort",
                "action_type": "protect",
                "target_location": "Hogwarts",
                "outcome": "success",
            },
            {
                "agent": "voldemort",
                "action_type": "deploy_decoy",
                "target_location": "Diagon Alley",
                "outcome": "deployed",
            },
        ]
        result = _format_actions(actions, "Voldemort")
        assert "protect" in result
        assert "deploy_decoy" in result
        assert "Hogwarts" in result
        assert "Diagon Alley" in result

    def test_action_with_target_locations_list(self):
        from ui.analytics_dashboard import _format_actions

        actions = [
            {
                "agent": "harry",
                "action_type": "search",
                "target_location": None,
                "target_locations": ["Hogwarts", "Diagon Alley"],
                "outcome": "hit",
            }
        ]
        result = _format_actions(actions, "Harry")
        assert "Hogwarts" in result
        assert "Diagon Alley" in result

    def test_action_with_no_target(self):
        from ui.analytics_dashboard import _format_actions

        actions = [
            {
                "agent": "harry",
                "action_type": "search",
                "target_location": None,
                "outcome": "miss",
            }
        ]
        result = _format_actions(actions, "Harry")
        # Should show dash for missing target
        assert "—" in result


class TestGetMomentumForTurn:
    """Tests for the _get_momentum_for_turn helper."""

    def test_returns_none_when_insights_is_none(self):
        from ui.analytics_dashboard import _get_momentum_for_turn

        result = _get_momentum_for_turn(1, None)
        assert result is None

    def test_returns_none_when_no_momentum_insight(self):
        from ui.analytics_dashboard import _get_momentum_for_turn

        insights = {"agent_efficiency": _make_insight_record()}
        result = _get_momentum_for_turn(1, insights)
        assert result is None

    def test_returns_score_for_valid_turn(self):
        from ui.analytics_dashboard import _get_momentum_for_turn

        momentum_insight = InsightRecord(
            game_id="game-001",
            insight_type="game_momentum",
            payload={"per_turn_scores": [0.3, -0.2, 0.0, 0.5], "turning_points": [2]},
            computed_at="2024-01-15T10:35:00Z",
            ttl=1705312500 + 2592000,
        )
        insights = {"game_momentum": momentum_insight}

        assert _get_momentum_for_turn(1, insights) == 0.3
        assert _get_momentum_for_turn(2, insights) == -0.2
        assert _get_momentum_for_turn(3, insights) == 0.0
        assert _get_momentum_for_turn(4, insights) == 0.5

    def test_returns_none_for_out_of_range_turn(self):
        from ui.analytics_dashboard import _get_momentum_for_turn

        momentum_insight = InsightRecord(
            game_id="game-001",
            insight_type="game_momentum",
            payload={"per_turn_scores": [0.3, -0.2], "turning_points": []},
            computed_at="2024-01-15T10:35:00Z",
            ttl=1705312500 + 2592000,
        )
        insights = {"game_momentum": momentum_insight}

        assert _get_momentum_for_turn(5, insights) is None

    def test_returns_none_for_empty_scores(self):
        from ui.analytics_dashboard import _get_momentum_for_turn

        momentum_insight = InsightRecord(
            game_id="game-001",
            insight_type="game_momentum",
            payload={"per_turn_scores": [], "turning_points": []},
            computed_at="2024-01-15T10:35:00Z",
            ttl=1705312500 + 2592000,
        )
        insights = {"game_momentum": momentum_insight}

        assert _get_momentum_for_turn(1, insights) is None


class TestRenderTurnDetailsSection:
    """Tests for the _render_turn_details_section function."""

    @patch("ui.analytics_dashboard.st")
    def test_shows_info_when_turn_details_is_none(self, mock_st):
        """Req 11.4: Display info message when turn data unavailable."""
        from ui.analytics_dashboard import _render_turn_details_section

        _render_turn_details_section(None)
        mock_st.info.assert_called_once()
        assert "not available" in mock_st.info.call_args[0][0]

    @patch("ui.analytics_dashboard.st")
    def test_shows_info_when_turn_details_is_empty(self, mock_st):
        """Req 11.4: Display info message when turn data is empty list."""
        from ui.analytics_dashboard import _render_turn_details_section

        _render_turn_details_section([])
        mock_st.info.assert_called_once()
        assert "not available" in mock_st.info.call_args[0][0]

    @patch("ui.analytics_dashboard.st")
    def test_renders_turns_sorted_ascending(self, mock_st):
        from ui.analytics_dashboard import _render_turn_details_section

        # Create turns out of order
        turn3 = _make_turn_detail(turn_number=3)
        turn1 = _make_turn_detail(turn_number=1)
        turn2 = _make_turn_detail(turn_number=2)

        # Mock expander as context manager
        mock_expander = MagicMock()
        mock_expander.__enter__ = MagicMock(return_value=mock_expander)
        mock_expander.__exit__ = MagicMock(return_value=False)
        mock_st.expander.return_value = mock_expander

        mock_col = MagicMock()
        mock_col.__enter__ = MagicMock(return_value=mock_col)
        mock_col.__exit__ = MagicMock(return_value=False)

        def columns_side_effect(spec):
            if isinstance(spec, list):
                return [MagicMock(__enter__=MagicMock(return_value=mock_col), __exit__=MagicMock(return_value=False)) for _ in spec]
            return [MagicMock(__enter__=MagicMock(return_value=mock_col), __exit__=MagicMock(return_value=False)) for _ in range(spec)]

        mock_st.columns.side_effect = columns_side_effect

        _render_turn_details_section([turn3, turn1, turn2])

        # Verify expander was called 3 times (one per turn)
        assert mock_st.expander.call_count == 3

        # Verify turns are rendered in ascending order
        calls = mock_st.expander.call_args_list
        assert "Turn 1" in calls[0][0][0]
        assert "Turn 2" in calls[1][0][0]
        assert "Turn 3" in calls[2][0][0]

    @patch("ui.analytics_dashboard.st")
    def test_displays_duration_with_one_decimal(self, mock_st):
        from ui.analytics_dashboard import _render_turn_details_section

        turn = _make_turn_detail(turn_number=1)
        turn.turn_duration_seconds = 3.456

        mock_expander = MagicMock()
        mock_expander.__enter__ = MagicMock(return_value=mock_expander)
        mock_expander.__exit__ = MagicMock(return_value=False)
        mock_st.expander.return_value = mock_expander

        mock_col = MagicMock()
        mock_col.__enter__ = MagicMock(return_value=mock_col)
        mock_col.__exit__ = MagicMock(return_value=False)

        def columns_side_effect(spec):
            if isinstance(spec, list):
                return [MagicMock(__enter__=MagicMock(return_value=mock_col), __exit__=MagicMock(return_value=False)) for _ in spec]
            return [MagicMock(__enter__=MagicMock(return_value=mock_col), __exit__=MagicMock(return_value=False)) for _ in range(spec)]

        mock_st.columns.side_effect = columns_side_effect

        _render_turn_details_section([turn])

        # Verify duration is shown with 1 decimal place
        expander_label = mock_st.expander.call_args[0][0]
        assert "3.5s" in expander_label

    @patch("ui.analytics_dashboard.st")
    def test_marks_turning_points(self, mock_st):
        from ui.analytics_dashboard import _render_turn_details_section

        turn1 = _make_turn_detail(turn_number=1)
        turn2 = _make_turn_detail(turn_number=2)

        momentum_insight = InsightRecord(
            game_id="game-001",
            insight_type="game_momentum",
            payload={"per_turn_scores": [0.3, -0.5], "turning_points": [2]},
            computed_at="2024-01-15T10:35:00Z",
            ttl=1705312500 + 2592000,
        )
        insights = {"game_momentum": momentum_insight}

        mock_expander = MagicMock()
        mock_expander.__enter__ = MagicMock(return_value=mock_expander)
        mock_expander.__exit__ = MagicMock(return_value=False)
        mock_st.expander.return_value = mock_expander

        mock_col = MagicMock()
        mock_col.__enter__ = MagicMock(return_value=mock_col)
        mock_col.__exit__ = MagicMock(return_value=False)

        def columns_side_effect(spec):
            if isinstance(spec, list):
                return [MagicMock(__enter__=MagicMock(return_value=mock_col), __exit__=MagicMock(return_value=False)) for _ in spec]
            return [MagicMock(__enter__=MagicMock(return_value=mock_col), __exit__=MagicMock(return_value=False)) for _ in range(spec)]

        mock_st.columns.side_effect = columns_side_effect

        _render_turn_details_section([turn1, turn2], insights)

        calls = mock_st.expander.call_args_list
        # Turn 1 should NOT have turning point marker
        assert "Turning Point" not in calls[0][0][0]
        # Turn 2 should have turning point marker
        assert "Turning Point" in calls[1][0][0]


# ---------------------------------------------------------------------------
# Tests for Tab Structure and Default Selection (Req 9.1)
# ---------------------------------------------------------------------------


class TestTabStructure:
    """Tests for the top-level tab structure in ui/app.py.

    Validates Requirement 9.1: Two top-level tabs labeled 'Game Play' and
    'Analytics Dashboard', with 'Game Play' selected by default.
    """

    def test_app_main_calls_st_tabs_with_correct_labels(self):
        """Req 9.1: App presents two top-level tabs with correct labels.

        We verify by inspecting the source code of main() that st.tabs
        is called with the expected labels. This avoids the complexity
        of mocking the entire Streamlit runtime.
        """
        import inspect
        from ui.app import main

        source = inspect.getsource(main)
        # Verify the tab labels are defined correctly
        assert '"Game Play"' in source
        assert '"Analytics Dashboard"' in source
        assert "st.tabs" in source

    def test_default_active_tab_is_game_play(self):
        """Req 9.1: 'Game Play' is selected by default on initial load."""
        from ui.app import _init_session_state

        # Simulate fresh session state
        import streamlit as st

        # The _init_session_state function sets defaults
        # Verify the default active_tab value in the source
        import inspect

        source = inspect.getsource(_init_session_state)
        assert '"active_tab"' in source or "'active_tab'" in source
        assert '"Game Play"' in source or "'Game Play'" in source


# ---------------------------------------------------------------------------
# Tests for Analytics Dashboard renders without active game (Req 9.2)
# ---------------------------------------------------------------------------


class TestDashboardWithoutActiveGame:
    """Tests that the analytics dashboard renders without an active game session.

    Validates Requirement 9.2: Analytics Dashboard displays content without
    requiring an active game session.
    """

    @patch("ui.analytics_dashboard._get_analytics_store")
    @patch("ui.analytics_dashboard.st")
    def test_dashboard_renders_without_active_game(
        self, mock_st, mock_get_store
    ):
        """Req 9.2: Dashboard renders when no game session is active."""
        from ui.analytics_dashboard import render_analytics_dashboard

        mock_store = MagicMock()
        mock_store.list_game_summaries.return_value = []
        mock_get_store.return_value = mock_store

        # Should not raise even without active game
        render_analytics_dashboard()

        # Should display the header
        mock_st.header.assert_called_once_with("📈 Analytics Dashboard")
        # Should show empty state info message
        mock_st.info.assert_called()

    @patch("ui.analytics_dashboard._get_analytics_store")
    @patch("ui.analytics_dashboard.st")
    def test_dashboard_shows_games_without_active_session(
        self, mock_st, mock_get_store
    ):
        """Req 9.2: Dashboard shows completed games even without active game."""
        from ui.analytics_dashboard import render_analytics_dashboard

        mock_store = MagicMock()
        summaries = [_make_game_summary()]
        mock_store.list_game_summaries.return_value = summaries
        mock_store.get_turn_details.return_value = []
        mock_store.get_insights.return_value = {}
        mock_get_store.return_value = mock_store

        # Mock selectbox to return a game_id
        mock_st.selectbox.return_value = "game-001"

        render_analytics_dashboard()

        # Should display the header and game summaries
        mock_st.header.assert_called_once_with("📈 Analytics Dashboard")
        mock_st.subheader.assert_any_call("🎮 Completed Games")


# ---------------------------------------------------------------------------
# Tests for Game Summary Display (Req 10.2)
# ---------------------------------------------------------------------------


class TestGameSummaryDisplay:
    """Tests for game summary display with all required fields.

    Validates Requirement 10.2: Each game summary displays game_id, winner,
    total_turns, horcruxes_destroyed, total_game_duration_seconds, created_at.
    """

    @patch("ui.analytics_dashboard.st")
    def test_summary_table_contains_all_required_fields(self, mock_st):
        """Req 10.2: Summary table includes all required fields."""
        from ui.analytics_dashboard import _render_game_summary_table

        summaries = [
            _make_game_summary(
                game_id="game-abc",
                winner="voldemort",
                total_turns=25,
                horcruxes_destroyed=4,
                total_game_duration_seconds=300.7,
                created_at="2024-02-20T15:00:00Z",
            )
        ]

        mock_st.selectbox.return_value = "game-abc"

        result = _render_game_summary_table(summaries)

        # Verify dataframe was called (it renders the table)
        mock_st.dataframe.assert_called_once()
        df_call_args = mock_st.dataframe.call_args
        df = df_call_args[0][0]

        # Verify all required columns are present
        assert "Game ID" in df.columns
        assert "Winner" in df.columns
        assert "Total Turns" in df.columns
        assert "Horcruxes Destroyed" in df.columns
        assert "Duration (s)" in df.columns
        assert "Created At" in df.columns

        # Verify data values
        assert df.iloc[0]["Game ID"] == "game-abc"
        assert df.iloc[0]["Winner"] == "voldemort"
        assert df.iloc[0]["Total Turns"] == 25
        assert df.iloc[0]["Horcruxes Destroyed"] == 4
        assert df.iloc[0]["Duration (s)"] == 300.7
        assert df.iloc[0]["Created At"] == "2024-02-20T15:00:00Z"

    @patch("ui.analytics_dashboard.st")
    def test_summary_table_returns_selected_game_id(self, mock_st):
        """Req 10.4: Game selection returns the selected game_id."""
        from ui.analytics_dashboard import _render_game_summary_table

        summaries = [
            _make_game_summary(game_id="game-001"),
            _make_game_summary(game_id="game-002"),
        ]

        mock_st.selectbox.return_value = "game-002"

        result = _render_game_summary_table(summaries)
        assert result == "game-002"

    @patch("ui.analytics_dashboard.st")
    def test_summary_table_multiple_games(self, mock_st):
        """Req 10.2: Multiple games are displayed in the table."""
        from ui.analytics_dashboard import _render_game_summary_table

        summaries = [
            _make_game_summary(game_id="game-001", winner="harry"),
            _make_game_summary(game_id="game-002", winner="voldemort"),
            _make_game_summary(game_id="game-003", winner="harry"),
        ]

        mock_st.selectbox.return_value = "game-001"

        _render_game_summary_table(summaries)

        df = mock_st.dataframe.call_args[0][0]
        assert len(df) == 3
        assert list(df["Game ID"]) == ["game-001", "game-002", "game-003"]


# ---------------------------------------------------------------------------
# Tests for Empty State Messages (Req 10.3, 11.4, 12.5)
# ---------------------------------------------------------------------------


class TestEmptyStateMessages:
    """Tests for empty state messages in the dashboard.

    Validates:
    - Req 10.3: Info message when no completed games available
    - Req 11.4: Info message when turn data unavailable
    - Req 12.5: Info message when insights not available
    """

    @patch("ui.analytics_dashboard._get_analytics_store")
    @patch("ui.analytics_dashboard.st")
    def test_no_completed_games_message(self, mock_st, mock_get_store):
        """Req 10.3: Display info when no completed games available."""
        from ui.analytics_dashboard import render_analytics_dashboard

        mock_store = MagicMock()
        mock_store.list_game_summaries.return_value = []
        mock_get_store.return_value = mock_store

        render_analytics_dashboard()

        # Should show info message about no games
        mock_st.info.assert_called()
        info_msg = mock_st.info.call_args[0][0]
        assert "No completed games" in info_msg or "no completed games" in info_msg.lower()

    @patch("ui.analytics_dashboard.st")
    def test_turn_data_unavailable_message(self, mock_st):
        """Req 11.4: Display info when turn data not available."""
        from ui.analytics_dashboard import _render_turn_details_section

        _render_turn_details_section(None)

        mock_st.info.assert_called_once()
        info_msg = mock_st.info.call_args[0][0]
        assert "not available" in info_msg.lower()

    @patch("ui.analytics_dashboard.st")
    def test_insights_not_available_message(self, mock_st):
        """Req 12.5: Display info when insights not available."""
        from ui.analytics_dashboard import _render_insights_section

        _render_insights_section(None)

        mock_st.info.assert_called()
        info_msg = mock_st.info.call_args[0][0]
        assert "not yet available" in info_msg.lower() or "not available" in info_msg.lower()

    @patch("ui.analytics_dashboard.st")
    def test_insights_empty_dict_message(self, mock_st):
        """Req 12.5: Display info when insights dict is empty."""
        from ui.analytics_dashboard import _render_insights_section

        _render_insights_section({})

        mock_st.info.assert_called()
        info_msg = mock_st.info.call_args[0][0]
        assert "not yet available" in info_msg.lower() or "not available" in info_msg.lower()


# ---------------------------------------------------------------------------
# Tests for Error Message Display on Retrieval Failure (Req 10.5)
# ---------------------------------------------------------------------------


class TestErrorMessageDisplay:
    """Tests for error message display when data retrieval fails.

    Validates Requirement 10.5: Display error message when game data
    could not be loaded and the list area remains empty.
    """

    @patch("ui.analytics_dashboard._get_analytics_store")
    @patch("ui.analytics_dashboard.st")
    def test_error_message_on_summary_retrieval_failure(
        self, mock_st, mock_get_store
    ):
        """Req 10.5: Error message when game summaries fail to load."""
        from ui.analytics_dashboard import render_analytics_dashboard

        mock_store = MagicMock()
        mock_store.list_game_summaries.side_effect = RuntimeError(
            "DynamoDB connection failed"
        )
        mock_get_store.return_value = mock_store

        render_analytics_dashboard()

        # Should display error message
        mock_st.error.assert_called_once()
        error_msg = mock_st.error.call_args[0][0]
        assert "Failed to load" in error_msg or "failed" in error_msg.lower()

    @patch("ui.analytics_dashboard._get_analytics_store")
    @patch("ui.analytics_dashboard.st")
    def test_no_dataframe_rendered_on_failure(self, mock_st, mock_get_store):
        """Req 10.5: List area remains empty on retrieval failure."""
        from ui.analytics_dashboard import render_analytics_dashboard

        mock_store = MagicMock()
        mock_store.list_game_summaries.side_effect = RuntimeError("Network error")
        mock_get_store.return_value = mock_store

        render_analytics_dashboard()

        # Should NOT render a dataframe when retrieval fails
        mock_st.dataframe.assert_not_called()

    @patch("ui.analytics_dashboard._get_analytics_store")
    @patch("ui.analytics_dashboard.st")
    def test_function_returns_after_error(self, mock_st, mock_get_store):
        """Req 10.5: Dashboard returns early after showing error."""
        from ui.analytics_dashboard import render_analytics_dashboard

        mock_store = MagicMock()
        mock_store.list_game_summaries.side_effect = RuntimeError("Timeout")
        mock_get_store.return_value = mock_store

        render_analytics_dashboard()

        # Should not attempt to render subheader for completed games
        # (it returns early after error)
        subheader_calls = [
            c for c in mock_st.subheader.call_args_list
            if "Completed Games" in str(c)
        ]
        assert len(subheader_calls) == 0


# ---------------------------------------------------------------------------
# Tests for Insights Section Rendering (Req 12.5)
# ---------------------------------------------------------------------------


class TestInsightsSection:
    """Tests for the _render_insights_section function.

    Validates Requirement 12.5: Info message when no insight records available,
    and no broken chart elements rendered.
    """

    @patch("ui.analytics_dashboard.st")
    def test_renders_available_insights(self, mock_st):
        """Insights section renders charts for available insight types."""
        from ui.analytics_dashboard import _render_insights_section

        insights = {
            "agent_efficiency": InsightRecord(
                game_id="game-001",
                insight_type="agent_efficiency",
                payload={
                    "harry_search_efficiency": 0.75,
                    "voldemort_deception_efficiency": 0.5,
                    "harry_tool_utilization": 0.8,
                    "voldemort_tool_utilization": 0.6,
                },
                computed_at="2024-01-15T10:35:00Z",
                ttl=1705312500 + 2592000,
            ),
        }

        # Mock plotly_chart to avoid actual rendering
        _render_insights_section(insights)

        # Should render the subheader
        mock_st.subheader.assert_called_with("📊 Game Insights")
        # Should call plotly_chart for the agent_efficiency chart
        mock_st.plotly_chart.assert_called()

    @patch("ui.analytics_dashboard.st")
    def test_shows_info_for_missing_insight_types(self, mock_st):
        """Req 12.5: Shows info for each missing insight type."""
        from ui.analytics_dashboard import _render_insights_section

        # Only provide one insight type — others should show info messages
        insights = {
            "agent_efficiency": InsightRecord(
                game_id="game-001",
                insight_type="agent_efficiency",
                payload={
                    "harry_search_efficiency": 0.5,
                    "voldemort_deception_efficiency": 0.3,
                    "harry_tool_utilization": 0.7,
                    "voldemort_tool_utilization": 0.4,
                },
                computed_at="2024-01-15T10:35:00Z",
                ttl=1705312500 + 2592000,
            ),
        }

        _render_insights_section(insights)

        # Should show info messages for missing insight types
        info_calls = mock_st.info.call_args_list
        info_messages = [c[0][0] for c in info_calls]

        # Should have info messages for location_heatmap, game_momentum,
        # and tool_effectiveness (3 missing)
        assert len(info_messages) == 3


# ---------------------------------------------------------------------------
# Tests for render_analytics_dashboard main function
# ---------------------------------------------------------------------------


class TestRenderAnalyticsDashboard:
    """Tests for the main render_analytics_dashboard entry point.

    Validates the full rendering flow including game selection and
    detail loading.
    """

    @patch("ui.analytics_dashboard._get_analytics_store")
    @patch("ui.analytics_dashboard.st")
    def test_full_flow_with_games(self, mock_st, mock_get_store):
        """Dashboard loads summaries, allows selection, loads details."""
        from ui.analytics_dashboard import render_analytics_dashboard

        mock_store = MagicMock()
        summaries = [_make_game_summary(game_id="game-001")]
        mock_store.list_game_summaries.return_value = summaries
        mock_store.get_turn_details.return_value = [_make_turn_detail()]
        mock_store.get_insights.return_value = {}
        mock_get_store.return_value = mock_store

        mock_st.selectbox.return_value = "game-001"

        # Mock expander and columns to support turn detail rendering
        mock_expander = MagicMock()
        mock_expander.__enter__ = MagicMock(return_value=mock_expander)
        mock_expander.__exit__ = MagicMock(return_value=False)
        mock_st.expander.return_value = mock_expander

        def columns_side_effect(spec):
            n = len(spec) if isinstance(spec, list) else spec
            cols = []
            for _ in range(n):
                col = MagicMock()
                col.__enter__ = MagicMock(return_value=col)
                col.__exit__ = MagicMock(return_value=False)
                cols.append(col)
            return cols

        mock_st.columns.side_effect = columns_side_effect

        render_analytics_dashboard()

        # Should load summaries
        mock_store.list_game_summaries.assert_called_once_with(limit=100)
        # Should load turn details for selected game
        mock_store.get_turn_details.assert_called_once_with("game-001")
        # Should load insights for selected game
        mock_store.get_insights.assert_called_once_with("game-001")

    @patch("ui.analytics_dashboard._get_analytics_store")
    @patch("ui.analytics_dashboard.st")
    def test_header_always_rendered(self, mock_st, mock_get_store):
        """Dashboard always renders the header regardless of data state."""
        from ui.analytics_dashboard import render_analytics_dashboard

        mock_store = MagicMock()
        mock_store.list_game_summaries.return_value = []
        mock_get_store.return_value = mock_store

        render_analytics_dashboard()

        mock_st.header.assert_called_once_with("📈 Analytics Dashboard")

    @patch("ui.analytics_dashboard._get_analytics_store")
    @patch("ui.analytics_dashboard.st")
    def test_selectbox_returns_none_stops_rendering(
        self, mock_st, mock_get_store
    ):
        """When selectbox returns None, no detail loading occurs."""
        from ui.analytics_dashboard import render_analytics_dashboard

        mock_store = MagicMock()
        summaries = [_make_game_summary()]
        mock_store.list_game_summaries.return_value = summaries
        mock_get_store.return_value = mock_store

        mock_st.selectbox.return_value = None

        render_analytics_dashboard()

        # Should NOT attempt to load turn details or insights
        mock_store.get_turn_details.assert_not_called()
        mock_store.get_insights.assert_not_called()
