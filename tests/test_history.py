"""Unit tests for ui.history — Turn History Log rendering."""

from __future__ import annotations

from game_engine.models import ActionRecord, TurnRecord
from ui.history import (
    _action_row_html,
    _agent_color,
    _agent_display_name,
    _format_target,
    _turn_block_html,
    _HARRY_COLOR,
    _VOLDEMORT_COLOR,
)


# ---------------------------------------------------------------------------
# _agent_display_name
# ---------------------------------------------------------------------------

class TestAgentDisplayName:
    def test_harry(self):
        assert _agent_display_name("harry") == "⚡ Harry"

    def test_voldemort(self):
        assert _agent_display_name("voldemort") == "🐍 Voldemort"


# ---------------------------------------------------------------------------
# _agent_color
# ---------------------------------------------------------------------------

class TestAgentColor:
    def test_harry_color(self):
        assert _agent_color("harry") == _HARRY_COLOR

    def test_voldemort_color(self):
        assert _agent_color("voldemort") == _VOLDEMORT_COLOR


# ---------------------------------------------------------------------------
# _format_target
# ---------------------------------------------------------------------------

class TestFormatTarget:
    def test_single_target(self):
        action = ActionRecord(agent="harry", action_type="search",
                              target_location="Hogwarts", outcome="positive")
        assert _format_target(action) == "Hogwarts"

    def test_multiple_targets(self):
        action = ActionRecord(agent="voldemort", action_type="tool",
                              tool_name="draco",
                              target_locations=["Hogwarts", "Diagon Alley"],
                              outcome="deployed")
        assert _format_target(action) == "Hogwarts, Diagon Alley"

    def test_no_target(self):
        action = ActionRecord(agent="harry", action_type="tool",
                              tool_name="hermione", outcome="null")
        assert _format_target(action) == "—"


# ---------------------------------------------------------------------------
# _action_row_html
# ---------------------------------------------------------------------------

class TestActionRowHtml:
    def test_harry_search_contains_agent_and_color(self):
        action = ActionRecord(agent="harry", action_type="search",
                              target_location="Hogwarts", outcome="positive")
        html = _action_row_html(action)
        assert _HARRY_COLOR in html
        assert "⚡ Harry" in html
        assert "search" in html
        assert "Hogwarts" in html
        assert "positive" in html

    def test_voldemort_tool_shows_tool_name(self):
        action = ActionRecord(agent="voldemort", action_type="tool",
                              tool_name="snape",
                              outcome="revealed",
                              details="Hogwarts (0.42)")
        html = _action_row_html(action)
        assert _VOLDEMORT_COLOR in html
        assert "snape" in html
        assert "revealed" in html
        assert "Hogwarts (0.42)" in html

    def test_non_tool_action_no_italic_tool_name(self):
        action = ActionRecord(agent="harry", action_type="destroy",
                              target_location="Hogwarts", outcome="destroyed")
        html = _action_row_html(action)
        assert "font-style:italic" not in html


# ---------------------------------------------------------------------------
# _turn_block_html
# ---------------------------------------------------------------------------

class TestTurnBlockHtml:
    def test_turn_header_present(self):
        turn = TurnRecord(turn_number=3)
        html = _turn_block_html(turn)
        assert "Turn 3" in html

    def test_empty_turn_shows_no_actions(self):
        turn = TurnRecord(turn_number=1)
        html = _turn_block_html(turn)
        assert "No actions recorded" in html

    def test_turn_with_actions(self):
        harry_action = ActionRecord(agent="harry", action_type="search",
                                    target_location="Hogwarts",
                                    outcome="negative")
        voldemort_action = ActionRecord(agent="voldemort",
                                        action_type="relocate",
                                        target_location="Diagon Alley",
                                        outcome="moved")
        turn = TurnRecord(turn_number=5,
                          harry_actions=[harry_action],
                          voldemort_actions=[voldemort_action])
        html = _turn_block_html(turn)
        assert "Turn 5" in html
        assert "⚡ Harry" in html
        assert "🐍 Voldemort" in html
        assert "Hogwarts" in html
        assert "Diagon Alley" in html
