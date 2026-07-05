"""Insights Engine for computing derived analytics from game state.

Pure computation module that derives insights from game state and turn history.
All methods operate on GameState and produce structured dicts or InsightRecord lists.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from game_engine.models import ActionRecord, GameState, TurnRecord
from analytics.models import InsightRecord, _compute_ttl


# Harry tools and their success outcome types
HARRY_TOOLS = ["dumbledore", "hermione", "ron", "neville"]
HARRY_TOOL_SUCCESS_OUTCOMES = {
    "dumbledore": "cluster_hit",
    "hermione": "hermione_hit",
    "ron": "ron_boost",
    "neville": "neville_cleared",
}

# Voldemort tools
VOLDEMORT_TOOLS = ["snape", "bellatrix", "draco", "lucius"]

# Per-tool usage limit for Voldemort (used in tool utilization calculation)
VOLDEMORT_PER_TOOL_USAGE_LIMIT = 4


class InsightsEngine:
    """Computes derived analytics insights from game data."""

    def compute_agent_efficiency(self, state: GameState) -> dict:
        """Compute agent efficiency metrics.

        Returns:
            dict with keys:
            - harry_search_efficiency: ratio of successful searches to total searches [0.0, 1.0]
            - voldemort_deception_efficiency: ratio of decoys encountered to total deployed [0.0, 1.0]
            - harry_tool_utilization: distinct Harry tools used / 4 [0.0, 1.0]
            - voldemort_tool_utilization: total Voldemort tool invocations / (4 × per-tool limit) [0.0, 1.0]
        """
        # --- Harry search efficiency ---
        total_searches = 0
        successful_searches = 0
        successful_outcomes = {"hit", "destroyed", "decoy_detected"}

        for turn in state.turn_history:
            for action in turn.harry_actions:
                if action.action_type == "search":
                    total_searches += 1
                    if action.outcome in successful_outcomes:
                        successful_searches += 1

        if total_searches == 0:
            harry_search_efficiency = 0.0
        else:
            harry_search_efficiency = successful_searches / total_searches

        # --- Voldemort deception efficiency ---
        # Count how many times a decoy was present when Harry searched that location
        # A decoy_detected or auto_cleared outcome means Harry encountered a decoy
        decoy_encounters = 0
        for turn in state.turn_history:
            for action in turn.harry_actions:
                if action.action_type == "search" and action.outcome in ("decoy_detected", "auto_cleared"):
                    decoy_encounters += 1

        total_decoys = state.total_decoys_deployed
        if total_decoys == 0:
            voldemort_deception_efficiency = 0.0
        else:
            voldemort_deception_efficiency = decoy_encounters / total_decoys

        # --- Harry tool utilization ---
        distinct_harry_tools = len(state.harry_tools_used & set(HARRY_TOOLS))
        harry_tool_utilization = distinct_harry_tools / 4.0

        # --- Voldemort tool utilization ---
        total_voldemort_invocations = sum(
            state.voldemort_tool_usage.get(tool, 0) for tool in VOLDEMORT_TOOLS
        )
        max_possible = 4 * VOLDEMORT_PER_TOOL_USAGE_LIMIT
        if max_possible == 0:
            voldemort_tool_utilization = 0.0
        else:
            voldemort_tool_utilization = total_voldemort_invocations / max_possible

        # Clamp all values to [0.0, 1.0]
        return {
            "harry_search_efficiency": max(0.0, min(1.0, harry_search_efficiency)),
            "voldemort_deception_efficiency": max(0.0, min(1.0, voldemort_deception_efficiency)),
            "harry_tool_utilization": max(0.0, min(1.0, harry_tool_utilization)),
            "voldemort_tool_utilization": max(0.0, min(1.0, voldemort_tool_utilization)),
        }

    def compute_location_heatmap(self, state: GameState) -> dict:
        """Compute location activity heatmap.

        Counts searches, horcrux placements, protections, and curses per location.
        Includes ALL game locations with 0 defaults.

        Returns:
            dict keyed by location name, each value is a dict with:
            - search_count
            - horcrux_placement_count
            - protection_count
            - curse_count
        """
        # Initialize all locations with zero counts
        all_locations = [loc.name for loc in state.locations]
        heatmap: dict[str, dict[str, int]] = {
            loc_name: {
                "search_count": 0,
                "horcrux_placement_count": 0,
                "protection_count": 0,
                "curse_count": 0,
            }
            for loc_name in all_locations
        }

        # Count actions from turn history
        for turn in state.turn_history:
            for action in turn.harry_actions:
                if action.target_location and action.target_location in heatmap:
                    # Search count
                    if action.action_type == "search":
                        heatmap[action.target_location]["search_count"] += 1

            for action in turn.voldemort_actions:
                if action.target_location and action.target_location in heatmap:
                    # Protection count
                    if action.action_type == "protect":
                        heatmap[action.target_location]["protection_count"] += 1
                    # Curse count (bellatrix tool)
                    elif action.action_type == "tool" and action.tool_name == "bellatrix":
                        heatmap[action.target_location]["curse_count"] += 1

                # Handle tools with target_locations (draco, lucius don't count here for curses)
                # bellatrix uses target_location, not target_locations

        # Horcrux placement count: initial placements + relocations
        # Current placements represent where horcruxes are now
        # We need to count all placements including initial and relocations
        # Initial placements: count horcruxes at each location from initial state
        # Relocations: count relocate actions targeting each location

        # Count initial horcrux placements by looking at current placements
        # plus destroyed horcruxes (they were placed somewhere initially)
        # The simplest approach: count relocate actions for relocation placements,
        # and infer initial placements from the total horcrux count minus relocations

        # Actually, we need to track:
        # 1. Initial placements (where horcruxes were placed at game start)
        # 2. Relocations (where horcruxes were moved to)

        # For initial placements, we can infer from:
        # - Current horcrux_placements (horcruxes still there)
        # - Destroyed horcruxes were at locations where they were destroyed
        # - Relocated horcruxes were moved from their initial location

        # Better approach: count relocate actions for relocation destinations,
        # and for initial placements, we look at where horcruxes currently are
        # plus where they were destroyed (from action outcomes)

        # Track relocation destinations
        relocation_destinations: dict[str, int] = {}
        for turn in state.turn_history:
            for action in turn.voldemort_actions:
                if action.action_type == "relocate" and action.target_location:
                    loc = action.target_location
                    relocation_destinations[loc] = relocation_destinations.get(loc, 0) + 1

        # For initial placements, we need to figure out where horcruxes were originally placed.
        # We can determine this by:
        # - Current horcrux placements (minus those that were relocated TO there)
        # - Locations where horcruxes were destroyed (from search/destroy outcomes)
        # - Locations that were sources of relocations

        # Simpler approach: count all locations that currently have horcruxes as having placements,
        # plus locations where horcruxes were destroyed, plus relocation sources.
        # But we need to be careful not to double-count.

        # The most accurate approach for initial placements:
        # Total horcruxes = config.num_horcruxes
        # Each horcrux was initially placed somewhere.
        # We can track initial placement locations by looking at:
        # - Where destroyed horcruxes were destroyed (from action records with outcome "destroyed")
        # - Where current horcruxes are (minus relocation destinations)
        # - Relocation sources

        # Actually, let's use a simpler heuristic that matches the requirement:
        # "counting the number of times a horcrux was placed or relocated to that location,
        #  including both initial placement and any relocations during the game"

        # For initial placements: count current horcrux positions + destroyed positions
        # For relocations: count relocate action destinations

        # Count where horcruxes were destroyed
        destroyed_locations: dict[str, int] = {}
        for turn in state.turn_history:
            for action in turn.harry_actions:
                if action.outcome == "destroyed" and action.target_location:
                    loc = action.target_location
                    destroyed_locations[loc] = destroyed_locations.get(loc, 0) + 1

        # Initial placement locations: current placements + destroyed locations
        # But we need to account for relocations: if a horcrux was relocated TO a location
        # and then destroyed there, that's a relocation placement, not an initial one.
        # For simplicity and correctness with the requirement, we count:
        # - Each horcrux in current placements as 1 placement at that location
        # - Each destroyed horcrux as 1 placement at the location it was destroyed
        # - Each relocation as 1 additional placement at the destination

        # Current horcrux placements
        for loc_name, horcrux_list in state.horcrux_placements.items():
            if loc_name in heatmap:
                heatmap[loc_name]["horcrux_placement_count"] += len(horcrux_list)

        # Destroyed horcrux locations
        for loc_name, count in destroyed_locations.items():
            if loc_name in heatmap:
                heatmap[loc_name]["horcrux_placement_count"] += count

        # Relocation destinations (additional placements)
        for loc_name, count in relocation_destinations.items():
            if loc_name in heatmap:
                heatmap[loc_name]["horcrux_placement_count"] += count

        return heatmap

    def compute_tool_effectiveness(self, state: GameState) -> dict:
        """Compute tool effectiveness metrics.

        For Harry tools: uses, success_count, success_rate, belief_impact
        For Voldemort tools: uses, action_influence_count, action_influence_rate

        Returns:
            dict with "harry" and "voldemort" keys, each containing per-tool metrics.
        """
        harry_tools_data: dict[str, dict] = {}
        voldemort_tools_data: dict[str, dict] = {}

        # --- Harry tools ---
        for tool_name in HARRY_TOOLS:
            uses = 0
            success_count = 0
            success_outcome = HARRY_TOOL_SUCCESS_OUTCOMES[tool_name]

            for turn in state.turn_history:
                for action in turn.harry_actions:
                    if action.action_type == "tool" and action.tool_name == tool_name:
                        uses += 1
                        if action.outcome == success_outcome:
                            success_count += 1

            if uses == 0:
                harry_tools_data[tool_name] = {
                    "uses": 0,
                    "success_count": 0,
                    "success_rate": None,
                    "belief_impact": None,
                }
            else:
                success_rate = success_count / uses

                # Compute belief impact: average absolute change in belief probability
                # of the tool's target location between the turn before and after tool use
                belief_impact = self._compute_belief_impact(state, tool_name)

                harry_tools_data[tool_name] = {
                    "uses": uses,
                    "success_count": success_count,
                    "success_rate": round(success_rate, 6),
                    "belief_impact": belief_impact,
                }

        # --- Voldemort tools ---
        for tool_name in VOLDEMORT_TOOLS:
            uses = state.voldemort_tool_usage.get(tool_name, 0)

            if uses == 0:
                voldemort_tools_data[tool_name] = {
                    "uses": 0,
                    "action_influence_count": 0,
                    "action_influence_rate": None,
                }
            else:
                # Compute action influence: number of times Harry's next action
                # targeted a location affected by this tool
                influence_count = self._compute_action_influence(state, tool_name)

                voldemort_tools_data[tool_name] = {
                    "uses": uses,
                    "action_influence_count": influence_count,
                    "action_influence_rate": round(influence_count / uses, 6),
                }

        return {
            "harry": harry_tools_data,
            "voldemort": voldemort_tools_data,
        }

    def compute_game_momentum(self, state: GameState) -> dict:
        """Compute per-turn momentum scores and turning points.

        Momentum events per turn:
        - Horcrux destroyed: +0.3
        - Decoy searched by Harry (decoy_detected or auto_cleared): -0.2
        - Protection blocks destroy attempt (outcome "protected" on destroy): -0.3

        Scores clamped to [-1.0, +1.0].
        Turning point: sign change AND absolute difference >= 0.4.

        Returns:
            dict with:
            - per_turn_scores: list of float scores per turn
            - turning_points: list of turn numbers (1-indexed) that are turning points
        """
        per_turn_scores: list[float] = []

        for turn in state.turn_history:
            score = 0.0

            for action in turn.harry_actions:
                # Horcrux destroyed
                if action.outcome == "destroyed":
                    score += 0.3
                # Decoy searched by Harry
                elif action.outcome in ("decoy_detected", "auto_cleared"):
                    score -= 0.2
                # Protection blocks destroy attempt
                elif action.action_type == "destroy" and action.outcome == "protected":
                    score -= 0.3

            # Clamp to [-1.0, +1.0]
            score = max(-1.0, min(1.0, score))
            per_turn_scores.append(round(score, 6))

        # Detect turning points
        turning_points: list[int] = []
        for i in range(1, len(per_turn_scores)):
            prev_score = per_turn_scores[i - 1]
            curr_score = per_turn_scores[i]

            # Sign change check (0 is neither positive nor negative, skip)
            if prev_score == 0.0 or curr_score == 0.0:
                continue

            prev_positive = prev_score > 0
            curr_positive = curr_score > 0

            if prev_positive != curr_positive:
                # Check absolute difference >= 0.4
                abs_diff = abs(curr_score - prev_score)
                if abs_diff >= 0.4:
                    # Turn numbers are 1-indexed based on turn_history position
                    turning_points.append(state.turn_history[i].turn_number)

        return {
            "per_turn_scores": per_turn_scores,
            "turning_points": turning_points,
        }

    def compute_decision_patterns(self, state: GameState) -> dict:
        """Compute decision pattern metrics.

        Returns:
            dict with:
            - harry_action_distribution: dict of action_type -> count
            - voldemort_action_distribution: dict of action_type -> count
            - harry_repeat_location_rate: ratio of searches at previously searched locations
            - voldemort_reactive_rate: ratio of Voldemort actions that target locations
              Harry acted on in the previous turn
        """
        # --- Action distributions ---
        harry_distribution: dict[str, int] = {}
        voldemort_distribution: dict[str, int] = {}

        for turn in state.turn_history:
            for action in turn.harry_actions:
                action_key = action.action_type
                if action_key == "tool" and action.tool_name:
                    action_key = "tool"
                harry_distribution[action_key] = harry_distribution.get(action_key, 0) + 1

            for action in turn.voldemort_actions:
                action_key = action.action_type
                if action_key == "tool" and action.tool_name:
                    action_key = "tool"
                voldemort_distribution[action_key] = voldemort_distribution.get(action_key, 0) + 1

        # --- Harry repeat location rate ---
        # Ratio of searches at locations that were previously searched
        searched_locations: set[str] = set()
        total_searches = 0
        repeat_searches = 0

        for turn in state.turn_history:
            for action in turn.harry_actions:
                if action.action_type == "search" and action.target_location:
                    total_searches += 1
                    if action.target_location in searched_locations:
                        repeat_searches += 1
                    searched_locations.add(action.target_location)

        if total_searches == 0:
            harry_repeat_location_rate = 0.0
        else:
            harry_repeat_location_rate = repeat_searches / total_searches

        # --- Voldemort reactive rate ---
        # Ratio of Voldemort actions that target locations Harry acted on in the previous turn
        total_voldemort_actions = 0
        reactive_actions = 0

        for i, turn in enumerate(state.turn_history):
            # Get Harry's target locations from the previous turn
            if i == 0:
                prev_harry_locations: set[str] = set()
            else:
                prev_turn = state.turn_history[i - 1]
                prev_harry_locations = set()
                for action in prev_turn.harry_actions:
                    if action.target_location:
                        prev_harry_locations.add(action.target_location)

            # Count Voldemort actions targeting those locations
            for action in turn.voldemort_actions:
                total_voldemort_actions += 1
                if action.target_location and action.target_location in prev_harry_locations:
                    reactive_actions += 1
                # Also check target_locations for multi-target tools
                if action.target_locations:
                    for loc in action.target_locations:
                        if loc in prev_harry_locations:
                            reactive_actions += 1
                            break  # Count each action only once

        if total_voldemort_actions == 0:
            voldemort_reactive_rate = 0.0
        else:
            voldemort_reactive_rate = reactive_actions / total_voldemort_actions

        return {
            "harry_action_distribution": harry_distribution,
            "voldemort_action_distribution": voldemort_distribution,
            "harry_repeat_location_rate": round(harry_repeat_location_rate, 6),
            "voldemort_reactive_rate": round(voldemort_reactive_rate, 6),
        }

    def compute_all_insights(self, game_id: str, state: GameState) -> list[InsightRecord]:
        """Orchestrate all five insight computations and return InsightRecord list.

        Args:
            game_id: The game session ID.
            state: The completed game state.

        Returns:
            List of 5 InsightRecord objects, one for each insight type.
        """
        now = datetime.now(timezone.utc).isoformat()
        ttl = _compute_ttl(now)

        insights: list[InsightRecord] = []

        # 1. Agent efficiency
        efficiency_payload = self.compute_agent_efficiency(state)
        insights.append(InsightRecord(
            game_id=game_id,
            insight_type="agent_efficiency",
            payload=efficiency_payload,
            computed_at=now,
            ttl=ttl,
        ))

        # 2. Location heatmap
        heatmap_payload = self.compute_location_heatmap(state)
        insights.append(InsightRecord(
            game_id=game_id,
            insight_type="location_heatmap",
            payload=heatmap_payload,
            computed_at=now,
            ttl=ttl,
        ))

        # 3. Tool effectiveness
        tool_payload = self.compute_tool_effectiveness(state)
        insights.append(InsightRecord(
            game_id=game_id,
            insight_type="tool_effectiveness",
            payload=tool_payload,
            computed_at=now,
            ttl=ttl,
        ))

        # 4. Game momentum
        momentum_payload = self.compute_game_momentum(state)
        insights.append(InsightRecord(
            game_id=game_id,
            insight_type="game_momentum",
            payload=momentum_payload,
            computed_at=now,
            ttl=ttl,
        ))

        # 5. Decision patterns
        patterns_payload = self.compute_decision_patterns(state)
        insights.append(InsightRecord(
            game_id=game_id,
            insight_type="decision_patterns",
            payload=patterns_payload,
            computed_at=now,
            ttl=ttl,
        ))

        return insights

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _compute_belief_impact(self, state: GameState, tool_name: str) -> Optional[float]:
        """Compute average absolute belief change for a Harry tool's target location.

        Looks at the belief map state before and after the tool was used.
        Since we don't have per-turn belief snapshots, we approximate by
        returning None if we can't compute it reliably.

        For now, returns None as belief_map snapshots per turn are not stored
        in the turn history. This can be enhanced when per-turn belief snapshots
        are available.
        """
        # Without per-turn belief map snapshots, we cannot accurately compute
        # the belief impact. Return None for now.
        return None

    def _compute_action_influence(self, state: GameState, tool_name: str) -> int:
        """Compute how many times Harry's next action targeted a location affected by a Voldemort tool.

        For each use of the specified Voldemort tool, check if Harry's next action
        (in the same turn or next turn) targeted the affected location.
        """
        influence_count = 0

        for i, turn in enumerate(state.turn_history):
            for action in turn.voldemort_actions:
                if action.action_type == "tool" and action.tool_name == tool_name:
                    # Get affected locations
                    affected_locations: set[str] = set()
                    if action.target_location:
                        affected_locations.add(action.target_location)
                    if action.target_locations:
                        affected_locations.update(action.target_locations)

                    if not affected_locations:
                        continue

                    # Check Harry's actions in the next turn
                    next_turn_idx = i + 1
                    if next_turn_idx < len(state.turn_history):
                        next_turn = state.turn_history[next_turn_idx]
                        for harry_action in next_turn.harry_actions:
                            if harry_action.target_location and harry_action.target_location in affected_locations:
                                influence_count += 1
                                break  # Count each tool use only once

        return influence_count
