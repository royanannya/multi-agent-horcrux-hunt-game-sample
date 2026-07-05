"""Win/loss evaluation for Horcrux Hunt.

Evaluates terminal conditions (Harry victory, Voldemort victory) and
produces a :class:`GameResult` summary when the game ends.
"""

from __future__ import annotations

from typing import Optional

from game_engine.models import GameResult, GameState


class WinLossEvaluator:
    """Evaluates terminal conditions for a Horcrux Hunt game session.

    The evaluator is stateless — all information comes from the
    :class:`GameState` passed to each method.
    """

    # Required Harry tools for victory.
    REQUIRED_HARRY_TOOLS = {"dumbledore", "hermione", "ron", "neville"}

    def check_harry_victory(self, state: GameState) -> bool:
        """Return ``True`` if all horcruxes have been destroyed.

        Harry wins when all 7 horcruxes are destroyed. The game tracks
        whether all tools were used (harry_tools_used) for scoring purposes,
        but it does not block victory — preventing deadlocks where all
        horcruxes are destroyed but the game can't end.

        Requirements: 7.1
        """
        return len(state.destroyed_horcruxes) >= state.config.num_horcruxes

    def check_voldemort_victory(self, state: GameState) -> bool:
        """Return ``True`` if the turn limit has been reached with horcruxes remaining.

        Voldemort wins when ``turn_number >= max_turns`` and at least one
        horcrux has not been destroyed.

        Requirements: 7.2
        """
        all_destroyed = len(state.destroyed_horcruxes) >= state.config.num_horcruxes
        return state.turn_number >= state.max_turns and not all_destroyed

    def get_game_result(self, state: GameState) -> Optional[GameResult]:
        """Return a :class:`GameResult` if the game has reached a terminal state.

        Checks Harry victory first (higher priority — if the last horcrux
        is destroyed on the final turn, Harry wins).  Returns ``None`` if
        the game should continue.

        Requirements: 7.3, 7.4
        """
        total_decoys_deployed = state.total_decoys_deployed
        horcruxes_destroyed = len(state.destroyed_horcruxes)

        if self.check_harry_victory(state):
            return GameResult(
                winner="harry",
                total_turns=state.turn_number,
                horcruxes_destroyed=horcruxes_destroyed,
                decoys_deployed=total_decoys_deployed,
                summary=(
                    f"Harry destroyed all {state.config.num_horcruxes} horcruxes "
                    f"in {state.turn_number} turn(s). Harry wins!"
                ),
            )

        if self.check_voldemort_victory(state):
            remaining = state.config.num_horcruxes - horcruxes_destroyed
            return GameResult(
                winner="voldemort",
                total_turns=state.turn_number,
                horcruxes_destroyed=horcruxes_destroyed,
                decoys_deployed=total_decoys_deployed,
                summary=(
                    f"Turn limit ({state.max_turns}) reached with "
                    f"{remaining} horcrux(es) remaining. Voldemort wins!"
                ),
            )

        return None
