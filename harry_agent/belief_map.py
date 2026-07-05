"""Bayesian belief map manager for the Harry Agent.

Maintains a probability distribution over all game locations representing
Harry's estimated likelihood that each location contains a Horcrux.
Supports Bayesian updates from search signals, Dumbledore cluster scans,
and Hermione relocation analysis, plus epsilon-greedy target selection.

Requirements: 1.3, 3.2, 3.3, 3.5, 13.3, 13.4, 14.3
"""

from __future__ import annotations

import random
from typing import Optional

from game_engine.models import Signal


class BeliefMapManager:
    """Manages Bayesian belief updates for Harry's search strategy.

    The belief map is a probability distribution ``{location_name: float}``
    that sums to 1.0.  Each update applies Bayes' rule and re-normalizes.

    Parameters
    ----------
    locations:
        List of location names to track.  The initial distribution is
        uniform across all locations.
    """

    def __init__(self, locations: list[str]) -> None:
        if not locations:
            raise ValueError("Cannot create a belief map with zero locations.")
        n = len(locations)
        self.beliefs: dict[str, float] = {loc: 1.0 / n for loc in locations}

    # ------------------------------------------------------------------
    # Bayesian updates
    # ------------------------------------------------------------------

    def update_on_signal(
        self,
        location: str,
        signal: Signal,
        true_positive_rate: float = 0.9,
        false_positive_rate: float = 0.3,
    ) -> None:
        """Apply a Bayesian update after a search action at *location*.

        Uses the likelihood model:

        * ``P(positive | horcrux)  = true_positive_rate``
        * ``P(positive | ¬horcrux) = false_positive_rate``

        For a **positive** signal the posterior is proportional to
        ``P(signal|H) * P(H)`` where ``P(signal|H) = true_positive_rate``
        for the searched location and ``false_positive_rate`` for all others.

        For a **negative** signal the likelihoods are inverted:
        ``1 - true_positive_rate`` for the searched location and
        ``1 - false_positive_rate`` for all others.

        After the update the distribution is re-normalized.

        Requirements: 3.2
        """
        if location not in self.beliefs:
            return

        # New signal types: set probability to 0 and renormalize.
        if signal in (Signal.DESTROYED, Signal.AUTO_CLEARED):
            self.beliefs[location] = 0.0
            self.normalize()
            return

        if signal == Signal.DECOY_DETECTED:
            # Confirmed decoy — no Horcrux info, set near-zero.
            self.beliefs[location] = 0.0
            self.normalize()
            return

        if signal == Signal.POSITIVE:
            likelihood_target = true_positive_rate
            likelihood_other = false_positive_rate
        else:
            likelihood_target = 1.0 - true_positive_rate
            likelihood_other = 1.0 - false_positive_rate

        for loc in self.beliefs:
            if loc == location:
                self.beliefs[loc] *= likelihood_target
            else:
                self.beliefs[loc] *= likelihood_other

        self.normalize()

    def update_on_cluster_signal(
        self,
        cluster: list[str],
        signal: bool,
    ) -> None:
        """Update beliefs for a Dumbledore cluster scan result.

        A **positive** cluster signal means at least one Horcrux exists
        within the cluster of (typically 3) locations.  We increase the
        probability for all cluster locations proportionally and decrease
        for non-cluster locations.

        A **negative** cluster signal means no Horcrux is in the cluster,
        so we decrease cluster probabilities and increase non-cluster ones.

        The update uses a multiplicative factor:
        * Positive: cluster locations × 1.5, others × 0.7
        * Negative: cluster locations × 0.3, others × 1.2

        After the update the distribution is re-normalized.

        Requirements: 13.3, 13.4
        """
        cluster_set = set(cluster)

        if signal:
            factor_in = 1.5
            factor_out = 0.7
        else:
            factor_in = 0.3
            factor_out = 1.2

        for loc in self.beliefs:
            if loc in cluster_set:
                self.beliefs[loc] *= factor_in
            else:
                self.beliefs[loc] *= factor_out

        self.normalize()

    def set_max_probability(self, location: str) -> None:
        """Set *location* to the maximum probability and re-normalize.

        Used when the Hermione tool reveals a relocation destination.
        The target location receives the current maximum probability value
        (or a boosted value if it is already the max), then the map is
        re-normalized.

        Requirements: 14.3
        """
        if location not in self.beliefs:
            return

        current_max = max(self.beliefs.values())
        # Ensure the target gets a meaningfully high value.
        boosted = max(current_max * 2.0, 0.5)
        self.beliefs[location] = boosted
        self.normalize()

    # ------------------------------------------------------------------
    # Normalization
    # ------------------------------------------------------------------

    def normalize(self) -> None:
        """Ensure all probabilities sum to 1.0.

        If the total is zero (degenerate case), reset to a uniform
        distribution.

        Requirements: 3.3
        """
        total = sum(self.beliefs.values())
        if total <= 0:
            n = len(self.beliefs)
            for loc in self.beliefs:
                self.beliefs[loc] = 1.0 / n
            return

        for loc in self.beliefs:
            self.beliefs[loc] /= total

    # ------------------------------------------------------------------
    # Target selection
    # ------------------------------------------------------------------

    def select_target(self, exploration_factor: float = 0.1) -> str:
        """Select the next search target using epsilon-greedy exploration.

        With probability ``1 - exploration_factor`` the location with the
        highest belief is chosen (ties broken randomly).  With probability
        ``exploration_factor`` a random location is chosen uniformly.

        Requirements: 3.5
        """
        if random.random() < exploration_factor:
            return random.choice(list(self.beliefs.keys()))

        max_prob = max(self.beliefs.values())
        top_locations = [
            loc for loc, prob in self.beliefs.items() if prob == max_prob
        ]
        return random.choice(top_locations)

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, float]:
        """Serialize the belief map to a plain dict for persistence."""
        return dict(self.beliefs)

    @classmethod
    def from_dict(cls, data: dict[str, float]) -> "BeliefMapManager":
        """Deserialize a belief map from a plain dict.

        The dict values are used as-is (no re-normalization) so that
        round-trip fidelity is preserved.
        """
        locations = list(data.keys())
        manager = cls.__new__(cls)
        manager.beliefs = dict(data)
        return manager
