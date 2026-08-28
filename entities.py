# -*- coding: utf-8 -*-
"""
entities.py
Agent classes: Channel, Subscriber, Regulator, StrategicRegulator.
"""

from __future__ import annotations
import numpy as np


class Channel:
    """A Telegram channel administrator agent."""

    __slots__ = (
        "id", "orientation", "n_subscribers_target", "subscribers",
        "delta", "normative_concerns", "is_sensitive_post",
        "banned_until", "history_posts", "history_detected",
    )

    def __init__(self, channel_id: int, orientation: float,
                 delta: float, normative_concerns: float):
        self.id = channel_id
        self.orientation = orientation
        self.subscribers: set[int] = set()
        self.delta = delta
        self.normative_concerns = normative_concerns
        self.is_sensitive_post = False
        self.banned_until = -1
        self.history_posts = []
        self.history_detected = []

    @property
    def n_subscribers(self) -> int:
        return len(self.subscribers)

    def is_banned(self, current_round: int) -> bool:
        return current_round <= self.banned_until


class Subscriber:
    """A subscriber agent choosing channels by political proximity."""

    __slots__ = ("id", "orientation", "subscriptions")

    def __init__(self, subscriber_id: int, orientation: float):
        self.id = subscriber_id
        self.orientation = orientation
        self.subscriptions: set[int] = set()


class Regulator:
    """Mechanical regulator: fixed detection probability, no strategic effort."""

    def __init__(self, sees_network: bool = False):
        self.sees_network = sees_network
        self.total_bans = 0

    def decide_bans(self, sensitive_channel_ids: np.ndarray,
                     detect_probs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Bernoulli ban decision per sensitive-posting channel."""
        draws = rng.random(len(sensitive_channel_ids))
        banned_mask = draws < detect_probs
        self.total_bans += int(banned_mask.sum())
        return banned_mask

    @property
    def effort(self) -> float:
        return 1.0

    def update_effort(self, prev_round_stats: dict | None) -> None:
        return


class StrategicRegulator(Regulator):
    """
    Regulator choosing a monitoring-effort level each round via a myopic
    best response to a quadratic-cost objective (catch benefit minus
    monitoring cost minus overreach cost), with partial-adjustment
    smoothing to avoid cobweb-style oscillation.
    """

    def __init__(self, catch_benefit: float, monitoring_cost: float,
                 overreach_cost: float, initial_effort: float = 1.0,
                 sees_network: bool = False, smoothing: float = 0.85):
        super().__init__(sees_network=sees_network)
        self.catch_benefit = catch_benefit
        self.monitoring_cost = monitoring_cost
        self.overreach_cost = overreach_cost
        self.smoothing = smoothing
        self._effort = initial_effort
        self.effort_history: list[float] = [initial_effort]
        self.target_effort_history: list[float] = [initial_effort]

    @property
    def effort(self) -> float:
        return self._effort

    def update_effort(self, prev_round_stats: dict | None) -> None:
        """Update effort toward the myopic best response, smoothed."""
        if prev_round_stats is None:
            return
        n_sens_prev = prev_round_stats.get("n_sensitive_posts", 0)
        numerator = n_sens_prev * self.catch_benefit - self.overreach_cost
        denom = 2.0 * self.monitoring_cost
        e_star = numerator / denom if denom > 0 else 0.0
        e_star = float(np.clip(e_star, 0.0, 1.0))
        self.target_effort_history.append(e_star)

        self._effort = self.smoothing * self._effort + (1.0 - self.smoothing) * e_star
        self.effort_history.append(self._effort)
