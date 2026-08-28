# -*- coding: utf-8 -*-
"""
config.py
All model parameters in one place, as a dataclass, for easy sweeping in
sensitivity analysis without touching model code.
"""

from dataclasses import dataclass


@dataclass
class ModelConfig:
    """Central configuration object for the Telegram ABM."""

    n_channels: int = 100
    n_subscribers: int = 5000
    n_rounds: int = 500

    political_mean: float = 0.0
    political_variance: float = 3.0

    @property
    def political_std(self) -> float:
        """Standard deviation implied by political_variance."""
        return self.political_variance ** 0.5

    min_channels_per_subscriber: int = 1
    max_channels_per_subscriber: int = 10

    target_repost_edges: int = 400
    repost_intensity_scale: float = 1.2

    initial_sensitive_prob: float = 0.3
    choice_scale: float = 1.0

    centrality_measure: str = "pagerank"
    recompute_centrality_each_round: bool = False

    detect_prob_transform: str = "raw_product"
    detect_logistic_k: float = 15.0

    sensitive_bonus_sign: int = +1

    delta_mean: float = 0.7
    delta_std: float = 0.1

    normative_concerns_mean: float = 0.5
    normative_concerns_std: float = 0.2

    regulator_sees_network: bool = False

    regulator_mode: str = "mechanical"
    regulator_catch_benefit: float = 1.0
    regulator_monitoring_cost: float = 40.0
    regulator_overreach_cost: float = 2.0
    regulator_initial_effort: float = 1.0
    regulator_effort_smoothing: float = 0.85

    ban_duration: int = 20

    enable_subscriber_migration: bool = True

    enable_cluster_boost: bool = False
    n_latent_clusters: int = 4
    cluster_boost_factor: float = 2.0

    random_seed: int = 42
