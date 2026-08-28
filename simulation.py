# -*- coding: utf-8 -*-
"""
simulation.py
Orchestrates the model: initialization and the round-by-round scheduling
of posting decisions, regulator action, and subscriber migration.
"""

from __future__ import annotations
import numpy as np
import networkx as nx

from config import ModelConfig
from entities import Channel, Subscriber, Regulator, StrategicRegulator
from network_generation import (
    build_channels, build_subscribers, assign_subscriptions,
    build_repost_network, compute_centrality, build_repost_neighborhood,
)
from payoffs import (
    compute_detect_probs, expected_gains_all_channels, compute_migration_matrices,
    compute_payoffs_all, choose_post_type_all, compute_oppose,
)


class SimulationResult:
    """Container for round-level metrics and final model state."""

    def __init__(self):
        self.round_metrics: list[dict] = []
        self.final_channels: list[Channel] = []
        self.repost_graph: nx.DiGraph | None = None
        self.latent_cluster_labels: np.ndarray | None = None
        self.regulator = None

    def to_records(self):
        return self.round_metrics


class Simulation:
    """
    Runs the full model. Subscriptions are stored as a dense NumPy matrix
    (subscribers x channels) rather than Python sets, enabling fully
    vectorized payoff and migration computation across all channels per
    round.
    """

    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.random_seed)

        self.channels: list[Channel] = build_channels(cfg, self.rng)
        self.subscribers: list[Subscriber] = build_subscribers(cfg, self.rng)
        assign_subscriptions(self.subscribers, self.channels, cfg, self.rng)

        self.channels_by_id = {c.id: c for c in self.channels}
        self.n_channels = cfg.n_channels
        self.n_subscribers = cfg.n_subscribers

        self.subs = np.zeros((self.n_subscribers, self.n_channels), dtype=np.float64)
        for s in self.subscribers:
            if s.subscriptions:
                self.subs[s.id, list(s.subscriptions)] = 1.0
        self.channel_sizes = self.subs.sum(axis=0)

        self.delta_arr = np.array([c.delta for c in self.channels])
        self.oppose_arr = np.array([compute_oppose(c) for c in self.channels])
        self.normative_arr = np.array([c.normative_concerns for c in self.channels])

        self.repost_graph, self.latent_cluster_labels = build_repost_network(
            self.channels, cfg, self.rng
        )
        self.neighborhood = build_repost_neighborhood(self.repost_graph)
        self.static_adj = np.zeros((self.n_channels, self.n_channels), dtype=bool)
        for a, neighbors in self.neighborhood.items():
            for b in neighbors:
                self.static_adj[a, b] = True

        self.centrality = compute_centrality(self.repost_graph, cfg)

        if cfg.regulator_mode == "strategic":
            self.regulator = StrategicRegulator(
                catch_benefit=cfg.regulator_catch_benefit,
                monitoring_cost=cfg.regulator_monitoring_cost,
                overreach_cost=cfg.regulator_overreach_cost,
                initial_effort=cfg.regulator_initial_effort,
                sees_network=cfg.regulator_sees_network,
                smoothing=cfg.regulator_effort_smoothing,
            )
        elif cfg.regulator_mode == "mechanical":
            self.regulator = Regulator(sees_network=cfg.regulator_sees_network)
        else:
            raise ValueError(f"Unknown regulator_mode: {cfg.regulator_mode}")

        init_draws = self.rng.random(cfg.n_channels)
        for c, d in zip(self.channels, init_draws):
            c.is_sensitive_post = bool(d < cfg.initial_sensitive_prob)

    def _active_channel_ids(self, round_idx: int) -> list[int]:
        return [c.id for c in self.channels if not c.is_banned(round_idx)]

    def _migrate_subscribers(self, not_caught_ids: list[int],
                              candidates_mask: np.ndarray, p_switch_full: np.ndarray) -> int:
        """Realize stochastic subscriber migration for undetected sensitive-posting channels."""
        if not not_caught_ids:
            return 0
        total_moved = 0
        for j, cid in enumerate(not_caught_ids):
            mask_col = candidates_mask[:, j]
            if not mask_col.any():
                continue
            p_col = p_switch_full[:, j]
            candidate_idx = np.where(mask_col)[0]
            draws = self.rng.random(candidate_idx.size)
            moved_idx = candidate_idx[draws < p_col[candidate_idx]]
            if moved_idx.size == 0:
                continue
            self.subs[moved_idx, cid] = 1.0
            self.channel_sizes[cid] += moved_idx.size
            total_moved += moved_idx.size
        return int(total_moved)

    def run(self) -> SimulationResult:
        """Run the full round-by-round simulation and return results."""
        result = SimulationResult()
        cfg = self.cfg
        prev_round_stats = None

        for round_idx in range(cfg.n_rounds):
            active_ids = self._active_channel_ids(round_idx)

            if cfg.recompute_centrality_each_round and round_idx > 0:
                self.centrality = compute_centrality(self.repost_graph, cfg)

            self.regulator.update_effort(prev_round_stats)
            effort = self.regulator.effort

            base_detect_probs = compute_detect_probs(
                self.channels, self.centrality, cfg, channel_sizes=self.channel_sizes
            )
            detect_probs_all = np.clip(base_detect_probs * effort, 0.0, 1.0)

            prev_sensitive_mask = np.array([c.is_sensitive_post for c in self.channels])

            exp_gains = expected_gains_all_channels(
                self.subs, self.channel_sizes, self.static_adj, prev_sensitive_mask
            )

            u_sens_all, u_inf_all = compute_payoffs_all(
                self.channel_sizes, self.delta_arr, self.oppose_arr, self.normative_arr,
                detect_probs_all, exp_gains, cfg
            )
            is_sensitive_all = choose_post_type_all(u_sens_all, u_inf_all, cfg, self.rng)

            active_mask = np.zeros(self.n_channels, dtype=bool)
            active_mask[active_ids] = True
            is_sensitive_all = is_sensitive_all & active_mask

            for c in self.channels:
                if active_mask[c.id]:
                    c.is_sensitive_post = bool(is_sensitive_all[c.id])
                    c.history_posts.append(c.is_sensitive_post)

            posted_sensitive_this_round = set(np.where(is_sensitive_all)[0].tolist())

            if posted_sensitive_this_round:
                sens_ids = np.array(sorted(posted_sensitive_this_round))
                sens_probs = detect_probs_all[sens_ids]
                banned_mask = self.regulator.decide_bans(sens_ids, sens_probs, self.rng)
                banned_ids = set(sens_ids[banned_mask].tolist())
            else:
                banned_ids = set()

            for cid in posted_sensitive_this_round:
                self.channels_by_id[cid].history_detected.append(cid in banned_ids)
            for cid in banned_ids:
                self.channels_by_id[cid].banned_until = round_idx + cfg.ban_duration

            total_migrated = 0
            if cfg.enable_subscriber_migration:
                not_caught = list(posted_sensitive_this_round - banned_ids)
                if not_caught:
                    candidates_mask, p_switch_full = compute_migration_matrices(
                        self.subs, self.channel_sizes, self.static_adj, is_sensitive_all,
                        channel_ids=not_caught,
                    )
                    total_migrated = self._migrate_subscribers(
                        not_caught, candidates_mask, p_switch_full
                    )

            n_sensitive = len(posted_sensitive_this_round)
            n_banned = len(banned_ids)
            avg_subs = float(self.channel_sizes.mean())
            round_stats = {
                "round": round_idx,
                "n_sensitive_posts": n_sensitive,
                "n_informative_posts": len(active_ids) - n_sensitive,
                "n_banned": n_banned,
                "cumulative_bans": self.regulator.total_bans,
                "n_active_channels": len(active_ids),
                "avg_subscribers_per_channel": avg_subs,
                "subscribers_migrated": total_migrated,
                "regulator_effort": effort,
            }
            result.round_metrics.append(round_stats)
            prev_round_stats = round_stats

        for c in self.channels:
            c.subscribers = set(np.where(self.subs[:, c.id] > 0)[0].tolist())

        result.final_channels = self.channels
        result.repost_graph = self.repost_graph
        result.latent_cluster_labels = self.latent_cluster_labels
        result.regulator = self.regulator
        return result


def run_simulation(cfg: ModelConfig | None = None) -> SimulationResult:
    """Convenience entry point: build and run a simulation from a config."""
    cfg = cfg or ModelConfig()
    sim = Simulation(cfg)
    return sim.run()
