# -*- coding: utf-8 -*-
"""
payoffs.py
Utility functions for the sensitive-vs-informative posting decision:
detection probability, expected/actual subscriber migration, and the
probit discrete-choice rule. Fully vectorized across all channels.
"""

from __future__ import annotations
import numpy as np
from scipy.stats import norm

from config import ModelConfig
from entities import Channel


def compute_detect_probs(channels: list[Channel], centrality: dict[int, float],
                          cfg: ModelConfig, channel_sizes: np.ndarray | None = None) -> np.ndarray:
    """P(detect) per channel, based on audience share and (optionally) centrality."""
    if channel_sizes is not None:
        subs = np.asarray(channel_sizes, dtype=float)
    else:
        subs = np.array([c.n_subscribers for c in channels], dtype=float)
    total_subs = subs.sum()
    share = subs / total_subs if total_subs > 0 else np.zeros_like(subs)

    if not cfg.regulator_sees_network:
        raw = share
    else:
        cent = np.array([centrality.get(c.id, 0.0) for c in channels])
        raw = share * cent

    if cfg.detect_prob_transform == "raw_product":
        probs = raw
    elif cfg.detect_prob_transform == "logistic_boost":
        probs = 1.0 / (1.0 + np.exp(-cfg.detect_logistic_k * (raw - raw.mean())))
    else:
        raise ValueError(f"Unknown detect_prob_transform: {cfg.detect_prob_transform}")

    return np.clip(probs, 0.0, 1.0)


def compute_migration_matrices(subs: np.ndarray, channel_sizes: np.ndarray,
                                static_adj: np.ndarray, posted_sensitive_mask: np.ndarray,
                                channel_ids: np.ndarray | list[int] | None = None
                                ) -> tuple[np.ndarray, np.ndarray]:
    """
    Vectorized candidate pool and switch probability for subscriber
    migration, computed for all channels (or a restricted subset via
    channel_ids) simultaneously.
    """
    cols = np.arange(static_adj.shape[0]) if channel_ids is None else np.asarray(channel_ids)

    dynamic_adj = static_adj[cols, :] & (~posted_sensitive_mask)[None, :]

    neighbor_counts = subs @ dynamic_adj.T.astype(subs.dtype)
    neighbor_union = neighbor_counts > 0

    already_subscribed = subs[:, cols].astype(bool)
    candidates_mask = neighbor_union & (~already_subscribed)

    total_load = subs @ channel_sizes
    sizes_cols = channel_sizes[cols]
    denom = total_load[:, None] + sizes_cols[None, :]
    numerator = np.broadcast_to(sizes_cols, denom.shape)
    p_switch_full = np.divide(
        numerator, denom, out=np.zeros_like(denom), where=denom > 0,
    )

    return candidates_mask, p_switch_full


def expected_gains_all_channels(subs: np.ndarray, channel_sizes: np.ndarray,
                                 static_adj: np.ndarray,
                                 posted_sensitive_mask: np.ndarray) -> np.ndarray:
    """Expected subscriber gain per channel, vectorized across all channels."""
    candidates_mask, p_switch_full = compute_migration_matrices(
        subs, channel_sizes, static_adj, posted_sensitive_mask
    )
    return np.where(candidates_mask, p_switch_full, 0.0).sum(axis=0)


def compute_oppose(channel: Channel) -> float:
    """Opposition level, derived from political orientation (higher = more pro-government)."""
    return max(0.0, -channel.orientation)


def compute_payoffs(channel: Channel, detect_prob: float, exp_sub_gain: float,
                     cfg: ModelConfig, n_subscribers: float | None = None) -> tuple[float, float]:
    """Scalar U(sensitive), U(informative) for a single channel."""
    n_sub = n_subscribers if n_subscribers is not None else channel.n_subscribers
    oppose = compute_oppose(channel)
    u_sensitive = (
        detect_prob * (-n_sub)
        + (1.0 - detect_prob) * exp_sub_gain
        + cfg.sensitive_bonus_sign * channel.delta * oppose
    )
    u_informative = detect_prob * channel.normative_concerns
    return u_sensitive, u_informative


def choose_post_type(u_sensitive: float, u_informative: float, cfg: ModelConfig,
                      rng: np.random.Generator) -> bool:
    """Scalar probit choice: P(sensitive) = Phi((U_sens - U_inform) / choice_scale)."""
    diff = (u_sensitive - u_informative) / cfg.choice_scale
    p_sensitive = norm.cdf(diff)
    return bool(rng.random() < p_sensitive)


def compute_payoffs_all(n_subscribers: np.ndarray, delta: np.ndarray, oppose: np.ndarray,
                         normative_concerns: np.ndarray, detect_probs: np.ndarray,
                         exp_gains: np.ndarray, cfg: ModelConfig) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized U(sensitive), U(informative) for all channels."""
    u_sensitive = (
        detect_probs * (-n_subscribers)
        + (1.0 - detect_probs) * exp_gains
        + cfg.sensitive_bonus_sign * delta * oppose
    )
    u_informative = detect_probs * normative_concerns
    return u_sensitive, u_informative


def choose_post_type_all(u_sensitive: np.ndarray, u_informative: np.ndarray,
                          cfg: ModelConfig, rng: np.random.Generator) -> np.ndarray:
    """Vectorized probit choice for all channels."""
    diff = (u_sensitive - u_informative) / cfg.choice_scale
    p_sensitive = norm.cdf(diff)
    draws = rng.random(len(p_sensitive))
    return draws < p_sensitive
