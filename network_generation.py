# -*- coding: utf-8 -*-
"""
network_generation.py
Generates the subscription network and the inter-channel repost network,
plus centrality and latent-cluster assignment.
"""

from __future__ import annotations
import numpy as np
import networkx as nx

from config import ModelConfig
from entities import Channel, Subscriber
from clustering import assign_latent_clusters


def generate_orientations(n: int, cfg: ModelConfig, rng: np.random.Generator) -> np.ndarray:
    """Draw political orientations from N(mean, variance)."""
    return rng.normal(cfg.political_mean, cfg.political_std, size=n)


def build_channels(cfg: ModelConfig, rng: np.random.Generator) -> list[Channel]:
    """Instantiate channel agents with random orientation, delta, and normative concerns."""
    orientations = generate_orientations(cfg.n_channels, cfg, rng)
    deltas = np.clip(rng.normal(cfg.delta_mean, cfg.delta_std, size=cfg.n_channels), 0.0, 1.0)
    normative = np.clip(
        rng.normal(cfg.normative_concerns_mean, cfg.normative_concerns_std, size=cfg.n_channels),
        0.0, 1.0
    )
    return [
        Channel(i, orientations[i], deltas[i], normative[i])
        for i in range(cfg.n_channels)
    ]


def build_subscribers(cfg: ModelConfig, rng: np.random.Generator) -> list[Subscriber]:
    """Instantiate subscriber agents with random orientation."""
    orientations = generate_orientations(cfg.n_subscribers, cfg, rng)
    return [Subscriber(i, orientations[i]) for i in range(cfg.n_subscribers)]


def assign_subscriptions(subscribers: list[Subscriber], channels: list[Channel],
                          cfg: ModelConfig, rng: np.random.Generator) -> None:
    """Assign each subscriber a random number of channels, weighted by inverse political distance."""
    channel_orient = np.array([c.orientation for c in channels])
    n_channels = len(channels)

    k_values = rng.integers(
        cfg.min_channels_per_subscriber,
        cfg.max_channels_per_subscriber + 1,
        size=len(subscribers),
    )

    for sub, k in zip(subscribers, k_values):
        d = np.abs(channel_orient - sub.orientation)
        weights = 1.0 / (d + 1.0)
        probs = weights / weights.sum()
        k = min(k, n_channels)
        chosen = rng.choice(n_channels, size=k, replace=False, p=probs)
        sub.subscriptions = set(int(c) for c in chosen)
        for c_idx in chosen:
            channels[c_idx].subscribers.add(sub.id)


def build_repost_network(channels: list[Channel], cfg: ModelConfig,
                          rng: np.random.Generator) -> tuple[nx.DiGraph, np.ndarray | None]:
    """
    Build the directed, weighted repost network. Edge existence depends on
    relative audience size and political distance; repost intensity is
    Poisson-distributed and decreases with political distance (homophily).
    Optionally applies an exogenous latent-cluster bonus.
    """
    n = len(channels)
    orient = np.array([c.orientation for c in channels])
    subs = np.array([c.n_subscribers for c in channels], dtype=float)

    dist = np.abs(orient[:, None] - orient[None, :])
    subA = subs[:, None] * np.ones((1, n))
    subB = subs[None, :] * np.ones((n, 1))

    raw = (subA / (subB + subA + 1.0)) * (1.0 / (dist + 1.0))

    latent_labels = None
    if cfg.enable_cluster_boost:
        latent_labels = assign_latent_clusters(orient, cfg.n_latent_clusters,
                                                 seed=cfg.random_seed)
        same_cluster = latent_labels[:, None] == latent_labels[None, :]
        raw = np.where(same_cluster, raw * cfg.cluster_boost_factor, raw)

    np.fill_diagonal(raw, 0.0)

    total = raw.sum()
    prob_dist = raw / total if total > 0 else raw

    pair_prob = np.clip(prob_dist * cfg.target_repost_edges, 0.0, 1.0)

    draws = rng.random((n, n))
    edge_mask = draws < pair_prob
    np.fill_diagonal(edge_mask, False)

    lam = cfg.repost_intensity_scale / (dist + 1.0)
    intensities = rng.poisson(lam)
    intensities = np.where(edge_mask & (intensities > 0), intensities, 0)
    edge_mask = intensities > 0

    G = nx.DiGraph()
    for c in channels:
        G.add_node(c.id, orientation=c.orientation)

    rows, cols = np.where(edge_mask)
    for a, b in zip(rows, cols):
        G.add_edge(int(a), int(b), weight=float(intensities[a, b]))

    return G, latent_labels


def compute_centrality(G: nx.DiGraph, cfg: ModelConfig) -> dict[int, float]:
    """Compute channel centrality, normalized to sum to 1 across channels."""
    n = G.number_of_nodes()
    if G.number_of_edges() == 0:
        return {node: 1.0 / n for node in G.nodes()}

    if cfg.centrality_measure == "pagerank":
        return nx.pagerank(G, weight="weight")
    elif cfg.centrality_measure == "eigenvector":
        try:
            c = nx.eigenvector_centrality_numpy(G, weight="weight")
        except Exception:
            c = nx.pagerank(G, weight="weight")
        total = sum(c.values())
        return {k: v / total for k, v in c.items()}
    elif cfg.centrality_measure == "degree":
        c = dict(G.in_degree(weight="weight"))
        total = sum(c.values()) or 1.0
        return {k: v / total for k, v in c.items()}
    else:
        raise ValueError(f"Unknown centrality_measure: {cfg.centrality_measure}")


def build_repost_neighborhood(G: nx.DiGraph) -> dict[int, set[int]]:
    """For each channel, the set of channels that repost from it."""
    return {node: set(G.successors(node)) for node in G.nodes()}
