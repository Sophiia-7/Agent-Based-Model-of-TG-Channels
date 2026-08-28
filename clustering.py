# -*- coding: utf-8 -*-
"""
clustering.py
Latent exogenous cluster assignment (1-D k-means on political orientation)
and post-hoc community detection on the generated repost network.
"""

from __future__ import annotations
import numpy as np
import networkx as nx
from networkx.algorithms.community import greedy_modularity_communities, modularity


def assign_latent_clusters(orientations: np.ndarray, n_clusters: int,
                            n_iter: int = 50, seed: int = 0) -> np.ndarray:
    """Simple 1-D k-means clustering on a scalar attribute (no external dependencies)."""
    x = orientations.reshape(-1, 1)
    quantiles = np.linspace(0, 1, n_clusters + 2)[1:-1]
    centers = np.quantile(orientations, quantiles).reshape(-1, 1)

    for _ in range(n_iter):
        dist = np.abs(x - centers.T)
        labels = dist.argmin(axis=1)
        new_centers = np.array([
            x[labels == k].mean() if np.any(labels == k) else centers[k, 0]
            for k in range(n_clusters)
        ]).reshape(-1, 1)
        if np.allclose(new_centers, centers):
            centers = new_centers
            break
        centers = new_centers

    dist = np.abs(x - centers.T)
    labels = dist.argmin(axis=1)
    return labels


def detect_communities(G: nx.DiGraph) -> dict[int, int]:
    """Greedy modularity maximization on the weight-symmetrized undirected projection."""
    UG_weighted = nx.Graph()
    UG_weighted.add_nodes_from(G.nodes())
    for u, v, data in G.edges(data=True):
        w = data.get("weight", 1.0)
        if UG_weighted.has_edge(u, v):
            UG_weighted[u][v]["weight"] += w
        else:
            UG_weighted.add_edge(u, v, weight=w)

    if UG_weighted.number_of_edges() == 0:
        return {node: 0 for node in G.nodes()}

    communities = greedy_modularity_communities(UG_weighted, weight="weight")
    labels = {}
    for label, community in enumerate(communities):
        for node in community:
            labels[node] = label
    return labels


def cluster_report(G: nx.DiGraph, orientations: dict[int, float],
                    latent_labels: np.ndarray | None = None) -> dict:
    """Summary of community structure: modularity, within/between distances, assortativity."""
    UG_weighted = nx.Graph()
    UG_weighted.add_nodes_from(G.nodes())
    for u, v, data in G.edges(data=True):
        w = data.get("weight", 1.0)
        if UG_weighted.has_edge(u, v):
            UG_weighted[u][v]["weight"] += w
        else:
            UG_weighted.add_edge(u, v, weight=w)

    detected = detect_communities(G)
    n_communities = len(set(detected.values()))

    if UG_weighted.number_of_edges() > 0:
        communities_sets = {}
        for node, label in detected.items():
            communities_sets.setdefault(label, set()).add(node)
        mod = modularity(UG_weighted, communities_sets.values(), weight="weight")
    else:
        mod = float("nan")

    nodes = list(G.nodes())
    orient_arr = np.array([orientations[n] for n in nodes])
    labels_arr = np.array([detected[n] for n in nodes])
    within, between = [], []
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            d = abs(orient_arr[i] - orient_arr[j])
            if labels_arr[i] == labels_arr[j]:
                within.append(d)
            else:
                between.append(d)

    report = {
        "n_detected_communities": n_communities,
        "modularity": mod,
        "mean_within_community_distance": float(np.mean(within)) if within else float("nan"),
        "mean_between_community_distance": float(np.mean(between)) if between else float("nan"),
    }

    try:
        assort = nx.numeric_assortativity_coefficient(G, "orientation")
        report["orientation_assortativity"] = assort
    except Exception:
        report["orientation_assortativity"] = float("nan")

    if latent_labels is not None:
        agree, total = 0, 0
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                same_latent = latent_labels[nodes[i]] == latent_labels[nodes[j]]
                same_detected = labels_arr[i] == labels_arr[j]
                agree += int(same_latent == same_detected)
                total += 1
        report["rand_index_latent_vs_detected"] = agree / total if total else float("nan")

    return report
