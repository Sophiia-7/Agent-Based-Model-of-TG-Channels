# -*- coding: utf-8 -*-
"""
analysis.py
Aggregation of simulation results into DataFrames, plotting utilities,
and a quick correlational check of the model's hypotheses.
"""

from __future__ import annotations
import numpy as np
import pandas as pd

from simulation import SimulationResult
from payoffs import compute_oppose


def metrics_to_dataframe(result: SimulationResult) -> pd.DataFrame:
    """Round-level metrics as a DataFrame."""
    return pd.DataFrame(result.round_metrics)


def channel_level_summary(result: SimulationResult) -> pd.DataFrame:
    """Per-channel summary at the end of the simulation."""
    rows = []
    for c in result.final_channels:
        n_posts = len(c.history_posts)
        n_sensitive = sum(c.history_posts)
        n_detected = sum(c.history_detected)
        rows.append({
            "channel_id": c.id,
            "orientation": c.orientation,
            "oppose": compute_oppose(c),
            "delta": c.delta,
            "normative_concerns": c.normative_concerns,
            "final_n_subscribers": c.n_subscribers,
            "share_sensitive_posts": n_sensitive / n_posts if n_posts else np.nan,
            "n_times_detected": n_detected,
            "n_sensitive_posts_total": n_sensitive,
        })
    return pd.DataFrame(rows)


def hypothesis_correlations(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlations between channel attributes and sensitive-posting share."""
    cols = ["oppose", "delta", "normative_concerns", "final_n_subscribers"]
    corr = summary_df[cols + ["share_sensitive_posts"]].corr(method="spearman")
    return corr[["share_sensitive_posts"]].drop("share_sensitive_posts")


def plot_round_metrics(result: SimulationResult, save_path: str = "round_metrics.png"):
    """Four-panel plot of key round-level metrics over time."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = metrics_to_dataframe(result)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    axes[0, 0].plot(df["round"], df["n_sensitive_posts"], label="sensitive")
    axes[0, 0].plot(df["round"], df["n_informative_posts"], label="informative")
    axes[0, 0].set_title("Posts by type per round")
    axes[0, 0].legend()

    axes[0, 1].plot(df["round"], df["cumulative_bans"], color="crimson")
    axes[0, 1].set_title("Cumulative bans")

    axes[1, 0].plot(df["round"], df["n_active_channels"], color="darkgreen")
    axes[1, 0].set_title("Active (non-banned) channels")

    axes[1, 1].plot(df["round"], df["avg_subscribers_per_channel"], color="purple")
    axes[1, 1].set_title("Average subscribers per channel")

    for ax in axes.flat:
        ax.set_xlabel("Round")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path
