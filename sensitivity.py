# -*- coding: utf-8 -*-
"""
sensitivity.py
One-factor-at-a-time (OFAT) sensitivity analysis with multi-seed Monte
Carlo replication, and optional multiprocessing.
"""

from __future__ import annotations
import dataclasses
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import pandas as pd

from config import ModelConfig
from simulation import run_simulation
from analysis import channel_level_summary


def _run_one(cfg_dict: dict, param_name: str, param_value: Any, seed: int) -> dict:
    """Worker function: build a config, run one simulation, return summary metrics."""
    cfg_dict = dict(cfg_dict)
    cfg_dict[param_name] = param_value
    cfg_dict["random_seed"] = seed
    cfg = ModelConfig(**cfg_dict)

    result = run_simulation(cfg)
    round_df = pd.DataFrame(result.round_metrics)
    channel_df = channel_level_summary(result)

    last_100 = round_df.tail(min(100, len(round_df)))
    summary = {
        "param_name": param_name,
        "param_value": param_value,
        "seed": seed,
        "mean_n_sensitive_last100": last_100["n_sensitive_posts"].mean(),
        "mean_n_active_channels_last100": last_100["n_active_channels"].mean(),
        "total_bans": round_df["cumulative_bans"].iloc[-1],
        "mean_share_sensitive_posts": channel_df["share_sensitive_posts"].mean(),
        "corr_oppose_vs_sensitive": channel_df[["oppose", "share_sensitive_posts"]]
            .corr(method="spearman").iloc[0, 1],
        "corr_subs_vs_sensitive": channel_df[["final_n_subscribers", "share_sensitive_posts"]]
            .corr(method="spearman").iloc[0, 1],
    }
    return summary


def run_ofat_sensitivity(
    base_cfg: ModelConfig,
    param_grid: dict[str, list[Any]],
    n_seeds: int = 3,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Vary each parameter in param_grid independently, with n_seeds replications each."""
    base_dict = dataclasses.asdict(base_cfg)
    tasks = []
    for param_name, values in param_grid.items():
        for value in values:
            for seed in range(n_seeds):
                tasks.append((base_dict, param_name, value, seed))

    results = []
    if n_jobs == 1:
        for args in tasks:
            results.append(_run_one(*args))
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as executor:
            futures = [executor.submit(_run_one, *args) for args in tasks]
            for f in futures:
                results.append(f.result())

    return pd.DataFrame(results)


def summarize_sensitivity(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate mean and std across seeds, grouped by (param_name, param_value)."""
    metrics = [c for c in df.columns if c not in ("param_name", "param_value", "seed")]
    agg = df.groupby(["param_name", "param_value"])[metrics].agg(["mean", "std"])
    agg.columns = ["_".join(col) for col in agg.columns]
    return agg.reset_index()


def plot_sensitivity(summary_df: pd.DataFrame, metric: str = "mean_share_sensitive_posts_mean",
                      save_path: str = "sensitivity.png") -> str:
    """Plot one metric against each swept parameter, with error bars across seeds."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    params = summary_df["param_name"].unique()
    fig, axes = plt.subplots(1, len(params), figsize=(5 * len(params), 4), squeeze=False)
    axes = axes[0]

    for ax, param in zip(axes, params):
        sub = summary_df[summary_df["param_name"] == param].sort_values("param_value")
        std_col = metric.replace("_mean", "_std")
        yerr = sub[std_col] if std_col in sub.columns else None
        ax.errorbar(sub["param_value"], sub[metric], yerr=yerr, marker="o", capsize=3)
        ax.set_title(param)
        ax.set_xlabel(param)
        ax.set_ylabel(metric)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path
