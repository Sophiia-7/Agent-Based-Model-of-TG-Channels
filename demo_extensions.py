# -*- coding: utf-8 -*-
"""
demo_extensions.py
Demonstrates the three extensions: sensitivity analysis, cluster analysis,
and mechanical-vs-strategic regulator comparison.
"""

import numpy as np
import pandas as pd

from config import ModelConfig
from simulation import run_simulation
from network_generation import (
    build_channels, build_subscribers, assign_subscriptions, build_repost_network,
)
from clustering import cluster_report
from sensitivity import run_ofat_sensitivity, summarize_sensitivity, plot_sensitivity


def demo_sensitivity():
    print("\n=== 1. Sensitivity analysis (OFAT) ===")
    base_cfg = ModelConfig(n_rounds=200)

    param_grid_mechanical = {
        "delta_mean": [0.2, 0.5, 0.8],
        "target_repost_edges": [200, 400, 800],
    }
    df1 = run_ofat_sensitivity(base_cfg, param_grid_mechanical, n_seeds=2, n_jobs=1)

    base_cfg_strategic = ModelConfig(n_rounds=200, regulator_mode="strategic")
    param_grid_strategic = {"regulator_monitoring_cost": [10.0, 40.0, 100.0]}
    df2 = run_ofat_sensitivity(base_cfg_strategic, param_grid_strategic, n_seeds=2, n_jobs=1)

    df = pd.concat([df1, df2], ignore_index=True)
    df.to_csv("sensitivity_raw.csv", index=False)

    summary = summarize_sensitivity(df)
    summary.to_csv("sensitivity_summary.csv", index=False)
    print(summary[["param_name", "param_value", "mean_share_sensitive_posts_mean",
                    "corr_oppose_vs_sensitive_mean"]].to_string(index=False))

    path = plot_sensitivity(summary, metric="mean_share_sensitive_posts_mean",
                             save_path="sensitivity_share_sensitive.png")
    print(f"Plot saved: {path}")
    return df, summary


def _build_full_network(cfg: ModelConfig, seed: int):
    """Build channels, subscribers, subscriptions, and the repost network in order."""
    rng = np.random.default_rng(seed)
    channels = build_channels(cfg, rng)
    subscribers = build_subscribers(cfg, rng)
    assign_subscriptions(subscribers, channels, cfg, rng)
    G, latent_labels = build_repost_network(channels, cfg, rng)
    return channels, G, latent_labels


def demo_clustering():
    print("\n=== 2. Cluster analysis ===")

    cfg_no_boost = ModelConfig(enable_cluster_boost=False, random_seed=7)
    channels, G_no_boost, _ = _build_full_network(cfg_no_boost, seed=7)
    orient = {c.id: c.orientation for c in channels}
    report_no_boost = cluster_report(G_no_boost, orient)
    print("Without exogenous cluster boost (homophily only):")
    for k, v in report_no_boost.items():
        print(f"  {k}: {v}")

    cfg_boost = ModelConfig(enable_cluster_boost=True, n_latent_clusters=4,
                             cluster_boost_factor=3.0, random_seed=7)
    channels2, G_boost, latent_labels = _build_full_network(cfg_boost, seed=7)
    orient2 = {c.id: c.orientation for c in channels2}
    report_boost = cluster_report(G_boost, orient2, latent_labels=latent_labels)
    print("\nWith exogenous cluster boost (x3 for same-cluster pairs):")
    for k, v in report_boost.items():
        print(f"  {k}: {v}")

    return report_no_boost, report_boost


def demo_strategic_regulator():
    print("\n=== 3. Mechanical vs strategic regulator ===")

    cfg_mech = ModelConfig(regulator_mode="mechanical", random_seed=11)
    res_mech = run_simulation(cfg_mech)
    df_mech = pd.DataFrame(res_mech.round_metrics)

    cfg_strat = ModelConfig(
        regulator_mode="strategic",
        regulator_catch_benefit=1.0,
        regulator_monitoring_cost=40.0,
        regulator_overreach_cost=2.0,
        random_seed=11,
    )
    res_strat = run_simulation(cfg_strat)
    df_strat = pd.DataFrame(res_strat.round_metrics)

    print(f"Mechanical: total bans = {df_mech['cumulative_bans'].iloc[-1]}, "
          f"mean sensitive posts/round (last 50) = "
          f"{df_mech['n_sensitive_posts'].tail(50).mean():.2f}")
    print(f"Strategic: total bans = {df_strat['cumulative_bans'].iloc[-1]}, "
          f"mean sensitive posts/round (last 50) = "
          f"{df_strat['n_sensitive_posts'].tail(50).mean():.2f}, "
          f"final effort = {res_strat.regulator.effort:.3f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(df_mech["round"], df_mech["n_sensitive_posts"], label="mechanical", alpha=0.7)
    axes[0].plot(df_strat["round"], df_strat["n_sensitive_posts"], label="strategic", alpha=0.7)
    axes[0].set_title("Sensitive posts per round")
    axes[0].set_xlabel("Round")
    axes[0].legend()

    axes[1].plot(df_strat["round"], df_strat["regulator_effort"], color="crimson",
                 label="effort (smoothed, actual)")
    axes[1].plot(range(len(res_strat.regulator.target_effort_history)),
                 res_strat.regulator.target_effort_history, color="grey", alpha=0.5,
                 linestyle="--", label="e* (myopic target, unsmoothed)")
    axes[1].set_title("Strategic regulator effort")
    axes[1].set_xlabel("Round")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend(fontsize=8)

    axes[2].plot(df_mech["round"], df_mech["cumulative_bans"], label="mechanical", alpha=0.7)
    axes[2].plot(df_strat["round"], df_strat["cumulative_bans"], label="strategic", alpha=0.7)
    axes[2].set_title("Cumulative bans")
    axes[2].set_xlabel("Round")
    axes[2].legend()

    fig.tight_layout()
    fig.savefig("regulator_comparison.png", dpi=150)
    plt.close(fig)
    print("Plot saved: regulator_comparison.png")

    df_mech.to_csv("regulator_mechanical_rounds.csv", index=False)
    df_strat.to_csv("regulator_strategic_rounds.csv", index=False)

    return df_mech, df_strat


if __name__ == "__main__":
    demo_sensitivity()
    demo_clustering()
    demo_strategic_regulator()
    print("\nDone.")
