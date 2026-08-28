# -*- coding: utf-8 -*-
"""
main.py
Entry point: runs a single baseline simulation and saves summary outputs.
"""

from config import ModelConfig
from simulation import run_simulation
from analysis import (
    metrics_to_dataframe, channel_level_summary,
    hypothesis_correlations, plot_round_metrics,
)


def main():
    cfg = ModelConfig()
    print(f"Running simulation: {cfg.n_channels} channels, "
          f"{cfg.n_subscribers} subscribers, {cfg.n_rounds} rounds...")

    result = run_simulation(cfg)

    round_df = metrics_to_dataframe(result)
    round_df.to_csv("round_metrics.csv", index=False)
    print("\n--- Last 5 rounds ---")
    print(round_df.tail())

    channel_df = channel_level_summary(result)
    channel_df.to_csv("channel_summary.csv", index=False)
    print("\n--- Channel summary (first 5) ---")
    print(channel_df.head())

    print("\n--- Hypothesis direction check (Spearman correlation with sensitive-post share) ---")
    print(hypothesis_correlations(channel_df))

    path = plot_round_metrics(result)
    print(f"\nPlots saved to {path}")
    print(f"Total bans: {result.round_metrics[-1]['cumulative_bans']}")


if __name__ == "__main__":
    main()
