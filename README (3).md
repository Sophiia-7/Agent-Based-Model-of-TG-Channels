# Agent-Based Model of Political Telegram Networks: Self-Censorship, Network Dynamics, and Regulatory Enforcement

## Overview

This project implements an agent-based model (ABM) simulating the interaction
between political Telegram channel administrators, their subscribers, and a
content regulator (motivated by the Russian regulatory context, e.g.
Roskomnadzor). The central research question concerns the existence of a
**critical point** — a threshold in political/behavioral parameter space
beyond which channels sharply shift from cautious ("informative") to risky
("sensitive") posting behavior.

The model combines three literatures that are rarely integrated in a single
framework: strategic self-censorship under surveillance (in the tradition of
Kuran 1995 and Daymude, Axelrod & Forrest, *PNAS* 2025), homophily-driven
network formation (McPherson, Smith-Lovin & Cook 2001; Mele 2017), and
game-theoretic/economic models of content moderation and enforcement (Becker
1968; Acemoglu, Ozdaglar & Siderius, *Review of Economic Studies* 2024).

## Model Architecture

**Agents**
- **Regulator** (1) — monitors channels and issues bans for sensitive posts.
  Implemented in two modes: `mechanical` (fixed detection probability, a
  direct Bernoulli trial) and `strategic` (a `StrategicRegulator` that
  chooses a monitoring-effort level each round via a myopic best response to
  a quadratic-cost objective, balancing enforcement benefit against
  monitoring and overreach costs).
- **Channel administrators** (100) — each round, choose between a
  "sensitive" post (protest calls, war/president criticism — carries ban
  risk but can attract subscribers away from non-posting neighbors) and an
  "informative" post (local-governance criticism — safe, no audience gain),
  via a probit-style discrete-choice rule comparing expected utilities.
- **Subscribers** (5,000) — select channels by inverse political distance at
  initialization, and can migrate toward channels that post sensitively and
  go undetected, via an explicit stochastic migration mechanism.

**Network structure**
- A homophily-weighted **subscription network** (subscriber → channel).
- A directed, weighted **repost network** among channels, with edge
  probability depending on both audience size and political distance, and
  Poisson-distributed repost intensity that *decreases* with political
  distance (homophily-consistent — corrected from an inconsistency in the
  original specification).
- Channel centrality (PageRank on the repost graph) optionally feeds into
  the regulator's detection probability.

## Key Design Decisions and Corrections

Several ambiguities and inconsistencies in the original specification were
identified and resolved during development (all documented inline in the
code with `РЕШЕНИЕ:` / `DECISION:` comments):

1. **Repost intensity now decreases with political distance** (homophily),
   correcting an inverted relationship in the initial spec.
2. **Centrality is PageRank-normalized** (sums to 1 across channels) so that
   `P(detect) = audience_share × centrality` is a well-defined probability.
3. **The `δ·oppose` term in `U(sensitive)` is a bonus (+), not a cost (−)**,
   consistent with the hypothesis that opposition-leaning channels are more
   likely to post sensitively — configurable via `sensitive_bonus_sign` for
   robustness comparison.
4. **Banned channels are frozen for a configurable duration** and then
   reactivate, preventing population collapse over long runs. A permanent-ban
   regime is under active discussion as a comparison condition (see Open
   Work below), since irreversibility is a key ingredient for demonstrating
   genuine hysteresis/bistability rather than a merely steep response curve.
5. **Subscriber migration is realized explicitly** (not just as an expected
   value inside the payoff function), via Bernoulli draws over a candidate
   pool derived from each channel's repost neighborhood.

## Performance Engineering

The initial implementation (Python `set` operations over thousands of
subscribers, iterated per channel per round) took **~168 seconds per
500-round run** — prohibitive for any sensitivity analysis. Profiling
identified the subscriber-migration and expected-gain calculations as the
bottleneck. The simulation core was rewritten around fully vectorized dense
NumPy operations (the subscription matrix, at 5,000 × 100 entries, is small
enough to keep dense rather than sparse), computing payoffs and migration
probabilities for **all channels simultaneously** rather than looping over
channels in Python. This reduced runtime to **~11 seconds per run** (~15×
speedup), making systematic sensitivity analysis computationally feasible.

## Extensions Implemented

### 1. Sensitivity Analysis (`sensitivity.py`)
One-factor-at-a-time (OFAT) design with multi-seed Monte Carlo replication
per parameter value (to separate genuine parameter effects from stochastic
noise), with optional multiprocessing support. **Current status:** the
existing grid (3 values per parameter) is sufficient to establish
directional trends but is *not* sufficient to statistically distinguish a
genuine threshold/tipping-point response from a smooth monotonic trend —
this is flagged as required follow-up work (see Open Work).

### 2. Cluster Analysis (`clustering.py`)
Two complementary mechanisms: (a) an optional exogenous latent-cluster bonus
to repost probability (1-D k-means on political orientation, implemented
without external dependencies), and (b) post-hoc community detection
(greedy modularity maximization) on the generated network, compared against
both the latent clusters and political-orientation assortativity. Finding:
homophily alone (without any exogenous cluster bonus) already produces
substantial community structure (14 detected communities, modularity ≈
0.52).

### 3. Strategic Regulator (`entities.py: StrategicRegulator`)
A regulator that chooses monitoring effort via a myopic best response to a
quadratic-cost objective (catch benefit − monitoring cost − overreach
cost). **Notable finding:** the pure myopic best-response version produces
an uninterpretable oscillation in monitoring effort between ~0 and 1 nearly
every round — a lag-induced cycle structurally equivalent to the classical
**cobweb model** (Ezekiel 1938) from agricultural-market economics. This
was resolved via partial-adjustment smoothing (`e_t = ρ·e_{t-1} +
(1−ρ)·e*_t`), directly analogous to Nerlove's (1958) adaptive-expectations
solution to cobweb cycles — a connection worth foregrounding as a
standalone methodological result in the paper.

## Literature Grounding

A structured literature review (~40+ sources across seven clusters:
tipping-point/phase-transition theory, game-theoretic content moderation,
empirical Telegram/Russia network data, censorship ABMs, homophily-driven
network formation, global sensitivity-analysis methodology, and
cobweb/adaptive-expectations dynamics) has been compiled to support the
theoretical framework, hypotheses, and methodology sections. Two close
near-neighbor papers were identified for explicit positioning: Daymude,
Axelrod & Forrest (*PNAS* 2025) as the closest formal-analytic self-censorship
model, and Kulichkina, Neumann & Kirov (*JASSS* 2026) as the closest
agent-based model. Empirical calibration anchors include the OpenMinds
"Kremlin Connection" network (3,630 channels), the DFRLab pro-Kremlin
forward network (3,871 nodes), and 2026 differential audience-loss data
during Roskomnadzor throttling (pro-regime channels −40% views vs.
opposition channels −17%, attributed to differential VPN usage) — the
latter offering a live, current natural-experiment validation opportunity.

## Repository Structure

| File | Purpose |
|---|---|
| `config.py` | All model parameters (single source of truth, `ModelConfig` dataclass) |
| `entities.py` | Agent classes: `Channel`, `Subscriber`, `Regulator`, `StrategicRegulator` |
| `network_generation.py` | Subscription-network and repost-network generation |
| `payoffs.py` | Utility functions, detection probability, vectorized migration mechanics |
| `simulation.py` | Main round-by-round simulation loop and scheduling |
| `clustering.py` | Latent-cluster assignment and post-hoc community detection |
| `sensitivity.py` | OFAT sensitivity analysis with Monte Carlo replication |
| `analysis.py` | Results aggregation and plotting utilities |
| `demo_extensions.py` | End-to-end demonstration script for all three extensions |
| `README.md` | This file |

## Running the Model

```bash
pip install numpy scipy networkx pandas matplotlib --break-system-packages
python main.py                 # single baseline run
python demo_extensions.py      # sensitivity analysis + clustering + regulator comparison
```

## Open Work

1. **Statistical demonstration of the critical point.** Current sensitivity
   scans (3 values per parameter) show directional trends but cannot
   distinguish a genuine threshold from a smooth response. Planned:
   dense 1-D parameter scans (30–50 points) with model comparison
   (linear vs. sigmoid vs. piecewise-linear fits via AIC/BIC), bootstrap
   confidence intervals on the inflection point, 2-D phase diagrams across
   parameter pairs, and a bistability/hysteresis test (identical parameters,
   divergent initial conditions) as the strongest available evidence for a
   genuine tipping point rather than a steep-but-continuous response.
2. **Permanent-ban regime.** Currently banned channels are frozen for a
   configurable duration and reactivate. A permanent-ban option is planned
   as a comparison condition, since irreversibility is the key ingredient
   for demonstrating true hysteresis (once a channel crosses the threshold
   and is removed, the network cannot return to its prior state) — with an
   open design question of whether to allow "channel replacement" (new
   channels entering to replace banned ones) to avoid population collapse
   over long runs.
3. **Natural-experiment validation.** A proposed validation angle uses the
   2026 Roskomnadzor Telegram-throttling event as an out-of-sample check,
   testing whether the model reproduces the observed asymmetric audience
   loss between pro-regime and opposition channels — addressing a gap noted
   in the literature review (existing censorship ABMs calibrate against
   older, non-Russian data).
4. **LLM integration** is deliberately deferred and scoped narrowly to
   illustrative post generation for figures only (not decision logic), per
   an earlier cost/reproducibility/validity discussion.

## Status

Core model, performance optimization, and three extensions (sensitivity
analysis, cluster analysis, strategic regulator) are implemented and
verified end-to-end. Literature review is complete for initial framing.
Formal statistical evidence for the critical point, the permanent-ban
comparison condition, and the natural-experiment validation are the
immediate next steps before drafting the paper's results section.
