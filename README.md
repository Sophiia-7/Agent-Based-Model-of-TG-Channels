# Self-Censorship and Regulation in Political Telegram Networks: An Agent-Based Model

An agent-based model of how political Telegram channel administrators, their subscribers and a content regulator interact. The setting is motivated by Russian internet regulation (Roskomnadzor).

**Research question:** is there a critical point in the political and behavioral parameter space at which channels shift sharply from cautious to risky posting?

## Model

**Agents**

- **Channel administrators (100)** choose each round between a *sensitive* post (e.g. protest calls, criticism of the war or the president), which risks a ban but can attract subscribers, and a safe *informative* post (e.g. criticism of local governance). The choice follows a probit-style rule comparing expected utilities.
- **Subscribers (5,000)** initially select channels by political proximity and may later migrate to channels that post sensitive content without being detected.
- **Regulator (1)** monitors channels and bans them for sensitive posts. It is either *mechanical* (fixed detection probability) or *strategic* (adjusts monitoring effort in response to enforcement benefits, monitoring costs and overreach costs).

**Networks**

- A subscription network linking subscribers to channels, shaped by political homophily.
- A directed, weighted repost network among channels. Link probability depends on audience size and political distance; repost intensity decreases with distance.
- PageRank centrality in the repost network can optionally affect the probability of detection.

Banned channels are inactive for a configurable period and then return.

## Modelling choices

- **Opposition orientation raises the utility of sensitive posts**, reflecting the hypothesis that opposition-leaning channels are more likely to publish them. The sign is configurable (`sensitive_bonus_sign`) for robustness checks.
- **Bans are temporary**, which prevents the channel population from collapsing in long runs. This also limits what the model can say about irreversible change, hence the planned permanent-ban condition.
- **Subscriber migration is simulated explicitly** through random draws among candidates from a channel's repost neighborhood, rather than entering only as an expected payoff.
- **The core is vectorized in NumPy**, reducing a 500-round run from about 168 to 11 seconds and making repeated runs practical.

## Analyses and preliminary results

- **Community structure.** Political homophily alone, without an imposed cluster bonus, produces clear communities (14 detected, modularity ≈ 0.52).
- **Strategic regulator.** A purely myopic best response makes monitoring effort oscillate between near 0 and 1, similar to cobweb dynamics (Ezekiel, 1938). Partial adjustment, in the spirit of Nerlove (1958), stabilizes it.
- **Sensitivity analysis.** One-factor-at-a-time scans with multiple random seeds show directional trends. With three values per parameter, they cannot yet distinguish a threshold from a smooth response.

## Usage

```bash
pip install numpy scipy networkx pandas matplotlib
python main.py              # single baseline run
python demo_extensions.py   # sensitivity, clustering, regulator comparison
```

## Repository structure

| File | Contents |
|---|---|
| `main.py` | Baseline run |
| `config.py` | Model parameters |
| `entities.py` | Channels, subscribers, regulators |
| `network_generation.py` | Subscription and repost networks |
| `payoffs.py` | Utilities, detection, subscriber migration |
| `simulation.py` | Simulation loop |
| `clustering.py` | Latent clusters and community detection |
| `sensitivity.py` | Sensitivity analysis |
| `analysis.py` | Aggregation and plots |
| `demo_extensions.py` | Demonstration of the extensions |

## Next steps

- Dense parameter scans, phase diagrams and hysteresis tests for the critical point
- A permanent-ban condition for comparison
- Validation against audience changes during the 2026 Telegram throttling in Russia

## Background

The model draws on work on self-censorship (Kuran, 1995; Daymude, Axelrod & Forrest, 2025), homophily and network formation (McPherson et al., 2001; Mele, 2017), and enforcement and content moderation (Becker, 1968; Acemoglu, Ozdaglar & Siderius, 2024).
