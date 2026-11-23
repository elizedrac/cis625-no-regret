# cis625-no-regret

No-regret learning dynamics (MW, Optimistic MW, bandit, CFR) in zero-sum games: penalty kicks and Kuhn poker.

## How to run

All commands are run from the repo root.

### Setup

```
pip install -r requirements.txt
```

### Penalty kick experiments

```
python -m penalty_kicks.run_experiments
```

Runs MW self-play for T = 100000 rounds with the lecture eta = sqrt(ln 2 / T), then the Optimistic MW experiments for T = 20000 rounds with fixed etas (0.1 for the comparison, a range of etas for the sweeps). Prints final results and saves plots to `results/figures/`:

- `mw_average_mix.png`: average P(L) for kicker and goalie vs equilibrium
- `mw_regret_vs_bound.png`: average regret vs the `2 sqrt(ln 2 / t)` bound
- `mw_current_vs_average.png`: kicker current vs average P(L)
- `mw_vs_optimistic.png`: MW vs Optimistic MW current-mix paths and distance from equilibrium (eta = 0.1)
- `eta_sweep_optimistic.png`: final current-mix distance from equilibrium vs eta, MW vs Optimistic MW
- `convergence_vs_regret_tradeoff.png`: Optimistic MW convergence vs the lecture average-regret bound and measured regret, across eta

### Calling a single function

```
python -c "from penalty_kicks.game import exact_equilibrium; print(exact_equilibrium())"
```

### Kuhn poker experiments

TODO
