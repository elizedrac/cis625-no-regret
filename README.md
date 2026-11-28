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

Runs MW self-play for T = 100000 rounds with the lecture eta = sqrt(ln 2 / T), then the Optimistic MW experiments for T = 20000 rounds with fixed etas (0.1 for the comparison, a range of etas for the sweeps), then the bandit-feedback experiments (10 random seeds each). Bandit runs use the linear update with gamma = (2 ln 2 / T)^(1/3), eta = gamma^2 / 2, or the EXP3 exponential update with gamma = sqrt(2 ln 2 / ((e - 1) T)), eta = gamma / 2. The bandit experiments take a few minutes (they go up to T = 10^6). Prints final results and saves plots to `results/figures/`:

- `mw_average_mix.png`: average P(L) for kicker and goalie vs equilibrium
- `mw_regret_vs_bound.png`: average regret vs the `2 sqrt(ln 2 / t)` bound
- `mw_current_vs_average.png`: kicker current vs average P(L)
- `mw_vs_optimistic.png`: MW vs Optimistic MW current-mix paths and distance from equilibrium (eta = 0.1)
- `eta_sweep_optimistic.png`: final current-mix distance from equilibrium vs eta, MW vs Optimistic MW
- `convergence_vs_regret_tradeoff.png`: Optimistic MW convergence vs the lecture average-regret bound and measured regret, across eta
- `bandit_vs_mw_average_mix.png`: kicker and goalie average P(L), bandit (mean +/- 1 std across seeds) vs full-information MW, T = 10^6
- `bandit_regret_vs_bound.png`: average regret vs bound over time, bandit (linear) and full-information MW, T = 100000
- `bandit_linear_vs_exp3.png`: average regret vs bound over time, bandit linear update vs EXP3, T = 100000
- `current_distance_mw_omw_exp3.png`: current-mix distance from equilibrium and trajectory, MW vs Optimistic MW vs EXP3, all with eta = 0.05 (EXP3 gamma = 0.1), T = 100000
- `bandit_regret_scaling.png`: final bandit average regret vs T (10^3 to 10^6), with slope -1/3 and -1/2 reference lines

### Calling a single function

```
python -c "from penalty_kicks.game import exact_equilibrium; print(exact_equilibrium())"
```

### Kuhn poker experiments

TODO
