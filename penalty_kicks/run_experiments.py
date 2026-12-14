"""Runs all penalty kick experiments.

Saves plots to results/figures and raw data to results/data.
"""
import math
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from penalty_kicks.game import exact_equilibrium
from penalty_kicks.mw import run_mw
from penalty_kicks.optimistic_mw import run_optimistic_mw
from penalty_kicks.bandit import run_bandit

FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "figures")


def _save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, name), dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_convergence(history):
    """Plot average mixes over time against the exact equilibrium."""
    p_star, q_star, value = exact_equilibrium()
    t = range(1, len(history["avg_k_L"]) + 1)

    fig, ax = plt.subplots()
    ax.plot(t, history["avg_k_L"], label="Kicker avg P(L)")
    ax.plot(t, history["avg_g_L"], label="Goalie avg P(L)")
    ax.axhline(p_star, linestyle="--", color="C0", label="Kicker equilibrium")
    ax.axhline(q_star, linestyle="--", color="C1", label="Goalie equilibrium")
    ax.set_xlabel("Round t")
    ax.set_ylabel("P(L)")
    ax.set_title("MW average mix")
    ax.legend()
    _save(fig, "mw_average_mix.png")


def plot_regret_vs_bound(history, T, eta=None):
    """Plot each player's average regret against the lecture bound for the run's
    fixed eta: ln 2 / (eta t) + eta. Log-log; rounds with regret <= 0 are not drawn."""
    if eta is None:
        eta = math.sqrt(math.log(2) / T)
    t = np.arange(1, T + 1)
    bound = math.log(2) / (eta * t) + eta
    regret_k = np.asarray(history["regret_k"])
    regret_g = np.asarray(history["regret_g"])

    fig, ax = plt.subplots()
    ax.plot(t, np.where(regret_k > 0, regret_k, np.nan), label="Kicker avg regret")
    ax.plot(t, np.where(regret_g > 0, regret_g, np.nan), label="Goalie avg regret")
    ax.plot(t, bound, linestyle="--", color="gray", label="Bound: ln 2 / (eta t) + eta")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Round t")
    ax.set_ylabel("Average regret")
    ax.set_ylim(top=1)  # average regret is at most 1; higher bound values are uninformative
    ax.set_title(f"MW regret vs bound (eta = {eta:.4f}, T = {T})")
    ax.legend()
    _save(fig, "mw_regret_vs_bound.png")


def plot_current_vs_average(history):
    """Plot the kicker's current and average P(L) against equilibrium."""
    p_star, q_star, value = exact_equilibrium()
    t = range(1, len(history["cur_k_L"]) + 1)

    fig, ax = plt.subplots()
    ax.plot(t, history["cur_k_L"], label="Kicker current P(L)", alpha=0.7)
    ax.plot(t, history["avg_k_L"], label="Kicker avg P(L)")
    ax.axhline(p_star, linestyle="--", color="gray", label="Kicker equilibrium")
    ax.set_xlabel("Round t")
    ax.set_ylabel("P(L)")
    ax.set_title("MW current vs average mix (kicker)")
    ax.legend()
    _save(fig, "mw_current_vs_average.png")


def compare_mw_vs_optimistic(T=20000, eta=0.1, phase_rounds=3000):
    """Compare last-iterate behavior of MW vs Optimistic MW.

    Uses the same T and a fixed eta (default 0.1) for both, since the lecture
    eta = sqrt(ln 2 / T) is too small for the two to differ visibly.
    Left panel: (kicker P(L), goalie P(L)) path of the current mixes over the
    first phase_rounds rounds. Right panel: distance of the current mixes from
    equilibrium over all T rounds (log scale).
    """
    p_star, q_star, value = exact_equilibrium()
    mw_history = run_mw(T, eta)
    omw_history = run_optimistic_mw(T, eta)

    def dist(h):
        return [math.hypot(k - p_star, g - q_star) for k, g in zip(h["cur_k_L"], h["cur_g_L"])]

    fig, (ax_path, ax_dist) = plt.subplots(1, 2, figsize=(12, 5))

    n = phase_rounds
    ax_path.plot(mw_history["cur_k_L"][:n], mw_history["cur_g_L"][:n], linewidth=0.7, label="MW")
    ax_path.plot(omw_history["cur_k_L"][:n], omw_history["cur_g_L"][:n], linewidth=0.7, label="Optimistic MW")
    ax_path.plot(mw_history["cur_k_L"][n - 1], mw_history["cur_g_L"][n - 1], "s", color="C0",
                 markersize=8, zorder=5, label=f"MW at round {n}")
    ax_path.plot(omw_history["cur_k_L"][n - 1], omw_history["cur_g_L"][n - 1], "s", color="C1",
                 markersize=8, zorder=5, label=f"Optimistic MW at round {n}")
    ax_path.plot(mw_history["cur_k_L"][0], mw_history["cur_g_L"][0], "o", color="green",
                 markersize=9, zorder=5, label="Start (both)")
    ax_path.plot(p_star, q_star, "k*", markersize=12, label="Equilibrium")
    ax_path.set_xlabel("Kicker current P(L)")
    ax_path.set_ylabel("Goalie current P(L)")
    ax_path.set_title(f"Current mixes, first {n} rounds")
    ax_path.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=8)

    t = range(1, T + 1)
    ax_dist.plot(t, dist(mw_history), label="MW")
    ax_dist.plot(t, dist(omw_history), label="Optimistic MW")
    ax_dist.set_yscale("log")
    ax_dist.set_xlabel("Round t")
    ax_dist.set_ylabel("Distance from equilibrium")
    ax_dist.set_title("Current mix distance from equilibrium")
    ax_dist.legend()

    fig.suptitle(f"MW vs Optimistic MW (eta = {eta})")
    _save(fig, "mw_vs_optimistic.png")

    print("Final kicker current P(L): MW", mw_history["cur_k_L"][-1],
          "| Optimistic MW", omw_history["cur_k_L"][-1])


def eta_sweep_optimistic(T=20000, etas=(0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)):
    """Final current-mix distance from equilibrium vs eta, for MW and Optimistic MW.

    Runs both algorithms for T rounds at each eta and plots how far the last
    round's (kicker P(L), goalie P(L)) is from equilibrium. The lecture eta
    sqrt(ln 2 / T) is marked for reference.
    """
    p_star, q_star, value = exact_equilibrium()

    def final_dist(h):
        return math.hypot(h["cur_k_L"][-1] - p_star, h["cur_g_L"][-1] - q_star)

    mw_dists = [final_dist(run_mw(T, eta)) for eta in etas]
    omw_dists = [final_dist(run_optimistic_mw(T, eta)) for eta in etas]

    fig, ax = plt.subplots()
    ax.plot(etas, mw_dists, marker="o", label="MW")
    ax.plot(etas, omw_dists, marker="o", label="Optimistic MW")
    ax.axvline(math.sqrt(math.log(2) / T), linestyle="--", color="gray", label="Lecture eta")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("eta")
    ax.set_ylabel("Final current-mix distance from equilibrium")
    ax.set_title(f"Last-iterate distance vs eta (T = {T})")
    ax.legend()
    _save(fig, "eta_sweep_optimistic.png")

    for eta, d_mw, d_omw in zip(etas, mw_dists, omw_dists):
        print(f"eta={eta}: MW {d_mw:.4g} | Optimistic MW {d_omw:.4g}")


def convergence_vs_regret_tradeoff(T=20000, etas=(0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2)):
    """Trade-off between last-iterate convergence and worst-case regret, across eta.

    For Optimistic MW at each eta, plots (1) the distance of the final current
    strategy from Nash equilibrium after T rounds and (2) the lecture's
    average-regret upper bound at horizon T, eta + ln 2 / (eta * T) (a bound,
    not measured regret), and (3) the measured average regret at T (the larger
    of the two players'). The lecture eta sqrt(ln 2 / T) is marked.
    """
    p_star, q_star, value = exact_equilibrium()

    dists, regrets = [], []
    for eta in etas:
        h = run_optimistic_mw(T, eta)
        dists.append(math.hypot(h["cur_k_L"][-1] - p_star, h["cur_g_L"][-1] - q_star))
        regrets.append(max(h["regret_k"][-1], h["regret_g"][-1]))
    bounds = [eta + math.log(2) / (eta * T) for eta in etas]

    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(etas, dists, marker="o", color="C0", label="Distance of final current strategy from equilibrium")
    ax.plot(etas, bounds, marker="o", color="C3", label="Average-regret upper bound at T (lecture)")
    ax.plot(etas, regrets, marker="o", color="C2", label="Measured average regret at T (worse player)")
    ax.axvline(math.sqrt(math.log(2) / T), linestyle="--", color="gray", label="Lecture eta")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("eta")
    ax.set_ylabel("Distance from equilibrium  /  average regret")
    ax.set_title(f"Optimistic MW: convergence vs worst-case regret (T = {T})")
    ax.legend()
    _save(fig, "convergence_vs_regret_tradeoff.png")

    for eta, d, b, r in zip(etas, dists, bounds, regrets):
        print(f"eta={eta}: distance {d:.4g} | bound {b:.4g} | measured regret {r:.4g}")


def _bandit_params(T, update="linear"):
    """Tuned bandit (eta, gamma) for horizon T.

    linear: gamma = (2 ln 2 / T)^(1/3), eta = gamma^2 / 2.
    exp (EXP3): gamma = sqrt(2 ln 2 / ((e - 1) T)), eta = gamma / 2.
    """
    if update == "linear":
        gamma = (2 * math.log(2) / T) ** (1 / 3)
        return gamma ** 2 / 2, gamma
    gamma = math.sqrt(2 * math.log(2) / ((math.e - 1) * T))
    return gamma / 2, gamma


def _bandit_seeds(T, seeds, keys, update="linear"):
    """Run bandit MW once per seed with tuned parameters; return {key: array (seeds x T)}."""
    hta, gamma = _bandit_params(T, update)
    out = {k: [] for k in keys}
    for s in seeds:
        random.seed(s)
        h = run_bandit(T, hta, gamma, update)
        for k in keys:
            out[k].append(h[k])
    return {k: np.array(v) for k, v in out.items()}


def bandit_vs_mw_average_mix(T=10**6, seeds=range(10)):
    """Average P(L) over time for kicker and goalie: bandit (mean +/- 1 std across
    seeds) vs full-information MW, against the equilibrium mixes."""
    p_star, q_star, value = exact_equilibrium()
    b = _bandit_seeds(T, seeds, ["avg_k_L", "avg_g_L"])
    mw = run_mw(T, math.sqrt(math.log(2) / T))
    t = np.arange(1, T + 1)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for key, name, color, eq in [("avg_k_L", "Kicker", "C0", p_star), ("avg_g_L", "Goalie", "C1", q_star)]:
        mean, std = b[key].mean(axis=0), b[key].std(axis=0)
        ax.plot(t, mean, color=color, label=f"{name} bandit (mean of {len(seeds)} seeds)")
        ax.fill_between(t, mean - std, mean + std, color=color, alpha=0.2)
        ax.plot(t, mw[key], color=color, linestyle="--", label=f"{name} full-info MW")
        ax.axhline(eq, color=color, linestyle=":", linewidth=1, label=f"{name} equilibrium ({eq:.3f})")
    ax.set_xlabel("Round t")
    ax.set_ylabel("Average P(L)")
    ax.set_title(f"Average mix: bandit vs full-information MW (T = {T}, band = +/- 1 std)")
    ax.legend(fontsize=8)
    _save(fig, "bandit_vs_mw_average_mix.png")

    print(f"Final avg P(L) bandit: kicker {b['avg_k_L'][:, -1].mean():.4f}, goalie {b['avg_g_L'][:, -1].mean():.4f}"
          f" | MW: kicker {mw['avg_k_L'][-1]:.4f}, goalie {mw['avg_g_L'][-1]:.4f}")


def bandit_regret_vs_bound(T=100000, seeds=range(10)):
    """Average regret over time vs each theorem's bound, bandit and full-info MW.

    Bandit bound: (ln 2/eta + 2 eta t/gamma + gamma t)/t. MW bound: (ln 2/eta + eta t)/t.
    Regret shown is the worse of the two players (bandit: mean across seeds);
    rounds with regret <= 0 are not drawn (log scale).
    """
    hta_b, gamma = _bandit_params(T)
    hta_mw = math.sqrt(math.log(2) / T)
    b = _bandit_seeds(T, seeds, ["regret_k", "regret_g"])
    b_regret = np.maximum(b["regret_k"], b["regret_g"]).mean(axis=0)
    mw = run_mw(T, hta_mw)
    mw_regret = np.maximum(mw["regret_k"], mw["regret_g"])
    t = np.arange(1, T + 1)
    b_bound = (math.log(2) / hta_b + 2 * hta_b * t / gamma + gamma * t) / t
    mw_bound = (math.log(2) / hta_mw + hta_mw * t) / t

    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(t, np.where(b_regret > 0, b_regret, np.nan), color="C0", label=f"Bandit regret (mean of {len(seeds)} seeds)")
    ax.plot(t, b_bound, color="C0", linestyle="--", label="Bandit bound")
    ax.plot(t, np.where(mw_regret > 0, mw_regret, np.nan), color="C1", label="Full-info MW regret")
    ax.plot(t, mw_bound, color="C1", linestyle="--", label="MW bound")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Round t")
    ax.set_ylabel("Average regret (worse player)")
    ax.set_ylim(top=1)  # average regret is at most 1; higher bound values are uninformative
    ax.set_title(f"Average regret vs bounds (T = {T})")
    ax.legend()
    _save(fig, "bandit_regret_vs_bound.png")

    print(f"At T: bandit regret {b_regret[-1]:.4g} (bound {b_bound[-1]:.4g})"
          f" | MW regret {mw_regret[-1]:.4g} (bound {mw_bound[-1]:.4g})")


def bandit_linear_vs_exp3(T=100000, seeds=range(10)):
    """Average regret over time for bandit with the linear update (lecture gamma, eta)
    vs EXP3 (exponential update, EXP3 gamma, eta), each with its own bound.

    Linear: gamma = (2 ln 2/T)^(1/3), eta = gamma^2/2,
            bound (ln 2/eta + 2 eta t/gamma + gamma t)/t.
    EXP3:   gamma = sqrt(2 ln 2/((e-1) T)), eta = gamma/2,
            bound ((e-1) gamma t + 2 ln 2/gamma)/t.
    Regret is the worse of the two players, mean across seeds; rounds with
    regret <= 0 are not drawn (log scale).
    """
    t = np.arange(1, T + 1)
    h_lin, g_lin = _bandit_params(T, "linear")
    h_exp, g_exp = _bandit_params(T, "exp")
    lin_bound = (math.log(2) / h_lin + 2 * h_lin * t / g_lin + g_lin * t) / t
    exp_bound = ((math.e - 1) * g_exp * t + 2 * math.log(2) / g_exp) / t

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for update, name, color, bound in [("linear", "Linear (lecture)", "C0", lin_bound),
                                       ("exp", "EXP3", "C2", exp_bound)]:
        b = _bandit_seeds(T, seeds, ["regret_k", "regret_g"], update)
        r = np.maximum(b["regret_k"], b["regret_g"]).mean(axis=0)
        ax.plot(t, np.where(r > 0, r, np.nan), color=color, label=f"{name} regret (mean of {len(seeds)} seeds)")
        ax.plot(t, bound, color=color, linestyle="--", label=f"{name} bound")
        print(f"{name}: regret at T {r[-1]:.4g} | bound at T {bound[-1]:.4g}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Round t")
    ax.set_ylabel("Average regret (worse player)")
    ax.set_ylim(top=1)  # average regret is at most 1; higher bound values are uninformative
    ax.set_title(f"Bandit: linear update vs EXP3 (T = {T})")
    ax.legend()
    _save(fig, "bandit_linear_vs_exp3.png")


def current_distance_mw_omw_exp3(T=100000, eta=0.05, seeds=range(10)):
    """Last-iterate behavior of MW, Optimistic MW and EXP3, all with the same eta.

    EXP3 uses gamma = 2 * eta (keeping its eta = gamma / 2 relation), not the
    regret-optimal gamma, eta for T.

    Left: distance of the current (kicker P(L), goalie P(L)) from equilibrium vs t,
    EXP3 as mean +/- 1 std across seeds. Right: current-mix trajectory on the
    strategy square (EXP3: seed 0 only, since averaging paths hides the cycling).
    """
    p_star, q_star, value = exact_equilibrium()
    g_exp = 2 * eta
    t = np.arange(1, T + 1)

    def dist(k, g):
        return np.hypot(np.asarray(k) - p_star, np.asarray(g) - q_star)

    mw = run_mw(T, eta)
    omw = run_optimistic_mw(T, eta)
    b = {"cur_k_L": [], "cur_g_L": []}
    for s in seeds:
        random.seed(s)
        h = run_bandit(T, eta, g_exp, "exp")
        b["cur_k_L"].append(h["cur_k_L"])
        b["cur_g_L"].append(h["cur_g_L"])
    b = {k: np.array(v) for k, v in b.items()}
    exp_d = dist(b["cur_k_L"], b["cur_g_L"])
    exp_mean, exp_std = exp_d.mean(axis=0), exp_d.std(axis=0)

    fig, (ax_d, ax_p) = plt.subplots(1, 2, figsize=(13, 5.5))
    ax_d.plot(t, dist(mw["cur_k_L"], mw["cur_g_L"]), color="C0", label="MW")
    ax_d.plot(t, dist(omw["cur_k_L"], omw["cur_g_L"]), color="C1", label="Optimistic MW")
    ax_d.plot(t, exp_mean, color="C2", label=f"EXP3 (mean of {len(seeds)} seeds)")
    ax_d.fill_between(t, np.maximum(exp_mean - exp_std, 1e-12), exp_mean + exp_std, color="C2", alpha=0.2)
    ax_d.set_yscale("log")
    ax_d.set_xlabel("Round t")
    ax_d.set_ylabel("Current-mix distance from equilibrium")
    ax_d.set_title("Distance from equilibrium (band = +/- 1 std)")
    ax_d.legend()

    for k, g, color, name, alpha in [(mw["cur_k_L"], mw["cur_g_L"], "C0", "MW", 0.25),
                                     (omw["cur_k_L"], omw["cur_g_L"], "C1", "Optimistic MW", 0.8),
                                     (b["cur_k_L"][0], b["cur_g_L"][0], "C2", "EXP3 (seed 0)", 0.9)]:
        ax_p.plot(k, g, color=color, linewidth=0.5, alpha=alpha, label=name)
        ax_p.plot(k[-1], g[-1], "s", color=color, markersize=8, zorder=5)
    ax_p.plot(0.5, 0.5, "o", color="black", markersize=8, zorder=5, label="Start (all)")
    ax_p.plot(p_star, q_star, "k*", markersize=13, zorder=6, label="Equilibrium")
    ax_p.plot([], [], "s", color="gray", label=f"Position at round {T}")
    ax_p.set_xlim(0, 1)
    ax_p.set_ylim(0, 1)
    ax_p.set_aspect("equal")
    ax_p.set_xlabel("Kicker current P(L)")
    ax_p.set_ylabel("Goalie current P(L)")
    ax_p.set_title("Current-mix trajectory")
    ax_p.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=8)

    fig.suptitle(f"Last-iterate behavior: MW vs Optimistic MW vs EXP3 (T = {T})")
    fig.text(0.5, -0.13, f"All three use eta = {eta}. EXP3 exploration gamma = 2 eta = {g_exp:.4g} "
             f"(not the regret-optimal EXP3 settings for T = {T}).",
             ha="center", fontsize=10)
    _save(fig, "current_distance_mw_omw_exp3.png")

    print(f"Final distance: MW {dist(mw['cur_k_L'][-1], mw['cur_g_L'][-1]):.4g} | "
          f"Optimistic MW {dist(omw['cur_k_L'][-1], omw['cur_g_L'][-1]):.4g} | "
          f"EXP3 {exp_mean[-1]:.4g} +/- {exp_std[-1]:.2g}")


def bandit_regret_scaling(Ts=(10**3, 10**4, 10**5, 10**6), seeds=range(10)):
    """Final average regret vs T for bandit MW (log-log), with slope -1/3 and -1/2
    reference lines anchored at the smallest T."""
    regrets = []
    for T in Ts:
        r = []
        for s in seeds:
            random.seed(s)
            hta, gamma = _bandit_params(T)
            h = run_bandit(T, hta, gamma)
            r.append(max(h["regret_k"][-1], h["regret_g"][-1]))
            del h
        regrets.append(np.mean(r))
        print(f"T={T}: mean final avg regret {regrets[-1]:.4g}")

    Ts_arr = np.array(Ts, dtype=float)
    slope, _ = np.polyfit(np.log(Ts_arr), np.log(regrets), 1)
    fig, ax = plt.subplots()
    ax.plot(Ts_arr, regrets, marker="o", color="C0", label=f"Bandit (mean of {len(seeds)} seeds), fitted slope {slope:.2f}")
    ax.plot(Ts_arr, regrets[0] * (Ts_arr / Ts_arr[0]) ** (-1 / 3), linestyle="--", color="C3", label="Slope -1/3 (T^(2/3) bound)")
    ax.plot(Ts_arr, regrets[0] * (Ts_arr / Ts_arr[0]) ** (-1 / 2), linestyle="--", color="gray", label="Slope -1/2 (sqrt T)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("T")
    ax.set_ylabel("Final average regret (worse player)")
    ax.set_title("Bandit regret scaling with T")
    ax.legend()
    _save(fig, "bandit_regret_scaling.png")
    print(f"Fitted slope: {slope:.3f}")


def main():
    """Run every penalty kick experiment and save all outputs."""
    T = 100000
    eta = math.sqrt(math.log(2) / T)
    history = run_mw(T, eta)
    plot_convergence(history)
    plot_regret_vs_bound(history, T, eta)
    plot_current_vs_average(history)
    compare_mw_vs_optimistic()
    eta_sweep_optimistic()
    convergence_vs_regret_tradeoff()
    bandit_vs_mw_average_mix()
    bandit_regret_vs_bound()
    bandit_linear_vs_exp3()
    current_distance_mw_omw_exp3()
    bandit_regret_scaling()
    print("Final kicker avg P(L):", history["avg_k_L"][-1])
    print("Final goalie avg P(L):", history["avg_g_L"][-1])
    print("Final avg scoring:", history["avg_score"][-1])


if __name__ == "__main__":
    main()
