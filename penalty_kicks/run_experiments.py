"""Runs all penalty kick experiments.

Saves plots to results/figures and raw data to results/data.
"""
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from penalty_kicks.game import exact_equilibrium
from penalty_kicks.mw import run_mw
from penalty_kicks.optimistic_mw import run_optimistic_mw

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


def plot_regret_vs_bound(history, T):
    """Plot each player's average regret against the 2*sqrt(ln 2 / t) bound."""
    t = list(range(1, T + 1))
    bound = [2 * math.sqrt(math.log(2) / s) for s in t]

    fig, ax = plt.subplots()
    ax.plot(t, history["regret_k"], label="Kicker avg regret")
    ax.plot(t, history["regret_g"], label="Goalie avg regret")
    ax.plot(t, bound, linestyle="--", color="gray", label="2 sqrt(ln 2 / t)")
    ax.set_xscale("log")
    ax.set_xlabel("Round t")
    ax.set_ylabel("Average regret")
    ax.set_title("MW regret vs bound")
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


def compare_full_vs_bandit():
    """Compare convergence and regret under full-information vs bandit feedback."""
    raise NotImplementedError


def main():
    """Run every penalty kick experiment and save all outputs."""
    T = 100000
    eta = math.sqrt(math.log(2) / T)
    history = run_mw(T, eta)
    plot_convergence(history)
    plot_regret_vs_bound(history, T)
    plot_current_vs_average(history)
    compare_mw_vs_optimistic()
    eta_sweep_optimistic()
    convergence_vs_regret_tradeoff()
    print("Final kicker avg P(L):", history["avg_k_L"][-1])
    print("Final goalie avg P(L):", history["avg_g_L"][-1])
    print("Final avg scoring:", history["avg_score"][-1])


if __name__ == "__main__":
    main()
