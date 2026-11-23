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
    ax_path.plot(p_star, q_star, "k*", markersize=12, label="Equilibrium")
    ax_path.set_xlabel("Kicker current P(L)")
    ax_path.set_ylabel("Goalie current P(L)")
    ax_path.set_title(f"Current mixes, first {n} rounds")
    ax_path.legend(loc="upper right")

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
    print("Final kicker avg P(L):", history["avg_k_L"][-1])
    print("Final goalie avg P(L):", history["avg_g_L"][-1])
    print("Final avg scoring:", history["avg_score"][-1])


if __name__ == "__main__":
    main()
