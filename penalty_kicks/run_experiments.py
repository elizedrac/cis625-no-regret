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


def compare_mw_vs_optimistic():
    """Compare last-iterate and average-iterate behavior of MW vs Optimistic MW."""
    raise NotImplementedError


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
    print("Final kicker avg P(L):", history["avg_k_L"][-1])
    print("Final goalie avg P(L):", history["avg_g_L"][-1])
    print("Final avg scoring:", history["avg_score"][-1])


if __name__ == "__main__":
    main()
