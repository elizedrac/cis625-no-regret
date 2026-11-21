"""Runs all penalty kick experiments.

Saves plots to results/figures and raw data to results/data.
"""


def plot_convergence():
    """Plot current and average mixes over time against the exact equilibrium."""
    raise NotImplementedError


def plot_regret_vs_bound():
    """Plot each player's cumulative regret against the theoretical MW bound."""
    raise NotImplementedError


def compare_mw_vs_optimistic():
    """Compare last-iterate and average-iterate behavior of MW vs Optimistic MW."""
    raise NotImplementedError


def compare_full_vs_bandit():
    """Compare convergence and regret under full-information vs bandit feedback."""
    raise NotImplementedError


def main():
    """Run every penalty kick experiment and save all outputs."""
    raise NotImplementedError


if __name__ == "__main__":
    main()
