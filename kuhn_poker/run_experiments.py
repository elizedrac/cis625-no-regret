"""Runs all Kuhn poker experiments.

Covers strategy convergence, exploitability over time, which alpha CFR
picks across many seeds, and regret matching vs MW. Saves plots to
results/figures and raw data to results/data.
"""


def plot_strategy_convergence():
    """Plot learned action probabilities over rounds against the equilibrium family."""
    raise NotImplementedError


def plot_exploitability():
    """Plot exploitability of the average strategy over rounds."""
    raise NotImplementedError


def alpha_across_seeds():
    """Run CFR over many seeds and record which alpha each run converges to."""
    raise NotImplementedError


def compare_update_rules():
    """Compare regret matching vs MW/Hedge on convergence and exploitability."""
    raise NotImplementedError


def main():
    """Run every Kuhn poker experiment and save all outputs."""
    raise NotImplementedError


if __name__ == "__main__":
    main()
