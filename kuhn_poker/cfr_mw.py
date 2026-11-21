"""CFR for Kuhn poker using an MW/Hedge update instead of regret matching.

At each decision point, action probabilities are set proportional to
exp(eta * cumulative counterfactual regret).
"""


def run_cfr_mw(rounds, eta, seed):
    """Run CFR with a Hedge update (step size eta) for the given rounds and seed.

    Returns the average strategy.
    """
    raise NotImplementedError
