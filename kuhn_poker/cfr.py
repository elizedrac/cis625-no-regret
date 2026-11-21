"""Counterfactual Regret Minimization (CFR) with regret matching for Kuhn poker."""


def get_probabilities(decision_point):
    """Return the current action probabilities at a decision point via regret matching."""
    raise NotImplementedError


def play(p1_card, p2_card, history, p1_reach, p2_reach):
    """Recursively traverse the game tree from history.

    Updates counterfactual regrets and strategy sums using the players'
    reach probabilities, and returns the expected value of this node.
    """
    raise NotImplementedError


def average_strategy():
    """Return the average strategy accumulated over all CFR rounds."""
    raise NotImplementedError


def run_cfr(rounds, seed):
    """Run CFR for the given number of rounds with a random seed; return the average strategy."""
    raise NotImplementedError
