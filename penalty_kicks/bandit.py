"""Bandit-feedback learning for the penalty kick game.

Each player only observes the outcome of the action they actually played,
not the losses of the actions they did not play.
"""


def run_bandit(T, eta, exploration_rate):
    """Run T rounds of bandit-feedback MW for both players.

    Uses step size eta and mixes in uniform exploration at exploration_rate.
    Returns the same tracked quantities as run_mw.
    """
    raise NotImplementedError
