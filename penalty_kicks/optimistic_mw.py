"""Optimistic multiplicative weights for the penalty kick game.

Same as MW, but the most recent loss is counted extra when forming the
next mix (a prediction of the next loss).
"""


def run_optimistic_mw(T, eta):
    """Run T rounds of Optimistic MW for both players with step size eta.

    Returns the same tracked quantities as run_mw (current mixes, average
    mixes, cumulative regret per player, average scoring rate).
    """
    raise NotImplementedError
