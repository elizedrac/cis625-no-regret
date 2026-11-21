"""Multiplicative weights (MW) self-play for the penalty kick game.

Both players run MW with full-information feedback, updating
w <- w * (1 - eta * loss), with eta = sqrt(ln n / T).
"""


def run_mw(T, eta):
    """Run T rounds of MW for both players with step size eta.

    Returns a record of per-round current mixes, running average mixes,
    cumulative regret for each player, and the average scoring rate.
    """
    raise NotImplementedError
