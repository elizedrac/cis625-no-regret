"""Optimistic multiplicative weights for the penalty kick game.

Same as MW, but the most recent loss is counted extra when forming the
next mix (a prediction of the next loss).
"""
import math

from penalty_kicks.mw import run_mw

TAU = 10000
HTA = math.sqrt(math.log(2) / TAU) # optimal value as derived in class

def run_optimistic_mw(T = TAU, hta = HTA):
    """Run T rounds of Optimistic MW for both players with step size eta.

    Returns the same tracked quantities as run_mw (current mixes, average
    mixes, cumulative regret per player, average scoring rate).
    """
    return run_mw(T, hta, "optimistic mw")
