"""Bandit-feedback learning for the penalty kick game.

Each player only observes the outcome of the action they actually played,
not the losses of the actions they did not play.
"""
from penalty_kicks.mw import run_mw
import math

TAU = 10000
GAMMA = (2 * math.log(2) / TAU) ** (1/3)
HTA = (GAMMA ** 2) / 2

def run_bandit(T = TAU, hta = HTA, gamma = GAMMA, update = "linear"):
    # each action is sampled with prob at least gamma/2. loss at most 1. weighted loss at most 2/gamma
    # hta * loss < 0.5 in our proof
    if update == "linear":
        assert hta * 2 / gamma <= 0.5 

    return run_mw(T, hta, "bandit", gamma, update)