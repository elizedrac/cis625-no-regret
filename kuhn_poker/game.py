"""Kuhn poker game rules.

Cards are J < Q < K. Actions are "pass" (check/fold) and "bet" (bet/call).
A history is the sequence of actions taken so far in a hand.
"""


def hand_is_over(history):
    """Return True if the given action history ends the hand."""
    raise NotImplementedError


def p1_payoff(p1_card, p2_card, history):
    """Return player 1's payoff for a finished hand with the given cards and history."""
    raise NotImplementedError


def list_decision_points():
    """Return all decision points (information sets): a player's card plus the history so far."""
    raise NotImplementedError
