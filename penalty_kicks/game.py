"""Penalty kick game definition.

Holds the 2x2 scoring table (chance the kicker scores for each (kick, dive)
pair) and the exact mixed Nash equilibrium of the game.
"""


def get_scoring_table():
    """Return the 2x2 scoring table.

    Entry [i][j] is the probability the kicker scores when the kicker kicks
    direction i and the goalie dives direction j (directions: L, R).
    """
    raise NotImplementedError


def exact_equilibrium():
    """Compute the exact mixed Nash equilibrium.

    Returns (kicker P(L), goalie P(L), game value), where the game value is
    the kicker's equilibrium scoring rate.
    """
    raise NotImplementedError
