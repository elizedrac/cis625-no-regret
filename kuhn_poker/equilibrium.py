"""Known Nash equilibrium family of Kuhn poker.

The equilibrium is parameterized by alpha in [0, 1/3]; the game value for
player 1 is -1/18.
"""


def equilibrium_strategy(alpha):
    """Return the known equilibrium strategy (both players) for the given alpha."""
    raise NotImplementedError


def check_against_equilibrium(learned_strategy):
    """Compare a learned strategy to the equilibrium family.

    Report how close it is and which alpha it best matches.
    """
    raise NotImplementedError
