"""Penalty kick game definition.

Holds the 2x2 scoring table (chance the kicker scores for each (kick, dive)
pair) and the exact mixed Nash equilibrium of the game.
"""

# Choose values for scoring table probabilities
LL = 0.58
LR = 0.94
RL = 0.96
RR = 0.71

# Calculated equilibrium values from A, B, C, D
EQUILIBRIUM = .804 # goalie score
KP = .377 # kicker left
GP = .41 # goalie left


def get_scoring_table():
    """Return the 2x2 scoring table.

    Entry [i][j] is the probability the kicker scores when the kicker kicks
    direction j and the goalie dives direction i (directions: L, R).
    """
    return [[LL, LR], [RL, RR]]


def exact_equilibrium():
    """Compute the exact mixed Nash equilibrium.

    Returns (kicker P(L), goalie P(L), game value), where the game value is
    the kicker's equilibrium scoring rate.

    Equilibrium equation derived from solving max_p(min_q(E(p, q))) for arbitrary A, B, C, D values
    """
    table = get_scoring_table()

    A, B, C, D = table[0][0], table[0][1], table[1][0], table[1][1]
    denominator = A - B - C + D

    kp = (D - B) / denominator # kicker P(L)
    gp = (D - C) / denominator # goalie P(L)


    eq = (A*D - B*C) / denominator # equilibirum probability of scoring

    return kp, gp, eq


def check_calcs():
    k, g, eq = exact_equilibrium()
    return (round(k, 3) == KP, round(g, 3) == GP, round(eq, 3) == EQUILIBRIUM)

