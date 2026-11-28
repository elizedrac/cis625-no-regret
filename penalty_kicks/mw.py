"""Multiplicative weights (MW) self-play for the penalty kick game.

Both players run MW with full-information feedback, updating
w <- w * (1 - eta * loss), with eta = sqrt(ln n / T).

mode="optimistic mw" runs Optimistic MW instead: the latest loss is counted
twice and the previous round's loss is subtracted, as a guess at next round's
loss: w <- w * (1 - eta * (2 * loss - prev_loss)).
"""
from penalty_kicks.game import get_scoring_table, exact_equilibrium
import math
import random

TAU = 10000
HTA = math.sqrt(math.log(2) / TAU) # optimal value as derived in class

def run_mw(T = TAU, hta = HTA, mode = "mw", gamma = 0, update = "linear"):
    """Run T rounds of MW for both players with step size eta.

    Returns a record of per-round current mixes, running average mixes,
    cumulative regret for each player, and the average scoring rate.
    """
    table = get_scoring_table() # goalie i, kicker j

    w_k, w_g = [1, 1], [1, 1] # initialize weights evenly 
    sum_k, sum_g = [0, 0], [0, 0] # running sum of all probabilities to get average mix

    actual_k, actual_g = 0, 0          # MW's total expected loss
    always_k, always_g = [0, 0], [0, 0]  # total loss if always L / always R

    total_score = 0 # running total of the expected scoring chance accross all rounds

    avg_k_L, avg_g_L = [], []
    cur_k_L, cur_g_L = [], []
    regret_k, regret_g = [], []
    avg_score = []

    prev_loss_k, prev_loss_g = [0, 0], [0, 0] # last round's losses for optimistic mw

    for t in range(1, T + 1):
        # set probabilities of both L, R for both kicker and goalie based on current weights
        p_k = [w_k[i] / (w_k[0] + w_k[1]) for i in range(2)]
        p_g = [w_g[i] / (w_g[0] + w_g[1]) for i in range(2)]

        # add exploration for gamma (n = 2), randomly sample action for k and g
        # calculate expected loss
        if mode == "bandit":
            p_k = [(1 - gamma) * p_k[i] + gamma / 2 for i in range(2)]
            p_g = [(1 - gamma) * p_g[i] + gamma / 2 for i in range(2)]  

            kick = 0 if random.random() < p_k[0] else 1
            dive = 0 if random.random() < p_g[0] else 1 

            exp_loss_k = (1 - table[dive][kick]) / p_k[kick] # expected loss = loss_k
            exp_loss_g = table[dive][kick] / p_g[dive]    

            if update == "linear":
                w_k[kick] *= (1 - hta * exp_loss_k)
                w_g[dive] *= (1 - hta * exp_loss_g)
            else:  # "exp" (EXP3 update)
                w_k[kick] *= math.exp(-hta * exp_loss_k)
                w_g[dive] *= math.exp(-hta * exp_loss_g)     

        # update running sum of probabilities
        sum_k = [sum_k[i] + p_k[i] for i in range(2)]
        sum_g = [sum_g[i] + p_g[i] for i in range(2)]

        # calculate losses for round t
        # keep kicker action constant, vary p_goalie action * prob not scoring
        loss_k = [sum(p_g[i] * (1 - table[i][j]) for i in range(2)) for j in range(2)] 
        # keep goalie action constant, vary p_kicker action * prob scoring
        loss_g = [sum(p_k[j] * table[i][j] for j in range(2)) for i in range(2)] 

        # update weights based on losses (MW update)
        if mode == "mw":
            w_k = [w_k[i] * (1 - hta * loss_k[i]) for i in range(2)]
            w_g = [w_g[i] * (1 - hta * loss_g[i]) for i in range(2)]
        elif mode == "optimistic mw":
            # add guess at next rounds loss to help current values converge as well
            w_k = [w_k[i] * (1 - hta * (2*loss_k[i] - prev_loss_k[i])) for i in range(2)]
            w_g = [w_g[i] * (1 - hta * (2*loss_g[i] - prev_loss_g[i])) for i in range(2)]
        elif mode == "bandit":
            pass # weights already updated above from the sampled actions
        else:
            raise ValueError(f"unknown mode: {mode}")

        # renormalize weights to avoid exploding or vanishing values (needed for larger hta x T)
        w_k = [w / sum(w_k) for w in w_k]
        w_g = [w / sum(w_g) for w in w_g]

        if mode == "optimistic mw":
            prev_loss_k, prev_loss_g = loss_k, loss_g

        # update actual and expected loss
        actual_k += sum(p_k[j] * loss_k[j] for j in range(2))
        actual_g += sum(p_g[i] * loss_g[i] for i in range(2))
        always_k = [always_k[j] + loss_k[j] for j in range(2)]
        always_g = [always_g[i] + loss_g[i] for i in range(2)]

        # add expected scoring this round
        total_score += sum(p_g[i] * p_k[j] * table[i][j] for i in range(2) for j in range(2))

        # record history
        avg_k_L.append(sum_k[0] / t) # curr average prob (left side only)
        avg_g_L.append(sum_g[0] / t)
        cur_k_L.append(p_k[0]) # curr probs (left side only)
        cur_g_L.append(p_g[0])
        # regret = actual loss vs. min loss from best action in hindsight
        regret_k.append((actual_k - min(always_k)) / t) 
        regret_g.append((actual_g - min(always_g)) / t)
        avg_score.append(total_score / t) # avg chance of scoring among all rounds so far

    return {
        "avg_k_L": avg_k_L, "avg_g_L": avg_g_L,
        "cur_k_L": cur_k_L, "cur_g_L": cur_g_L,
        "regret_k": regret_k, "regret_g": regret_g,
        "avg_score": avg_score,
    }
        

        

    
