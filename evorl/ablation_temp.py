"""
ablation_temp.py - GECICI PARCALAR (Sila)

Mohamed'in GA motoru ve Nehir'in odul modulu repoya gelene kadar ablasyon kodunu
calistirip denemek icin yazilmis sade karsiliklar. Rapordaki sayilar bunlarla DEGIL,
gercek modullerle uretilmelidir (run_ablation.py basindaki BAGLANTI NOKTASI).
"""

import numpy as np

from evorl.env import ACTIONS

# Odul genleri ve araliklari
REWARD_SPACE = {"w_goal": (0.0, 2.0), "w_pit": (0.0, 1.0)}


def make_potential(genes):
    """phi(s) = -w_goal * (hedefe uzaklik / en buyuk uzaklik) - w_pit * (komsu cukur var mi)"""
    wg, wp = genes["w_goal"], genes["w_pit"]
    cache = {}

    def phi(env, s):
        key = (env.name, s)
        if key not in cache:
            r, c = env.to_pos(s)
            pit = any(0 <= r + dr < env.rows and 0 <= c + dc < env.cols
                      and env.grid[r + dr][c + dc] == "H" for dr, dc in ACTIONS)
            cache[key] = -wg * env.distance_to_goal(s) / (env.rows + env.cols - 2) - wp * pit
        return cache[key]
    return phi


def evolve(space, score, budget, seed, pop=9, elite=2, sigma=0.15, p_mut=0.5):
    """Gercek kodlu kucuk GA: turnuva secimi, karisim caprazlama, Gauss mutasyon, elitizm.
    score tam `budget` kez cagrilir. Dondurur: (en iyi genler, puani)"""
    rng = np.random.default_rng(seed)
    keys = list(space)
    lo, hi = (np.array([space[k][i] for k in keys]) for i in (0, 1))
    decode = lambda u: {k: float(v) for k, v in zip(keys, lo + u * (hi - lo))}   # genler 0-1 arasi

    X = rng.random((pop, len(keys)))
    F = np.array([score(decode(x)) for x in X])
    used = pop
    while used < budget:
        kids = []
        for _ in range(min(pop, budget - used)):
            a, b = (X[max(rng.integers(len(X), size=3), key=lambda i: F[i])] for _ in range(2))
            w = rng.random(len(keys))
            child = w * a + (1 - w) * b
            child = child + rng.normal(0, sigma, len(keys)) * (rng.random(len(keys)) < p_mut)
            kids.append(np.clip(child, 0, 1))
        G = np.array([score(decode(k)) for k in kids])
        used += len(kids)
        top = np.argsort(-F)[:elite]                    # elitler yeniden olculmez
        X, F = np.vstack([X[top], kids]), np.concatenate([F[top], G])
    i = int(F.argmax())
    return decode(X[i]), float(F[i])
