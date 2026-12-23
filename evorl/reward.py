
"""
reward.py - Evolutionary Potential-Based Reward Shaping

Ajanin hedefe yaklasmasini tesvik eden ve cukurlardan
uzak durmasini saglayan evrimsel potansiyel fonksiyonu.
"""

from evorl.env import ACTIONS


# Genetik algoritmanin optimize edecegi odul agirliklari.
# Her gen icin (minimum, maksimum) araligi tanimlanir.

REWARD_SPACE = {
    "w_goal": (0.0, 2.0),
    "w_pit": (0.0, 1.0),
}


def make_potential(genes):
    """
    Genetik algoritmanin buldugu agirliklarla
    potansiyel fonksiyonu olusturur.

    genes:
        w_goal: Hedefe yakinligin agirligi
        w_pit : Cukur yakinliginin ceza agirligi

    Donus:
        phi(env, state): Potansiyel hesaplayan fonksiyon.
    """

    wg = float(genes["w_goal"])
    wp = float(genes["w_pit"])

    cache = {}

    def phi(env, state):

        key = (env.name, state)

        if key not in cache:

            r, c = env.to_pos(state)

            # Ajanin komsu hucrelerinde cukur olup olmadigini kontrol et.
            pit = any(
                0 <= r + dr < env.rows
                and 0 <= c + dc < env.cols
                and env.grid[r + dr][c + dc] == "H"
                for dr, dc in ACTIONS
            )

            # Maksimum Manhattan uzakligi.
            max_distance = max(1, env.rows + env.cols - 2)

            # Hedefe olan normalize edilmis uzaklik.
            distance = env.distance_to_goal(state)

            # Potansiyel fonksiyonu.
            cache[key] = (
                -wg * distance / max_distance
                -wp * float(pit)
            )

        return float(cache[key])

    return phi


# Eski sabit potansiyel fonksiyonu korunuyor.
# Boylece mevcut kullanimlar bozulmuyor.

def potential(env, state):

    distance = env.distance_to_goal(state)

    max_distance = max(1, env.rows + env.cols - 2)

    phi = -distance / max_distance

    return float(phi)
s
