
"""
reward.py - Potential-Based Reward Shaping

Ajanin hedefe yaklasmasini tesvik eden
potansiyel tabanli odul sekillendirme fonksiyonu.
"""


def potential(env, state):
    """
    Ajanin bulundugu durumun potansiyelini hesaplar.

    Hedefe yakin durumlar daha yuksek potansiyele sahiptir.
    Hedefe uzak durumlar daha dusuk potansiyele sahiptir.

    Parametreler:
        env   : GridWorld ortamı
        state : Ajanin mevcut durumu

    Donus:
        float: Normalize edilmis potansiyel degeri
    """

    distance = env.distance_to_goal(state)

    # Haritanin alabilecegi en buyuk Manhattan uzakligi
    max_distance = max(1, env.rows + env.cols - 2)

    # Hedefe yakinlik arttikca potansiyel artar
    phi = -distance / max_distance

    return float(phi)
