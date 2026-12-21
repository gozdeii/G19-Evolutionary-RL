"""
agent.py - Tablo tabanli Q-learning ajani

Q tablosu: satirlar = durumlar (haritadaki kareler), sutunlar = hareketler (4 yon)
Q[s, a] = "s karesinde a hareketini yaparsam, toplamda ne kadar odul beklerim?"

Guncelleme kurali (Q-learning):
  Q[s,a] <- Q[s,a] + alpha * (hedef - Q[s,a])
  hedef   = r + gamma * max_a' Q[s',a']
  Yani: eski tahmini, (aldigim odul + sonraki karenin en iyi tahmini) yonunde biraz kaydir.
"""

import numpy as np


class QLearningAgent:
    def __init__(self, n_states, n_actions, alpha=0.1, gamma=0.99):
        self.n_actions = n_actions
        self.alpha = alpha   # ogrenme orani: yeni bilgiye ne kadar guvenelim (0-1)
        self.gamma = gamma   # indirim orani: gelecekteki odul ne kadar onemli (0-1)
        # Basta hicbir sey bilmiyor -> tum tahminler 0
        self.Q = np.zeros((n_states, n_actions))

    # Epsilon-greedy secim:
    #   epsilon olasiligiyla rastgele hareket (KESIF - yeni yollar dene)
    #   aksi halde Q tablosundaki en iyi hareket (SOMURU - bildigini kullan)
    def act(self, state, epsilon, rng):
        if rng.random() < epsilon:
            return int(rng.integers(self.n_actions))
        return self.greedy(state, rng)

    # Q degeri en yuksek hareketi secer.
    # Esitlik varsa (orn. basta hepsi 0) aralarindan rastgele secer,
    # yoksa ajan hep "yukari" gitmeye takilir.
    def greedy(self, state, rng):
        q = self.Q[state]
        best = np.flatnonzero(q == q.max())
        return int(rng.choice(best))

    # Bir adimdan sonra Q tablosunu gunceller.
    # terminal=True ise (hedef ya da cukur) sonrasi yok, gelecek odul = 0
    def update(self, s, a, r, s_next, terminal):
        future = 0.0 if terminal else self.gamma * self.Q[s_next].max()
        target = r + future
        self.Q[s, a] += self.alpha * (target - self.Q[s, a])
