"""
env.py - GridWorld ortami
Ajanin icinde dolastigi izgara dunyasi.

Harita sembolleri:
  S = baslangic noktasi
  G = hedef  (+1 odul, bolum biter)
  H = cukur  (-1 odul, bolum biter)
  # = duvar  (icinden gecilemez)
  . = bos kare
"""

import numpy as np

# Ajanin yapabilecegi 4 hareket: (satir degisimi, sutun degisimi)
# 0 = yukari, 1 = saga, 2 = asagi, 3 = sola
ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]


class GridWorld:
    def __init__(self, layout, slip=0.2, step_reward=-0.04, max_steps=100, name=""):
        # Varsayilanlar AIMA 4x3 dunyasiyla ayni (Bolum 17):
        #   %80 istenen yone, %10 sola, %10 saga kayar (slip=0.2) ve her adim -0.04
        # layout: harita satirlarinin listesi, ornek: ["S..", ".#.", "..G"]
        self.name = name
        self.grid = [list(row) for row in layout]
        self.rows = len(self.grid)
        self.cols = len(self.grid[0])

        self.slip = slip                # ajanin yanlis yone kayma olasiligi (iki yana esit bolunur)
        self.step_reward = step_reward  # her adimin kucuk cezasi (kisa yolu odullendirir)
        self.max_steps = max_steps      # bir bolumde en fazla kac adim atilabilir

        self.n_states = self.rows * self.cols  # her kare bir durum (state)
        self.n_actions = len(ACTIONS)

        # Baslangic ve hedef karelerini haritada bul
        for r in range(self.rows):
            for c in range(self.cols):
                if self.grid[r][c] == "S":
                    self.start = (r, c)
                elif self.grid[r][c] == "G":
                    self.goal = (r, c)

        self.pos = self.start
        self.t = 0

    # (satir, sutun) konumunu tek bir sayiya cevirir -> Q tablosunda satir numarasi olur
    def to_state(self, pos):
        return pos[0] * self.cols + pos[1]

    # Tersi: durum numarasindan (satir, sutun) konumuna
    def to_pos(self, state):
        return divmod(state, self.cols)

    # Yeni bolum baslatir, ajani baslangica koyar
    def reset(self):
        self.pos = self.start
        self.t = 0
        return self.to_state(self.pos)

    # Ajan bir hareket yapar. rng: rastgele sayi uretici (seed icin disaridan verilir)
    # Dondurur: yeni_durum, odul, terminal_mi, zaman_doldu_mu, hedefe_ulasti_mi
    def step(self, action, rng):
        # Kayma: slip olasiligiyla ajan istedigi yone degil, yanindaki bir yone gider
        if rng.random() < self.slip:
            action = (action + rng.choice([1, 3])) % 4

        dr, dc = ACTIONS[action]
        nr, nc = self.pos[0] + dr, self.pos[1] + dc

        # Harita disina ya da duvara carparsa yerinde kalir
        if 0 <= nr < self.rows and 0 <= nc < self.cols and self.grid[nr][nc] != "#":
            self.pos = (nr, nc)

        self.t += 1
        cell = self.grid[self.pos[0]][self.pos[1]]

        reward = self.step_reward
        terminal = False   # hedef ya da cukur -> bolum gercekten bitti
        success = False

        if cell == "G":
            reward, terminal, success = 1.0, True, True
        elif cell == "H":
            reward, terminal = -1.0, True

        # Adim siniri doldu -> bolum kesilir (bu "terminal" degil, sadece zaman bitti)
        truncated = (not terminal) and self.t >= self.max_steps

        return self.to_state(self.pos), reward, terminal, truncated, success

    # Bir durumdan hedefe Manhattan uzakligi (Nehir'in odul sekillendirmesi icin faydali)
    def distance_to_goal(self, state):
        r, c = self.to_pos(state)
        return abs(r - self.goal[0]) + abs(c - self.goal[1])

    # Haritayi ekrana yazdirir; ajanin yerini 'A' ile gosterir
    def render(self):
        for r in range(self.rows):
            row = ""
            for c in range(self.cols):
                row += "A" if (r, c) == self.pos else self.grid[r][c]
            print(row)
        print()
