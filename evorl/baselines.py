"""
baselines.py - Karsilastirma yontemleri: rastgele arama ve grid search

GA'nin "gercekten ise yarayip yaramadigini" gormek icin, ayni isi
GA OLMADAN yapan iki basit yontem. Uc yontem de:
  - AYNI parametre araligini (PARAM_SPACE) kullanir
  - AYNI butceyi kullanir (kac kez fitness() cagrildigi)
  - SADECE egitim haritalarinda arama yapar
Mohamed'in GA'si da PARAM_SPACE ve BUDGET'i buradan almali.
"""

import itertools
import numpy as np

from evorl.train import fitness

# Aranacak parametreler ve sinirlari: (en dusuk, en yuksek)
PARAM_SPACE = {
    "alpha":     (0.01, 0.9),
    "gamma":     (0.80, 0.999),
    "eps_decay": (0.90, 0.999),
}

# Her yontemin kac kez fitness() cagirabilecegi (adil karsilastirma icin esit)
BUDGET = 27

# Grid search icin her parametrenin 3 degeri -> 3 x 3 x 3 = 27 kombinasyon
GRID_VALUES = {
    "alpha":     [0.05, 0.3, 0.6],
    "gamma":     [0.85, 0.93, 0.99],
    "eps_decay": [0.93, 0.96, 0.99],
}


def random_search(budget=BUDGET, seed=0, verbose=True):
    """PARAM_SPACE icinden rastgele `budget` tane ayar dener, en iyisini dondurur."""
    rng = np.random.default_rng(seed)
    history = []   # (params, puan) - her denemenin kaydi
    for i in range(budget):
        # Her parametre icin kendi araliginda rastgele (duzgun dagilimli) bir deger
        params = {k: float(rng.uniform(lo, hi)) for k, (lo, hi) in PARAM_SPACE.items()}
        score = fitness(params)
        history.append((params, score))
        if verbose:
            print(f"  rastgele {i+1:2d}/{budget}: puan={score:6.3f}  {fmt(params)}")
    best = max(history, key=lambda h: h[1])   # en yuksek puanli ayar
    return best[0], best[1], history


def grid_search(verbose=True):
    """GRID_VALUES'daki tum kombinasyonlari dener, en iyisini dondurur."""
    keys = list(GRID_VALUES)
    combos = list(itertools.product(*GRID_VALUES.values()))   # 27 kombinasyon
    history = []
    for i, values in enumerate(combos):
        params = dict(zip(keys, values))
        score = fitness(params)
        history.append((params, score))
        if verbose:
            print(f"  grid {i+1:2d}/{len(combos)}: puan={score:6.3f}  {fmt(params)}")
    best = max(history, key=lambda h: h[1])
    return best[0], best[1], history


# Parametreleri ekrana kisa yazdirmak icin
def fmt(params):
    return ", ".join(f"{k}={v:.3f}" for k, v in params.items())
