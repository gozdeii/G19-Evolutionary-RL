"""
run_baselines.py - Gozde'nin ana deneyi

1) Egitim haritalarinda rastgele arama ve grid search ile en iyi ayarlari bul
2) Uc yontemi (varsayilan, rastgele, grid) TEST haritalarinda 10 yeni seed ile olc
3) Sonuclari results/ klasorune kaydet (Sila grafikleri buradan cizecek)
"""

import csv
import json
import os
import numpy as np

from evorl.maps import test_maps
from evorl.train import run, DEFAULT_PARAMS
from evorl.baselines import random_search, grid_search, fmt, BUDGET

os.makedirs("results", exist_ok=True)

# ---------- 1) Arama (sadece egitim haritalarinda) ----------
print(f"Rastgele arama ({BUDGET} deneme)...")
rand_best, rand_score, rand_hist = random_search()

print(f"\nGrid search ({BUDGET} deneme)...")
grid_best, grid_score, grid_hist = grid_search()

methods = {
    "default": {k: DEFAULT_PARAMS[k] for k in ("alpha", "gamma", "eps_decay")},
    "random":  rand_best,
    "grid":    grid_best,
}

print("\nBulunan en iyi ayarlar:")
for name, p in methods.items():
    print(f"  {name:8s} {fmt(p)}")

# En iyi ayarlari kaydet. Dosyadaki diger yontemlerin kayitlari (ga, reward...) korunur,
# sadece bu dosyanin uc yontemi guncellenir.
path = "results/best_params.json"
saved = json.load(open(path)) if os.path.exists(path) else {}
saved.update(methods)
with open(path, "w") as f:
    json.dump(saved, f, indent=2)

# Arama gecmisini kaydet (hangi ayar kac puan aldi)
with open("results/search_history.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["method", "alpha", "gamma", "eps_decay", "train_fitness"])
    for name, hist in [("random", rand_hist), ("grid", grid_hist)]:
        for p, score in hist:
            w.writerow([name, p["alpha"], p["gamma"], p["eps_decay"], score])

# ---------- 2) Test: gorulmemis haritalar + yeni seed'ler ----------
TEST_SEEDS = list(range(100, 110))   # 10 seed; aramada kullanilan 0,1,2'den farkli
maps = test_maps()
all_rows = {}

print(f"\nTest haritalarinda olcum ({len(maps)} harita x {len(TEST_SEEDS)} seed)...")
for name, p in methods.items():
    all_rows[name] = run(p, maps, TEST_SEEDS)

# ---------- 3) Kaydet ----------
# Her calistirmanin ayri satiri (Sila istatistigi bundan hesaplayacak)
with open("results/test_runs.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["method", "map", "seed", "final_success", "final_return",
                "auc_success", "episodes_to_80", "train_time_sec"])
    for name, rows in all_rows.items():
        for r in rows:
            w.writerow([name, r["map"], r["seed"], r["final_success"], r["final_return"],
                        r["auc_success"], r["episodes_to_80"], r["train_time_sec"]])

# Ogrenme egrileri: her yontem icin bolum bolum ortalama odul
curves = {name: np.mean([r["returns"] for r in rows], axis=0) for name, rows in all_rows.items()}
with open("results/learning_curves.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["episode"] + list(curves))
    for ep in range(len(next(iter(curves.values())))):
        w.writerow([ep + 1] + [round(curves[n][ep], 4) for n in curves])

# ---------- Ozet tablo ----------
print(f"\n{'yontem':8s} {'basari':>14s} {'odul':>14s} {'80% e ulasma':>16s}")
for name, rows in all_rows.items():
    s = [r["final_success"] for r in rows]
    g = [r["final_return"] for r in rows]
    e = [r["episodes_to_80"] for r in rows]
    print(f"{name:8s} {np.mean(s):6.3f} ± {np.std(s):5.3f} "
          f"{np.mean(g):6.3f} ± {np.std(g):5.3f} {np.mean(e):8.1f} ± {np.std(e):5.1f}")

print("\nSonuclar results/ klasorune kaydedildi.")
