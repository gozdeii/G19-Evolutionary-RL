"""
run_analysis.py - Tum yontemlerin istatistik tablolari ve grafikleri (Sila)

    python run_analysis.py

Okur : results/test_runs*.csv, results/curves_*.csv, results/best_params.json
Yazar: results/summary.csv, results/comparison.csv, results/generalization.csv, figures/*.png
"""

import json
import os

import pandas as pd

from evorl import evaluate as ev
from evorl.maps import train_maps
from evorl.reward import REWARD_SPACE, make_potential
from evorl.train import fitness

with open("results/best_params.json") as f:
    best = json.load(f)

# learning_curves.csv yalnizca ortalama egriyi tutuyor; guven bandi icin seed basina egri lazim.
# Kayitli ayarlarla yeniden calistiriyoruz (seed sabit -> test_runs.csv ile ayni sonuclar cikar).
old = pd.read_csv("results/test_runs.csv").set_index(["method", "map", "seed"])
for m in ("default", "random", "grid"):
    if not os.path.exists(f"results/curves_{m}.csv"):
        print(f"{m}: seed basina egriler uretiliyor...")
        new, curves = ev.measure(m, best[m], save=False)
        gap = (new.set_index(["method", "map", "seed"]).final_return
               - old.loc[[m]].final_return).abs().max()
        print(f"  kayitli sonuclarla en buyuk fark: {gap:.1e}")
        if gap > 1e-9:
            raise SystemExit(f"{m}: sonuclar test_runs.csv ile ayni degil; "
                             "run_baselines.py yeniden calistirilmali.")
        curves.to_csv(f"results/curves_{m}.csv", index=False)

runs = ev.load_runs()
summary, comparison = ev.summarize(runs), ev.compare(runs)
summary.to_csv("results/summary.csv", index=False)
comparison.to_csv("results/comparison.csv", index=False)

# Uc sutun da AYNI olcu: fitness puani = final_return + auc_success (bkz. train.fitness)
# Genelleme: best_params.json'daki yontemler. Odul genleri (w_goal, w_pit) varsa phi kurulur.
print("Genelleme olcumu...")
gen = []
for m, p in best.items():
    genes = {k: v for k, v in p.items() if k in REWARD_SPACE}
    p = {k: v for k, v in p.items() if k not in REWARD_SPACE}
    phi = make_potential(genes) if genes else None
    tr, _ = ev.measure(m, p, potential=phi, maps=train_maps(), save=False)
    te = runs[runs.method == m]
    if len(te):
        gen.append(dict(method=m, search_score=fitness(p, potential=phi), train_new_seeds=(tr.final_return + tr.auc_success).mean(),
                        test=(te.final_return + te.auc_success).mean()))
gen = pd.DataFrame(gen)
gen.to_csv("results/generalization.csv", index=False)

print("\n=== Ortalama ± std [%95 guven araligi] (n = seed) ===")
for metric, g in summary.groupby("metric", sort=False):
    print(metric)
    for r in g.itertuples():
        print(f"  {r.method:8s} {r.mean:8.3f} ± {r.std:6.3f}  [{r.ci_low:8.3f}, {r.ci_high:8.3f}]  n={r.n}")
print("\n=== Varsayilana gore fark [%95 guven araligi], Holm duzeltmeli p ===")
for r in comparison.itertuples():
    print(f"  {r.metric:15s} {r.method:8s} {r.diff:+8.3f}  [{r.ci_low:+8.3f}, {r.ci_high:+8.3f}]  p={r.p_holm:.4f}")
print("\n=== Genelleme ===")
print(gen.round(3).to_string(index=False))

print("\nGrafikler:")
ev.plot_learning_curves(ev.load_curves())
ev.plot_final(runs)
ev.plot_differences(comparison)
ev.plot_by_map(runs)
ev.plot_generalization(gen)
