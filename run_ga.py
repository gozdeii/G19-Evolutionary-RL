"""
run_ga.py - Mohamed'in deneyi: alpha, gamma, eps_decay'i genetik algoritmayla bul

    python run_ga.py

1) Egitim haritalarinda GA ile en iyi ayari bulur (butce = baselines.BUDGET, rastgele arama ve grid ile ayni)
2) Bulunan ayari test haritalarinda 10 seed ile olcer  -> results/test_runs_ga.csv, curves_ga.csv
3) Aramanin kaydini kaydeder                            -> results/search_history_ga.csv
4) best_params.json'a "ga" anahtariyla ekler (digerlerine dokunmaz)
Sonra:  python run_analysis.py   (Sila'nin tablo ve grafikleri GA'yi kendiliginden icerir)
"""

import csv
import json
import os

from evorl.baselines import PARAM_SPACE, BUDGET, fmt
from evorl.evaluate import measure
from evorl.ga import ga_search
from evorl.train import fitness

os.makedirs("results", exist_ok=True)

print(f"GA ({BUDGET} fitness cagrisi butcesi)...")
best, score, history = ga_search(PARAM_SPACE, fitness, budget=BUDGET, seed=0)
print(f"\nGA'nin buldugu: {fmt(best)}  egitim puani={score:.3f}  ({len(history)} degerlendirme)")

with open("results/search_history_ga.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["generation"] + list(PARAM_SPACE) + ["train_fitness"])
    for gen, p, s in history:
        w.writerow([gen] + [p[k] for k in PARAM_SPACE] + [s])

# Test haritalarinda olcum (Sila'nin ortak kodu)
runs, _ = measure("ga", best)
print(f"Test (4 harita x 10 seed): son odul={runs.final_return.mean():.3f}, "
      f"basari={runs.final_success.mean():.3f}")

# best_params.json'a GA'yi ekle, mevcut kayitlari koru
path = "results/best_params.json"
data = json.load(open(path)) if os.path.exists(path) else {}
data["ga"] = best
with open(path, "w") as f:
    json.dump(data, f, indent=2)
print("results/ klasorune kaydedildi.")
