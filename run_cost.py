"""
run_cost.py - HESAPLAMA MALIYETI (Sila)

    python run_cost.py          (baska agir program calismazken; ~2 dk)

Hoca egitim ve cikarim (inference) suresinin AYRI verilmesini istiyor. test_runs*.csv icindeki
train_time_sec farkli bilgisayarlarda olculdugu icin yontemler arasinda karsilastirilamaz;
bu dosya hepsini ayni bilgisayarda, art arda olcer.

  arama    : ayari bulmak icin yapilan fitness cagrisi sayisi x bir cagrinin suresi (bir kez odenir)
  egitim   : bir ajani 500 bolum egitme suresi
  cikarim  : egitilmis ajanin TEK bir karar verme suresi (Q tablosundan okuma)
Yazar: results/cost.csv
"""

import json
import time

import numpy as np
import pandas as pd

from evorl import evaluate as ev
from evorl.maps import test_maps
from evorl.reward import REWARD_SPACE, make_potential
from evorl.train import fitness, train

with open("results/best_params.json") as f:
    best = json.load(f)


def n_evals(method):
    """Aramada yapilan fitness cagrisi sayisi, kayitli arama gecmisinden."""
    if method == "default":
        return 0
    if method in ("random", "grid"):
        h = pd.read_csv("results/search_history.csv")
        return int((h["method"] == method).sum())
    return len(pd.read_csv(f"results/search_history_{method}.csv"))


def split(p):
    genes = {k: v for k, v in p.items() if k in REWARD_SPACE}
    return {k: v for k, v in p.items() if k not in REWARD_SPACE}, make_potential(genes) if genes else None


def decision_us(agent, env, n=2000):
    """Rastgele durumlarda n karar; karar basina mikrosaniye."""
    rng = np.random.default_rng(0)
    states = rng.integers(env.n_states, size=n).tolist()
    t0 = time.perf_counter()
    for s in states:
        agent.greedy(s, rng)
    return (time.perf_counter() - t0) / n * 1e6


methods = {m: split(best[m]) for m in ev.order(best)}
fitness({})                                     # isinma: ilk cagri yavas olabilir

rows = []
# Seed'ler dista: bilgisayar zamanla yavaslarsa/hizlanirsa butun yontemler esit etkilenir
for seed in ev.TEST_SEEDS:
    for env in test_maps():
        for m, (p, phi) in methods.items():
            out = train(p, env, seed, phi)
            rows.append(dict(method=m, seed=seed, train_sec=out["time_sec"],
                             steps=int(out["steps"].sum()), decision_us=decision_us(out["agent"], env)))
r = pd.DataFrame(rows).groupby(["method", "seed"]).mean().reset_index()

# Bir fitness cagrisinin suresi yontemler arasinda belirgin degismez; gurultuyu azaltmak icin
# hepsinin medyani ortak birim sure olarak kullanilir.
t = []
for _ in range(3):
    for p, phi in methods.values():
        t0 = time.perf_counter()
        fitness(p, potential=phi)
        t.append(time.perf_counter() - t0)
unit = float(np.median(t))

out = []
for m in methods:
    x, k = r[r.method == m], n_evals(m)
    out.append(dict(method=m, search_evals=k, fitness_sec=unit, search_sec=k * unit,
                    train_sec_mean=x.train_sec.mean(), train_sec_std=x.train_sec.std(ddof=1),
                    train_steps_mean=x.steps.mean(),
                    decision_us_mean=x.decision_us.mean(), decision_us_std=x.decision_us.std(ddof=1)))
out = pd.DataFrame(out)
out.to_csv("results/cost.csv", index=False)
print(out.round(3).to_string(index=False))
