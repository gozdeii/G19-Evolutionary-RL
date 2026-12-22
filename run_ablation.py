"""
run_ablation.py - ABLASYON DENEYI (Sila)

Soru: Iyilesme nereden geliyor? Parametre evriminden mi, odul evriminden mi, ikisinden mi?

  kosul    evrilen genler                 digerleri
  none     -                              hepsi varsayilan (normal Q-learning)
  ga       alpha, gamma, eps_decay        odul sekillendirme yok
  reward   odul genleri                   parametreler varsayilan
  both     hepsi                          -

Adalet: her kosul AYNI butceyi (BUDGET fitness cagrisi) kullanir, arama yalnizca egitim
haritalarinda yapilir, test her zaman ORIJINAL odulle olculur.
Tekrar: arama 10 farkli GA seed'i ile bastan yapilir. Tek arama sansli/sanssiz olabilir;
bu yuzden istatistik birimi GA calistirmasidir (n = 10).

    python run_ablation.py            # tam deney (2 cekirdekte ~10-15 dk)
    python run_ablation.py --quick    # 1-2 dk'lik deneme, sonuc dosyalarina dokunmaz
    python run_ablation.py --plot     # yalnizca tablo ve grafik

Yarida kesilirse ayni komutla kaldigi yerden devam eder. GA'yi, odul fonksiyonunu veya
araliklari degistirirseniz once results/ablation_runs.csv ve ablation_best.csv'yi silin.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from evorl import evaluate as ev
from evorl.baselines import BUDGET, PARAM_SPACE
from evorl.maps import test_maps
from evorl.train import DEFAULT_PARAMS, fitness, run

# ===================== BAGLANTI NOKTASI =====================
# Mohamed ve Nehir'in kodu gelince SADECE bu satirlar degisecek. Beklenen imzalar:
#   evolve(space, score, budget, seed) -> (en_iyi_genler_sozlugu, puan)
#   make_potential(genler)             -> phi(env, state)
#   REWARD_SPACE = {"gen": (alt, ust), ...}
from evorl.ablation_temp import REWARD_SPACE, evolve, make_potential
TEMPORARY = True      # gercek moduller baglaninca False yap (grafikteki "geçici" uyarisi kalkar)
# ============================================================

SPACES = {"ga": PARAM_SPACE, "reward": REWARD_SPACE, "both": {**PARAM_SPACE, **REWARD_SPACE}}
NAMES = {"none": "Hiçbiri", "ga": "Yalnız parametre", "reward": "Yalnız ödül", "both": "İkisi birlikte"}
GA_SEEDS = list(range(10))
KEEP = list(ev.METRICS)
# Gecici sonuclar ayri dosyada durur; gercek modullerin sonuclariyla karismaz
OUT = "results/ablation_temp" if TEMPORARY else "results/ablation"


def split(genes):
    """Karisik gen sozlugunu (Q-learning parametreleri, phi) olarak ayirir."""
    params = {k: v for k, v in genes.items() if k in PARAM_SPACE}
    reward = {k: v for k, v in genes.items() if k in REWARD_SPACE}
    return params, (make_potential(reward) if reward else None)


def score(genes):
    params, phi = split(genes)
    return fitness(params, potential=phi)


def test_rows(cond, ga_seed, genes, seeds):
    params, phi = split(genes)
    return [dict(condition=cond, ga_seed=ga_seed, map=r["map"], seed=r["seed"], **{k: r[k] for k in KEEP})
            for r in run(params or DEFAULT_PARAMS, test_maps(), seeds, phi)]


def job(args):
    cond, ga_seed, budget, seeds = args
    if cond == "none":
        return test_rows(cond, -1, {}, seeds), None
    genes, s = evolve(SPACES[cond], score, budget, ga_seed)
    return test_rows(cond, ga_seed, genes, seeds), dict(condition=cond, ga_seed=ga_seed, train_fitness=s, **genes)


def analyse(rows):
    """Her GA calistirmasi icin 40 testin (4 harita x 10 seed) ortalamasi; sonra GA'lar arasi istatistik."""
    base = rows[rows.condition == "none"]
    arms = rows[rows.condition != "none"].groupby(["condition", "ga_seed"])[KEEP].mean()
    out = []
    for metric in KEEP:
        b = base[metric].mean()
        t = arms[metric].unstack(0)
        effects = {
            "ga - none": t.ga - b, "reward - none": t.reward - b, "both - none": t.both - b,
            "both - ga": t.both - t.ga, "both - reward": t.both - t.reward,
            "etkilesim": t.both - t.ga - t.reward + b,   # 0'dan buyukse birlikte, tek tek toplamdan fazla
        }
        out.append(dict(metric=metric, effect="none (duzey)", mean=b))
        for name, d in effects.items():
            m, sd, lo, hi = ev.mean_ci(d)
            out.append(dict(metric=metric, effect=name, mean=m, std=sd, ci_low=lo, ci_high=hi))
    return arms, pd.DataFrame(out)


def plot(rows, arms):
    plt = ev.plt
    base = rows[rows.condition == "none"]
    keys = ["final_return", "auc_success", "episodes_to_80"]
    conds = ["ga", "reward", "both"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), sharey=True)
    for ax, metric in zip(axes, keys):
        ref = base[metric].mean()
        ax.axvline(ref, color=ev.INK2, lw=1.5, ls=(0, (6, 4)), zorder=1)
        ax.text(ref, 2.68, f"Hiçbiri: {ref:.2f}" if ref < 10 else f"Hiçbiri: {ref:.0f}",
                ha="center", va="bottom", fontsize=8.5, color=ev.INK2,
                bbox=dict(fc="white", ec="none", pad=1))
        for i, c in enumerate(conds):
            x = arms.loc[c, metric]
            m, _, lo, hi = ev.mean_ci(x)
            ax.scatter(x, i + np.linspace(-0.2, 0.2, len(x)), s=16, color=ev.color(c), alpha=0.35, lw=0)
            ax.plot([lo, hi], [i, i], color=ev.color(c), lw=2.5, solid_capstyle="round")
            ax.scatter([m], [i], s=70, color=ev.color(c), edgecolor="white", lw=1.5, zorder=3)
        ev._style(ax, "x")
        title, up = ev.METRICS[metric]
        ax.set_title(f"{title}\n({'yüksek' if up else 'düşük'} = iyi)", loc="left", fontsize=10, color=ev.INK)
        ax.set_yticks(range(3), [NAMES[c] for c in conds])
    axes[0].set_ylim(2.75, -0.5)
    if TEMPORARY:
        fig.text(0.5, -0.03, "GEÇİCİ SONUÇ: yedek GA ve yedek ödül fonksiyonu ile üretildi",
                 ha="center", fontsize=9, color=ev.INK)
    fig.tight_layout()
    ev._save(fig, "ablasyon_gecici" if TEMPORARY else "ablasyon")


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    if "--plot" not in sys.argv:
        ga_seeds = GA_SEEDS[:2] if quick else GA_SEEDS
        budget, seeds = (10, [100, 101]) if quick else (BUDGET, ev.TEST_SEEDS)
        jobs = [("none", -1, budget, seeds)] + [(c, g, budget, seeds) for g in ga_seeds for c in SPACES]
        done = set()
        if not quick and os.path.exists(f"{OUT}_runs.csv"):
            old = pd.read_csv(f"{OUT}_runs.csv")
            done = set(zip(old.condition, old.ga_seed))
            print(f"{len(done)} calistirma zaten kayitli, atlaniyor.")
        jobs = [j for j in jobs if (j[0], j[1]) not in done]
        rows = []
        with ProcessPoolExecutor(os.cpu_count()) as ex:
            for i, (r, b) in enumerate(ex.map(job, jobs), 1):
                rows += r
                if b:
                    print(f"[{i}/{len(jobs)}] {b['condition']:6s} GA seed {b['ga_seed']}: "
                          f"egitim puani {b['train_fitness']:.3f}", flush=True)
                if quick:
                    continue
                # Her calistirma biter bitmez kaydedilir
                if b:
                    cols = ["condition", "ga_seed", "train_fitness", *SPACES["both"]]
                    pd.DataFrame([b]).reindex(columns=cols).to_csv(
                        f"{OUT}_best.csv", mode="a", index=False, header=not os.path.exists(f"{OUT}_best.csv"))
                pd.DataFrame(r).to_csv(
                    f"{OUT}_runs.csv", mode="a", index=False, header=not os.path.exists(f"{OUT}_runs.csv"))
        if quick:
            print(analyse(pd.DataFrame(rows))[1].round(3).to_string(index=False))
            print("Deneme bitti; dosya yazilmadi.")
            sys.exit()
    rows = pd.read_csv(f"{OUT}_runs.csv")
    arms, effects = analyse(rows)
    effects.to_csv(f"{OUT}_effects.csv", index=False)
    print(effects.round(3).to_string(index=False))
    plot(rows, arms)
