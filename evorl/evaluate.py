"""
evaluate.py - ORTAK DEGERLENDIRME KODU (Sila)

1) Olcum     : measure("ga", params)  -> yontemi 4 test haritasi x 10 seed ile olcer, CSV'ye yazar
2) Istatistik: summarize(), compare() -> ortalama, std, %95 guven araligi, eslestirilmis fark
3) Grafik    : plot_*() fonksiyonlari -> figures/ klasorune PNG

Mohamed ve Nehir'in yapmasi gereken tek sey, en iyi ayarlarini bulunca:

    from evorl.evaluate import measure
    measure("ga", best_params)                              # Mohamed
    measure("reward", best_params, potential=senin_phi)     # Nehir

Sonra `python run_analysis.py` calistirilir; yeni yontem tablo ve grafiklere kendiliginden girer.

ISTATISTIK BIRIMI: seed. Ayni seed'in 4 haritadaki sonucu once ortalanir, geriye 10 bagimsiz
sayi kalir. 4 x 10 = 40 satiri bagimsiz saymak yanlis olurdu: haritalarin zorluk farki
rastgele gurultu gibi gorunur.
"""

import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from evorl.maps import test_maps
from evorl.train import run

TEST_SEEDS = list(range(100, 110))   # run_baselines.py ile ayni 10 seed
RESULTS, FIGURES = "results", "figures"

# olcu -> (grafik basligi, yuksek mi iyi?)
METRICS = {
    "final_return":   ("Son ödül", True),
    "final_success":  ("Son başarı oranı", True),
    "auc_success":    ("Eğitim boyunca ort. başarı", True),
    "episodes_to_80": ("%80 başarıya ulaşma (bölüm)", False),
}

# Her yontemin adi ve rengi SABIT: yeni yontem eklenince eskilerin rengi degismez
STYLE = {
    "default": ("Varsayılan", "#257de0"),
    "random":  ("Rastgele arama", "#f47230"),
    "grid":    ("Grid search", "#00b894"),
    "ga":      ("GA (parametre)", "#f2a600"),
    "reward":  ("GA (ödül)", "#ee7fac"),
    "both":    ("GA (ikisi)", "#008a17"),
}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def label(m):
    return STYLE.get(m, (m, "#6a4ce2"))[0]


def color(m):
    return STYLE.get(m, (m, "#6a4ce2"))[1]


def order(methods):
    """Yontemleri hep ayni sirada dondurur (bilinmeyenler sona)."""
    methods = list(methods)
    return [m for m in STYLE if m in methods] + sorted(m for m in methods if m not in STYLE)


# ------------------------------------------------------------------ 1) OLCUM
def measure(method, params, potential=None, maps=None, seeds=TEST_SEEDS, save=True):
    """Yontemi olcer. save=True ise results/test_runs_<method>.csv ve curves_<method>.csv yazar.
    Her yontemin kendi dosyasi oldugu icin kimse baskasinin sonucunun ustune yazmaz."""
    rows = run(params, test_maps() if maps is None else maps, seeds, potential)
    curves = pd.concat([pd.DataFrame({
        "method": method, "map": r["map"], "seed": r["seed"],
        "episode": np.arange(1, len(r["returns"]) + 1), "return": r["returns"].round(4),
    }) for r in rows], ignore_index=True)
    runs = pd.DataFrame([{k: v for k, v in r.items() if k != "returns"} for r in rows])
    runs.insert(0, "method", method)
    if save:
        os.makedirs(RESULTS, exist_ok=True)
        runs.to_csv(f"{RESULTS}/test_runs_{method}.csv", index=False)
        curves.to_csv(f"{RESULTS}/curves_{method}.csv", index=False)
    return runs, curves


def load_runs():
    """test_runs.csv (Gozde) + test_runs_<yontem>.csv dosyalarinin hepsi.
    Ayni yontem iki yerde varsa kendi dosyasindaki gecerlidir."""
    parts = [pd.read_csv(f"{RESULTS}/test_runs.csv")]
    parts += [pd.read_csv(f) for f in sorted(glob.glob(f"{RESULTS}/test_runs_*.csv"))]
    return pd.concat(parts, ignore_index=True).drop_duplicates(["method", "map", "seed"], keep="last")


def load_curves():
    files = sorted(glob.glob(f"{RESULTS}/curves_*.csv"))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


# ------------------------------------------------------------- 2) ISTATISTIK
def mean_ci(x, level=0.95):
    """Ortalama, std (ddof=1), guven araligi alt, ust. n kucuk oldugu icin t dagilimi."""
    x = np.asarray(x, dtype=float)
    m, s = x.mean(), x.std(ddof=1)
    h = stats.t.ppf((1 + level) / 2, len(x) - 1) * s / np.sqrt(len(x))
    return m, s, m - h, m + h


def per_seed(runs, metric):
    """Satir = seed, sutun = yontem; hucre = o seed'in haritalar uzerindeki ortalamasi."""
    t = runs.pivot_table(index="seed", columns="method", values=metric, aggfunc="mean")
    return t[order(t.columns)]


def summarize(runs):
    out = []
    for metric in METRICS:
        t = per_seed(runs, metric)
        for m in t:
            mean, sd, lo, hi = mean_ci(t[m].dropna())
            out.append(dict(metric=metric, method=m, n=t[m].count(), mean=mean, std=sd,
                            ci_low=lo, ci_high=hi))
    return pd.DataFrame(out)


def holm(p):
    """Holm duzeltmesi: cok sayida karsilastirmada sans eseri 'anlamli' cikmayi onler."""
    p = np.asarray(p, dtype=float)
    idx, adj, running = np.argsort(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(idx):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def compare(runs, baseline="default"):
    """Her yontem - baseline farki. Seed'ler ortak oldugu icin ESLESTIRILMIS karsilastirma.
    %95 araligi 0'i icermiyorsa fark tesadufle kolay aciklanamaz."""
    out = []
    for metric in METRICS:
        t, block = per_seed(runs, metric), []
        for m in t:
            if m == baseline:
                continue
            d = (t[m] - t[baseline]).dropna()
            mean, sd, lo, hi = mean_ci(d)
            block.append(dict(metric=metric, method=m, diff=mean, std=sd, ci_low=lo, ci_high=hi,
                              p=stats.ttest_1samp(d, 0).pvalue))
        for row, a in zip(block, holm([b["p"] for b in block])):
            row["p_holm"] = a
        out += block
    return pd.DataFrame(out)


# ---------------------------------------------------------------- 3) GRAFIK
def _style(ax, grid="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(colors=INK2, length=0, labelsize=9)
    ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _save(fig, name):
    os.makedirs(FIGURES, exist_ok=True)
    fig.savefig(f"{FIGURES}/{name}.png", dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"  {FIGURES}/{name}.png")


def plot_learning_curves(curves, window=25, name="ogrenme_egrileri"):
    """Seed basina egri (4 harita ortalamasi) -> kayan ortalama -> seed'ler arasi ort. ve %95 güven aralığı."""
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for m in order(curves.method.unique()):
        c = curves[curves.method == m].pivot_table(index="episode", columns="seed", values="return")
        c = c.rolling(window).mean().dropna()
        half = stats.t.ppf(0.975, c.shape[1] - 1) * c.std(axis=1, ddof=1) / np.sqrt(c.shape[1])
        ax.fill_between(c.index, c.mean(axis=1) - half, c.mean(axis=1) + half,
                        color=color(m), alpha=0.15, lw=0)
        ax.plot(c.index, c.mean(axis=1), color=color(m), lw=2, label=label(m))
    _style(ax)
    ax.set_xlabel("Eğitim bölümü", color=INK2)
    ax.set_ylabel(f"Bölüm ödülü ({window} bölümlük kayan ort.)", color=INK2)
    ax.set_title("Test haritalarında öğrenme eğrileri (bant: %95 güven aralığı, 10 seed)",
                 loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, loc="lower right", labelcolor=INK2)
    _save(fig, name)


def plot_final(runs, name="son_performans"):
    """Soluk nokta = tek seed; koyu nokta + cizgi = ortalama ve %95 güven aralığı."""
    keys = ["final_return", "final_success", "episodes_to_80"]
    k = runs.method.nunique()
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 1.5 + 0.55 * k), sharey=True)
    for ax, metric in zip(axes, keys):
        t = per_seed(runs, metric)
        for i, m in enumerate(t):
            x = t[m].dropna()
            mean, _, lo, hi = mean_ci(x)
            ax.scatter(x, i + np.linspace(-0.2, 0.2, len(x)), s=16, color=color(m), alpha=0.35, lw=0)
            ax.plot([lo, hi], [i, i], color=color(m), lw=2.5, solid_capstyle="round")
            ax.scatter([mean], [i], s=70, color=color(m), edgecolor="white", lw=1.5, zorder=3)
        _style(ax, "x")
        title, up = METRICS[metric]
        ax.set_title(f"{title}\n({'yüksek' if up else 'düşük'} = iyi)", loc="left", fontsize=10, color=INK)
        ax.set_yticks(range(t.shape[1]), [label(m) for m in t])
    axes[0].invert_yaxis()
    fig.tight_layout()
    _save(fig, name)


def plot_differences(cmp, name="varsayilana_gore_fark"):
    keys = ["final_return", "auc_success", "episodes_to_80"]
    methods = order(cmp.method.unique())
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 1.5 + 0.55 * len(methods)), sharey=True)
    for ax, metric in zip(axes, keys):
        for i, m in enumerate(methods):
            r = cmp[(cmp.metric == metric) & (cmp.method == m)].iloc[0]
            ax.plot([r.ci_low, r.ci_high], [i, i], color=color(m), lw=2.5, solid_capstyle="round")
            ax.scatter([r["diff"]], [i], s=70, color=color(m), edgecolor="white", lw=1.5, zorder=3)
        ax.axvline(0, color=INK2, lw=1.5, ls=(0, (6, 4)), zorder=1)
        _style(ax, "x")
        title, up = METRICS[metric]
        ax.set_title(f"{title}\n({'sağ' if up else 'sol'} = varsayılandan iyi)",
                     loc="left", fontsize=10, color=INK)
        ax.set_yticks(range(len(methods)), [label(m) for m in methods])
    axes[0].set_ylim(len(methods) - 0.5, -0.5)
    fig.tight_layout()
    _save(fig, name)


def plot_by_map(runs, name="harita_bazinda"):
    maps, methods = sorted(runs["map"].unique()), order(runs.method.unique())
    fig, axes = plt.subplots(1, len(maps), figsize=(10.5, 1.5 + 0.5 * len(methods)), sharey=True, sharex=True)
    for ax, mp in zip(axes, maps):
        for i, m in enumerate(methods):
            x = runs[(runs["map"] == mp) & (runs.method == m)].final_return
            mean, _, lo, hi = mean_ci(x)
            ax.plot([lo, hi], [i, i], color=color(m), lw=2.5, solid_capstyle="round")
            ax.scatter([mean], [i], s=70, color=color(m), edgecolor="white", lw=1.5, zorder=3)
        _style(ax, "x")
        ax.set_title(mp, loc="left", fontsize=10, color=INK)
        ax.set_yticks(range(len(methods)), [label(m) for m in methods])
        ax.set_xlabel("Son ödül", color=INK2, fontsize=9)
    axes[0].set_ylim(len(methods) - 0.5, -0.5)
    fig.tight_layout()
    _save(fig, name)


def plot_generalization(gen, name="genelleme"):
    """Aramanin gordugu puan -> ayni haritalar yeni seed -> yeni haritalar.
    Dusus 1->2 arasindaysa sorun az seed (sans), 2->3 arasindaysa haritalarin farki."""
    steps = ["Eğitim haritaları\nseed 0-4 (arama puanı)", "Eğitim haritaları\nyeni 10 seed", "Test haritaları\nyeni 10 seed"]
    cols = ["search_score", "train_new_seeds", "test"]
    fig, ax = plt.subplots(figsize=(7.2, 4))
    for _, r in gen.iterrows():
        ax.plot(range(3), r[cols].astype(float), color=color(r.method), lw=2, marker="o", ms=8,
                mec="white", mew=1.5, label=label(r.method))
    _style(ax)
    ax.set_xticks(range(3), steps)
    ax.set_xlim(-0.3, 2.3)
    ax.set_ylabel("Fitness puanı (son ödül + ort. başarı)", color=INK2)
    ax.set_title("Arama puanı yeni seed ve yeni haritada ne kadar korunuyor?", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, labelcolor=INK2)
    _save(fig, name)
