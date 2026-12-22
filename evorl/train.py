"""
train.py - Projenin ORTAK ARAYUZU
Mohamed (GA), Nehir (odul sekillendirme) ve Sila (degerlendirme) bu fonksiyonlari kullanir.

params sozlugu (tum yontemler ayni anahtarlari kullanir):
  alpha      : ogrenme orani
  gamma      : gelecekteki odulun onemi
  eps_start  : baslangic kesif orani
  eps_min    : en dusuk kesif orani
  eps_decay  : her bolumden sonra epsilon bu sayiyla carpilir
  episodes   : egitim bolum sayisi (BUTCE - tum yontemlerde ayni tutulmali)

Kullanim:
  from evorl.train import train, run, fitness, DEFAULT_PARAMS
  sonuc = train(DEFAULT_PARAMS, env, seed=0)
  puan  = fitness({"alpha": 0.3, "gamma": 0.95, "eps_decay": 0.98})
"""

import time
import numpy as np

from evorl.agent import QLearningAgent
from evorl.maps import train_maps

# Elle secilmis, "normal Q-learning" icin varsayilan ayarlar (karsilastirma tabani)
DEFAULT_PARAMS = {
    "alpha": 0.1,
    "gamma": 0.99,
    "eps_start": 1.0,
    "eps_min": 0.05,
    "eps_decay": 0.99,
    "episodes": 500,
}


# Eksik anahtarlari varsayilanlarla doldurur.
# Boylece GA sadece degistirdigi parametreleri verebilir, ornek: {"alpha": 0.3}
def complete_params(params):
    full = dict(DEFAULT_PARAMS)
    full.update(params)
    return full


def train(params, env, seed, potential=None):
    """
    Tek bir haritada, tek bir seed ile ajani egitir.

    potential: (Nehir icin) odul sekillendirme fonksiyonu, phi(env, state) -> sayi.
               Verilirse ajan su odulle OGRENIR:  r + gamma*phi(s') - phi(s)
               Ama kayitlara (returns) her zaman ORIJINAL odul yazilir,
               boylece tum yontemler adil sekilde ayni olcuyle karsilastirilir.

    Dondurur (sozluk):
      returns   : her bolumun toplam (orijinal) odulu   -> ogrenme egrisi
      successes : her bolumde hedefe ulasti mi (1/0)
      steps     : her bolumde atilan adim sayisi
      agent     : egitilmis ajan (Q tablosu icinde)
      time_sec  : egitim suresi (saniye)
    """
    p = complete_params(params)
    rng = np.random.default_rng(seed)   # ayni seed -> ayni sonuc (tekrarlanabilirlik)
    agent = QLearningAgent(env.n_states, env.n_actions, p["alpha"], p["gamma"])

    returns, successes, steps = [], [], []
    epsilon = p["eps_start"]
    t0 = time.perf_counter()

    for ep in range(p["episodes"]):
        s = env.reset()
        total = 0.0
        while True:
            a = agent.act(s, epsilon, rng)
            s2, r, terminal, truncated, success = env.step(a, rng)
            total += r                                  # kayit icin orijinal odul

            r_learn = r
            if potential is not None:                   # odul sekillendirme (opsiyonel)
                phi_next = 0.0 if terminal else potential(env, s2)
                r_learn = r + p["gamma"] * phi_next - potential(env, s)

            agent.update(s, a, r_learn, s2, terminal)
            s = s2
            if terminal or truncated:
                break

        returns.append(total)
        successes.append(int(success))
        steps.append(env.t)
        epsilon = max(p["eps_min"], epsilon * p["eps_decay"])   # kesfi azalt

    return {
        "returns": np.array(returns),
        "successes": np.array(successes),
        "steps": np.array(steps),
        "agent": agent,
        "time_sec": time.perf_counter() - t0,
    }


def evaluate_greedy(agent, env, seed, n_episodes=100):
    """
    Egitim bittikten sonra ajani KESIF OLMADAN (epsilon=0) test eder.
    Q tablosu artik degismez, sadece ogrendigini uygular.
    Dondurur: (basari orani, ortalama odul)
    """
    rng = np.random.default_rng(seed + 10_000)   # egitimden farkli rastgelelik
    wins, totals = 0, []
    for _ in range(n_episodes):
        s = env.reset()
        total = 0.0
        while True:
            a = agent.greedy(s, rng)
            s, r, terminal, truncated, success = env.step(a, rng)
            total += r
            if terminal or truncated:
                break
        wins += success
        totals.append(total)
    return wins / n_episodes, float(np.mean(totals))


def episodes_to_threshold(successes, window=50, threshold=0.8):
    """
    OGRENME HIZI olcusu: son `window` bolumun basari orani ilk kez
    `threshold` degerini gectiginde kacinci bolumdeydik?
    Hic gecemediyse toplam bolum sayisini dondurur (en kotu durum).
    Dusuk = daha hizli ogrenme.
    """
    s = np.asarray(successes, dtype=float)
    if len(s) < window:
        return len(s)
    moving = np.convolve(s, np.ones(window) / window, mode="valid")
    hit = np.flatnonzero(moving >= threshold)
    return int(hit[0] + window) if len(hit) else len(s)


def run(params, maps, seeds, potential=None):
    """
    Ayni parametrelerle birden cok harita x birden cok seed calistirir.
    Her (harita, seed) cifti icin bir satir sonuc dondurur.
    Sila'nin degerlendirme kodu bu listeyi tabloya/CSV'ye cevirebilir.
    """
    rows = []
    for env in maps:
        for seed in seeds:
            out = train(params, env, seed, potential)
            win_rate, mean_ret = evaluate_greedy(out["agent"], env, seed)
            rows.append({
                "map": env.name,
                "seed": seed,
                "final_success": win_rate,                 # egitim sonrasi basari orani
                "final_return": mean_ret,                  # egitim sonrasi ortalama odul
                "auc_success": float(out["successes"].mean()),   # egitim boyunca ort. basari
                "episodes_to_80": episodes_to_threshold(out["successes"]),
                "train_time_sec": out["time_sec"],
                "returns": out["returns"],                 # ogrenme egrisi (grafik icin)
            })
    return rows


def fitness(params, maps=None, seeds=(0, 1, 2, 3, 4), potential=None):
    """
    GA, rastgele arama ve grid search icin TEK SAYILIK PUAN.
    Sadece EGITIM haritalarinda hesaplanir (test haritalarina dokunmaz!).
    Puan = egitim sonrasi ortalama odul (final_return)
         + egitim boyunca ortalama basari (auc_success, ogrenme hizi).
    5 seed uzerinden ortalama. Yuksek = daha iyi.
    """
    if maps is None:
        maps = train_maps()
    rows = run(params, maps, seeds, potential)
    return float(np.mean([r["final_return"] + r["auc_success"] for r in rows]))
