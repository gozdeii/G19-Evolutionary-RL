"""
ga.py - Genetik algoritma motoru (Mohamed)

Genel bir GA: gen sayisi ve araliklari disaridan verilir (sozluk: ad -> (en dusuk, en yuksek)).
Bu yuzden Nehir odul parametrelerini PARAM_SPACE'e yeni anahtar olarak ekleyince
motora dokunmak gerekmez.

Butce: fitness() en fazla `budget` kez cagrilir (baselines.BUDGET ile ayni, adil karsilastirma).
Elit bireylerin puani saklanir, bir sonraki nesilde tekrar hesaplanmaz.
"""

import random


def ga_search(param_space, fitness_fn, budget, pop_size=6, elitism=1,
              tournament_k=3, crossover_rate=0.8, mutation_rate=0.3,
              mutation_sigma=0.1, seed=0, verbose=True):
    """
    Dondurur: (en iyi parametreler, en iyi puan, gecmis)
    gecmis: her degerlendirmenin (nesil, parametreler, puan) kaydi
    """
    rng = random.Random(seed)
    keys = list(param_space)
    bounds = [param_space[k] for k in keys]

    to_dict = lambda ind: dict(zip(keys, ind))
    # Nesil sayisi butceden cikar: ilk nesil pop_size, sonrakiler (pop_size - elitism) degerlendirme
    generations = 1 + (budget - pop_size) // (pop_size - elitism)

    history, n_evals = [], 0

    def evaluate(ind, gen):
        nonlocal n_evals
        score = fitness_fn(to_dict(ind))
        n_evals += 1
        history.append((gen, to_dict(ind), score))
        return score

    def select(pop, fits):
        # SECIM (turnuva): k rastgele birey sec, en iyisini al
        idx = rng.sample(range(len(pop)), tournament_k)
        return pop[max(idx, key=lambda i: fits[i])]

    def crossover(p1, p2):
        # CAPRAZLAMA: her gen icin iki ebeveynin rastgele agirlikli ortalamasi
        if rng.random() > crossover_rate:
            return p1[:], p2[:]
        c1, c2 = [], []
        for a, b in zip(p1, p2):
            w = rng.random()
            c1.append(w * a + (1 - w) * b)
            c2.append((1 - w) * a + w * b)
        return c1, c2

    def mutate(ind):
        # MUTASYON: Gauss gurultusu, sinirlar icinde tutulur
        out = []
        for g, (lo, hi) in zip(ind, bounds):
            if rng.random() < mutation_rate:
                g += rng.gauss(0, mutation_sigma * (hi - lo))
            out.append(min(hi, max(lo, g)))
        return out

    pop = [[rng.uniform(lo, hi) for lo, hi in bounds] for _ in range(pop_size)]
    fits = [evaluate(ind, 0) for ind in pop]

    for gen in range(1, generations):
        order = sorted(range(pop_size), key=lambda i: fits[i], reverse=True)
        if verbose:
            print(f"  nesil {gen}: en iyi puan={fits[order[0]]:.3f}  (degerlendirme: {n_evals})")
        # ELITIZM: en iyiler aynen ve puanlariyla gecer
        new_pop = [pop[i][:] for i in order[:elitism]]
        new_fits = [fits[i] for i in order[:elitism]]
        while len(new_pop) < pop_size:
            c1, c2 = crossover(select(pop, fits), select(pop, fits))
            for child in (mutate(c1), mutate(c2)):
                if len(new_pop) < pop_size:
                    new_pop.append(child)
                    new_fits.append(evaluate(child, gen))
        pop, fits = new_pop, new_fits

    best = max(range(pop_size), key=lambda i: fits[i])
    if verbose:
        print(f"  nesil {generations}: en iyi puan={fits[best]:.3f}  (degerlendirme: {n_evals})")
    return to_dict(pop[best]), fits[best], history
