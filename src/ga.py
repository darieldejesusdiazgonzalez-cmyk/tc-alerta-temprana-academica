"""Módulo 3 (Opción A): Algoritmo Genético propio para selección de características.
Cromosoma binario sobre las columnas ORIGINALES; fitness = F1 (CV) - lambda * fracción de atributos."""
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from .models import make_pipeline, SEED

def fitness(mask, X, y, model, lam=0.02, cv=None):
    if mask.sum() == 0:
        return 0.0
    cols = X.columns[mask.astype(bool)]
    f1 = cross_val_score(make_pipeline(X[cols], model), X[cols], y, cv=cv, scoring="f1").mean()
    return f1 - lam * mask.sum() / len(mask)

def run_ga(X, y, model, pop=20, gens=15, cx=0.8, mut=None, elite=2, tour=3, lam=0.02, seed=SEED, log=print):
    rng = np.random.default_rng(seed)
    n = X.shape[1]; mut = mut or 1.0 / n
    cv = StratifiedKFold(3, shuffle=True, random_state=seed)
    P = rng.integers(0, 2, (pop, n)); P[0] = 1                       # un individuo con todo
    cache = {}
    def fit(ind):
        k = ind.tobytes()
        if k not in cache: cache[k] = fitness(ind, X, y, model, lam, cv)
        return cache[k]
    hist = []
    for g in range(gens):
        F = np.array([fit(i) for i in P])
        hist.append((g, F.max(), F.mean(), int(P[F.argmax()].sum())))
        log(f"gen {g:02d} best={F.max():.4f} mean={F.mean():.4f} n_feat={hist[-1][3]}")
        order = np.argsort(-F); new = [P[i].copy() for i in order[:elite]]
        while len(new) < pop:
            pick = lambda: P[max(rng.choice(pop, tour, replace=False), key=lambda i: F[i])]
            a, b = pick().copy(), pick().copy()
            if rng.random() < cx:                                     # cruce uniforme
                m = rng.random(n) < 0.5; a[m], b[m] = b[m], a[m].copy()
            for c in (a, b):
                flip = rng.random(n) < mut; c[flip] ^= 1
                new.append(c)
        P = np.array(new[:pop])
    F = np.array([fit(i) for i in P]); best = P[F.argmax()]
    return list(X.columns[best.astype(bool)]), hist
