"""Implementación Mamdani en NumPy con las MISMAS funciones y reglas que src/fuzzy.py.
Se usa solo para verificación cuando scikit-fuzzy no está instalado."""
import numpy as np

def trimf(x, a, b, c):
    x = np.asarray(x, float)
    l = np.where(b > a, (x - a) / max(b - a, 1e-9), (x >= b).astype(float))
    r = np.where(c > b, (c - x) / max(c - b, 1e-9), (x <= b).astype(float))
    return np.clip(np.minimum(l, r), 0, 1)

def trapmf(x, a, b, c, d):
    x = np.asarray(x, float)
    l = np.where(b > a, (x - a) / max(b - a, 1e-9), (x >= b).astype(float))
    r = np.where(d > c, (d - x) / max(d - c, 1e-9), (x <= c).astype(float))
    return np.clip(np.minimum.reduce([l, np.ones_like(x), r]), 0, 1)

U = np.arange(0, 101, 1.0)
OUT = {"seg": trimf(U, 0, 0, 40), "tut": trimf(U, 25, 50, 75), "apo": trimf(U, 60, 100, 100)}

def recommend_np(p, absn, study, fail):
    p = float(np.clip(p, 0, 1)); absn = float(np.clip(absn, 0, 30)); study = float(np.clip(study, 1, 4)); fail = float(np.clip(fail, 0, 4))
    r_b, r_m, r_a = trapmf(p, 0, 0, .2, .45), trimf(p, .3, .5, .7), trapmf(p, .55, .8, 1, 1)
    a_p, a_m, a_mu = trapmf(absn, 0, 0, 2, 6), trimf(absn, 3, 8, 14), trapmf(absn, 10, 16, 30, 30)
    s_p, s_s = trapmf(study, 1, 1, 1.5, 2.2), trapmf(study, 1.8, 2.5, 4, 4)
    f_n, f_a = trimf(fail, 0, 0, .5), trapmf(fail, .3, 1, 4, 4)
    rules = [(min(r_a, max(a_mu, f_a)), "apo"), (min(r_a, a_m), "apo"), (min(r_a, a_p, f_n), "tut"),
             (min(r_m, max(a_mu, f_a)), "apo"), (min(r_m, s_p), "tut"), (min(r_m, s_s, a_p), "seg"),
             (min(r_m, a_m), "tut"), (min(r_b, a_mu), "tut"), (min(r_b, 1 - a_mu), "seg")]
    agg = np.zeros_like(U)
    for w, k in rules: agg = np.maximum(agg, np.minimum(w, OUT[k]))
    v = float((agg * U).sum() / agg.sum()) if agg.sum() > 0 else 0.0
    return v, ("Seguimiento" if v < 35 else "Tutoría" if v < 65 else "Apoyo intensivo")
