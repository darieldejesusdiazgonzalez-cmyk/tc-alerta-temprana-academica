"""Evaluación robusta: validación cruzada externa repetida con umbral e (opcionalmente) AG seleccionados DENTRO de cada pliegue de entrenamiento.
Uso: python -m src.robust --subject por [--with-grades] [--repeats 5] [--ga-repeats 2]"""
import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score, precision_score, accuracy_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict
from .data import load_data
from .models import make_models, make_pipeline, SEED
from .ga import run_ga

Path("results").mkdir(exist_ok=True)
ap = argparse.ArgumentParser(); ap.add_argument("--subject", default="por"); ap.add_argument("--with-grades", action="store_true")
ap.add_argument("--repeats", type=int, default=5); ap.add_argument("--ga-repeats", type=int, default=2); a = ap.parse_args()
tag = f"{a.subject}_{'B' if a.with_grades else 'A'}"
X, y = load_data(a.subject, drop_grades=not a.with_grades)

def fold_eval(model, cols, Xtr, ytr, Xte, yte):
    inner = StratifiedKFold(3, shuffle=True, random_state=SEED)
    pr = cross_val_predict(make_pipeline(Xtr[cols], model), Xtr[cols], ytr, cv=inner, method="predict_proba")[:, 1]
    ths = np.linspace(0.05, 0.8, 76); thr = ths[int(np.argmax([f1_score(ytr, pr >= t) for t in ths]))]
    p = make_pipeline(Xtr[cols], model).fit(Xtr[cols], ytr).predict_proba(Xte[cols])[:, 1]
    return dict(f1=f1_score(yte, p >= thr), recall=recall_score(yte, p >= thr), precision=precision_score(yte, p >= thr, zero_division=0),
                acc=accuracy_score(yte, p >= thr), auc=roc_auc_score(yte, p), f1_05=f1_score(yte, p >= .5), recall_05=recall_score(yte, p >= .5), acc_05=accuracy_score(yte, p >= .5), nfeat=len(cols))
rows = []
rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=a.repeats, random_state=SEED)
for k, (tr, te) in enumerate(rskf.split(X, y)):
    Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
    for nm, m in make_models().items():
        if nm == "RandomForest": m = m.set_params(n_estimators=100, n_jobs=-1)
        rows.append(dict(fold=k, modelo=nm, cols="todos", **fold_eval(m, list(X.columns), Xtr, ytr, Xte, yte)))
    if k < 5 * a.ga_repeats:                              # AG anidado (aptitud con regresión logística)
        lr = LogisticRegression(max_iter=2000, class_weight="balanced")
        sel, _ = run_ga(Xtr, ytr, lr, pop=10, gens=8, seed=SEED + k, log=lambda s: None)
        rows.append(dict(fold=k, modelo="LogReg(base)", cols="GA", **fold_eval(lr, sel, Xtr, ytr, Xte, yte)))
    print("fold", k, flush=True)
df = pd.DataFrame(rows); df.to_csv(f"results/robusto_folds_{tag}.csv", index=False)
g = df.groupby(["modelo", "cols"]).agg(["mean", "std"]).round(3)
g.to_csv(f"results/robusto_{tag}.csv"); print(g[["f1", "recall", "precision", "auc", "acc", "f1_05", "recall_05", "acc_05"]].to_string())
