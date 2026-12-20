"""Experimento completo y reproducible: M1 (ML) + M3 (AG) + M2 (difuso) con hold-out de prueba.
Uso: python -m src.experiment --subject por [--with-grades] [--quick]"""
import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, recall_score, precision_score, accuracy_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from .data import load_data
from .models import compare, make_models, make_pipeline, SEED
from .ga import run_ga
try:
    from .fuzzy import build_fis, recommend
    FIS = build_fis(); BACKEND = "scikit-fuzzy"
    rec = lambda p, X, i: recommend(FIS, p, X["absences"].iloc[i], X["studytime"].iloc[i], X["failures"].iloc[i])
except Exception:                                    # sin scikit-fuzzy: implementación NumPy equivalente
    from .fuzzy_np import recommend_np
    BACKEND = "numpy-equivalente"
    rec = lambda p, X, i: recommend_np(p, X["absences"].iloc[i], X["studytime"].iloc[i], X["failures"].iloc[i])

Path("results").mkdir(exist_ok=True)
ap = argparse.ArgumentParser(); ap.add_argument("--subject", default="por"); ap.add_argument("--with-grades", action="store_true")
ap.add_argument("--quick", action="store_true"); ap.add_argument("--no-ga", action="store_true"); a = ap.parse_args()
tag = f"{a.subject}_{'B' if a.with_grades else 'A'}"; R = {"tag": tag, "fuzzy_backend": BACKEND}
X, y = load_data(a.subject, drop_grades=not a.with_grades); R["n"] = len(X); R["risk_rate"] = float(y.mean())
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
R["n_train"], R["n_test"] = len(Xtr), len(Xte)
tab = compare(Xtr, ytr, 5); tab.to_csv(f"results/modelos_{tag}.csv", index=False); print(tab.to_string(index=False))
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

def best_threshold(model, cols):
    pr = cross_val_predict(make_pipeline(Xtr[cols], model), Xtr[cols], ytr, cv=cv, method="predict_proba")[:, 1]
    ths = np.linspace(0.05, 0.8, 76); f = [f1_score(ytr, pr >= t) for t in ths]
    return float(ths[int(np.argmax(f))]), pr

def evaluate(model, cols, thr):
    m = make_pipeline(Xtr[cols], model).fit(Xtr[cols], ytr); p = m.predict_proba(Xte[cols])[:, 1]
    d = lambda t: dict(thr=round(float(t), 2), acc=accuracy_score(yte, p >= t), f1=f1_score(yte, p >= t), recall=recall_score(yte, p >= t),
                      precision=precision_score(yte, p >= t, zero_division=0), auc=roc_auc_score(yte, p), cm=confusion_matrix(yte, p >= t).tolist())
    return d(0.5), d(thr), p

cols_all = list(X.columns); R["test"] = {}
if not a.no_ga:
    t0 = time.time(); fast = make_models()["RandomForest"].set_params(n_estimators=100, n_jobs=-1)
    sel, hist = run_ga(Xtr, ytr, fast, pop=8 if a.quick else 20, gens=3 if a.quick else 15, log=lambda s: None)
    pd.DataFrame(hist, columns=["gen", "best", "mean", "n_feat"]).to_csv(f"results/ga_hist_{tag}.csv", index=False)
    R["ga_features"] = sel; R["ga_seconds"] = time.time() - t0; print("GA:", len(sel), sel)
else: sel = cols_all
final_models = make_models(); best_p = None
for nm, mdl in final_models.items():
    for cname, cols in [("todos", cols_all), ("GA", sel)]:
        thr, _ = best_threshold(mdl, cols); d05, dthr, p = evaluate(mdl, cols, thr)
        R["test"][f"{nm}|{cname}"] = {"at_0.5": d05, "at_thr": dthr, "n_feat": len(cols)}
json.dump(R, open(f"results/resumen_{tag}.json", "w"), indent=1, default=str)
R["baseline_acc"] = float(1 - yte.mean())
bk = max(R["test"], key=lambda k: R["test"][k]["at_thr"]["f1"]); nm, cn = bk.split("|"); cols = cols_all if cn == "todos" else sel
mdl = final_models[nm]; thr = R["test"][bk]["at_thr"]["thr"]; _, _, p = evaluate(mdl, cols, thr); R["best"] = bk
rows = [(p[i],) + tuple(rec(p[i], Xte, i)) for i in range(len(Xte))]
out = pd.DataFrame(rows, columns=["p_riesgo", "intervencion", "nivel"]); out["real_riesgo"] = yte.values
out.to_csv(f"results/recomendaciones_{tag}.csv", index=False)
R["fuzzy"] = out.groupby("nivel").agg(n=("p_riesgo", "size"), p_medio=("p_riesgo", "mean"), tasa_real=("real_riesgo", "mean")).round(3).to_dict("index")
json.dump(R, open(f"results/resumen_{tag}.json", "w"), indent=1, default=str); print("OK", tag, bk)
