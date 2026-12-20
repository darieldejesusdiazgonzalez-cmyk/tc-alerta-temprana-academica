"""Módulo 1: comparación de modelos con validación cruzada estratificada."""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from .data import build_preprocessor

SEED = 42
def make_models():
    return {
        "RandomForest": RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED),
        "SVM_RBF": SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=SEED),
        "LogReg(base)": LogisticRegression(max_iter=2000, class_weight="balanced"),
    }

def make_pipeline(X, model):
    return Pipeline([("prep", build_preprocessor(X)), ("clf", model)])

def compare(X, y, k=5):
    cv = StratifiedKFold(k, shuffle=True, random_state=SEED)
    rows = []
    for name, m in make_models().items():
        s = cross_validate(make_pipeline(X, m), X, y, cv=cv,
                           scoring=["accuracy", "f1", "roc_auc", "recall"])
        rows.append({"modelo": name, **{k_: f"{v.mean():.3f} ± {v.std():.3f}"
                     for k_, v in s.items() if k_.startswith("test_")}})
    return pd.DataFrame(rows)
