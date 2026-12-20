"""Carga y preprocesamiento (Módulo 1). Dataset: UCI Student Performance (Cortez y Silva, 2008)."""
import io, zipfile, urllib.request
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.base import BaseEstimator, TransformerMixin

URL = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
DATA = Path(__file__).resolve().parents[1] / "data"
PASS_MARK = 10

def load_data(subject="por", drop_grades=True):
    """Devuelve X, y (1 = riesgo: G3 < 10). Usa data/student-<subject>.csv; si falta, descarga el zip de UCI.
    drop_grades=True elimina G1 y G2 (escenario realista de alerta temprana)."""
    f = DATA / f"student-{subject}.csv"
    if not f.exists():
        DATA.mkdir(exist_ok=True)
        raw = urllib.request.urlopen(URL).read()
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            z.extractall(DATA)
            for n in z.namelist():
                if n.endswith(".zip"):
                    zipfile.ZipFile(DATA / n).extractall(DATA)
    df = pd.read_csv(f, sep=";")
    y = (df["G3"] < PASS_MARK).astype(int)
    X = df.drop(columns=["G3"] + (["G1", "G2"] if drop_grades else []), errors="ignore")
    return X, y

class IQRClipper(BaseEstimator, TransformerMixin):
    """Trata anómalos numéricos recortando a [Q1-1.5IQR, Q3+1.5IQR] (winsorización)."""
    def fit(self, X, y=None):
        X = np.asarray(X, float)
        q1, q3 = np.nanpercentile(X, 25, 0), np.nanpercentile(X, 75, 0)
        i = q3 - q1
        self.lo_, self.hi_ = q1 - 1.5 * i, q3 + 1.5 * i
        return self
    def transform(self, X):
        return np.clip(np.asarray(X, float), self.lo_, self.hi_)

def build_preprocessor(X):
    num = X.select_dtypes(include="number").columns.tolist()
    cat = X.select_dtypes(exclude="number").columns.tolist()
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("clip", IQRClipper()), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ])
