"""Módulo 2 (Opción A): sistema de inferencia difuso (scikit-fuzzy) que refina la salida del ML.
Entradas: prob. de riesgo (ML), ausencias, horas de estudio, fracasos previos. Salida: nivel de intervención 0-100."""
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

def build_fis():
    risk = ctrl.Antecedent(np.linspace(0, 1, 101), "riesgo_ml")
    absn = ctrl.Antecedent(np.arange(0, 31, 1), "ausencias")
    study = ctrl.Antecedent(np.arange(1, 4.01, 0.05), "estudio")      # studytime 1-4
    fail = ctrl.Antecedent(np.arange(0, 4.01, 0.05), "fracasos")
    out = ctrl.Consequent(np.arange(0, 101, 1), "intervencion")
    risk["bajo"] = fuzz.trapmf(risk.universe, [0, 0, .2, .45]); risk["medio"] = fuzz.trimf(risk.universe, [.3, .5, .7])
    risk["alto"] = fuzz.trapmf(risk.universe, [.55, .8, 1, 1])
    absn["pocas"] = fuzz.trapmf(absn.universe, [0, 0, 2, 6]); absn["moderadas"] = fuzz.trimf(absn.universe, [3, 8, 14])
    absn["muchas"] = fuzz.trapmf(absn.universe, [10, 16, 30, 30])
    study["poco"] = fuzz.trapmf(study.universe, [1, 1, 1.5, 2.2]); study["suficiente"] = fuzz.trapmf(study.universe, [1.8, 2.5, 4, 4])
    fail["ninguno"] = fuzz.trimf(fail.universe, [0, 0, .5]); fail["alguno"] = fuzz.trapmf(fail.universe, [.3, 1, 4, 4])
    out["seguimiento"] = fuzz.trimf(out.universe, [0, 0, 40]); out["tutoria"] = fuzz.trimf(out.universe, [25, 50, 75])
    out["apoyo_intensivo"] = fuzz.trimf(out.universe, [60, 100, 100])
    R = [
        ctrl.Rule(risk["alto"] & (absn["muchas"] | fail["alguno"]), out["apoyo_intensivo"]),
        ctrl.Rule(risk["alto"] & absn["moderadas"], out["apoyo_intensivo"]),
        ctrl.Rule(risk["alto"] & absn["pocas"] & fail["ninguno"], out["tutoria"]),
        ctrl.Rule(risk["medio"] & (absn["muchas"] | fail["alguno"]), out["apoyo_intensivo"]),
        ctrl.Rule(risk["medio"] & study["poco"], out["tutoria"]),
        ctrl.Rule(risk["medio"] & study["suficiente"] & absn["pocas"], out["seguimiento"]),
        ctrl.Rule(risk["medio"] & absn["moderadas"], out["tutoria"]),
        ctrl.Rule(risk["bajo"] & absn["muchas"], out["tutoria"]),
        ctrl.Rule(risk["bajo"] & ~absn["muchas"], out["seguimiento"]),
    ]
    return ctrl.ControlSystem(R)

def recommend(fis, p_risk, absences, studytime, failures):
    sim = ctrl.ControlSystemSimulation(fis)
    sim.input["riesgo_ml"] = float(np.clip(p_risk, 0, 1)); sim.input["ausencias"] = float(np.clip(absences, 0, 30))
    sim.input["estudio"] = float(np.clip(studytime, 1, 4)); sim.input["fracasos"] = float(np.clip(failures, 0, 4))
    sim.compute(); v = sim.output["intervencion"]
    label = "Seguimiento" if v < 35 else "Tutoría" if v < 65 else "Apoyo intensivo"
    return v, label
