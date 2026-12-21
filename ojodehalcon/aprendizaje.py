"""Bloque 2a: Aprendizaje Automático supervisado.

Clasificadores comparados (apartado 5.2 del diseño): SVM, Random Forest y
Gradient Boosting. Cada ejemplo es (vector de características de la escena,
etiqueta en {legal, fuera_de_juego, no_evaluable}).
"""
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .conocimiento import CLASES

PARAMS_DEFECTO = {
    "svm": {"C": 1.0, "gamma": "scale"},
    "rf": {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 1, "max_features": "sqrt"},
    "gb": {"n_estimators": 150, "learning_rate": 0.1, "max_depth": 3, "subsample": 1.0},
}


def crear_modelo(tipo, params=None, probabilidad=True, semilla=0):
    p = dict(PARAMS_DEFECTO[tipo])
    p.update(params or {})
    if tipo == "svm":
        clf = SVC(kernel="rbf", C=p["C"], gamma=p["gamma"], class_weight="balanced",
                  probability=probabilidad, random_state=semilla)
        return Pipeline([("escalado", StandardScaler()), ("svm", clf)])
    if tipo == "rf":
        return RandomForestClassifier(n_estimators=int(p["n_estimators"]), max_depth=p["max_depth"],
                                      min_samples_leaf=int(p["min_samples_leaf"]),
                                      max_features=p["max_features"], class_weight="balanced",
                                      n_jobs=-1, random_state=semilla)
    if tipo == "gb":
        return GradientBoostingClassifier(n_estimators=int(p["n_estimators"]),
                                          learning_rate=p["learning_rate"],
                                          max_depth=int(p["max_depth"]), subsample=p["subsample"],
                                          random_state=semilla)
    raise ValueError(f"Modelo desconocido: {tipo}")


def pesos_balanceados(y):
    """Pesos por muestra inversamente proporcionales a la frecuencia de la clase
    (Gradient Boosting no admite class_weight)."""
    y = np.asarray(y)
    clases, cuenta = np.unique(y, return_counts=True)
    w = {c: len(y) / (len(clases) * n) for c, n in zip(clases, cuenta)}
    return np.array([w[c] for c in y])


def entrenar(modelo, X, y):
    t = time.perf_counter()
    if isinstance(modelo, GradientBoostingClassifier):
        modelo.fit(X, y, sample_weight=pesos_balanceados(y))
    else:
        modelo.fit(X, y)
    return time.perf_counter() - t


def metricas(y_real, y_pred, clases=CLASES):
    y_real = np.asarray(y_real)
    y_pred = np.asarray(y_pred)
    p, r, f, sop = precision_recall_fscore_support(y_real, y_pred, labels=clases, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_real, y_pred)),
        "f1_macro": float(f1_score(y_real, y_pred, labels=clases, average="macro", zero_division=0)),
        "por_clase": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                          "soporte": int(sop[i])} for i, c in enumerate(clases)},
        "matriz_confusion": confusion_matrix(y_real, y_pred, labels=clases).tolist(),
        "clases": list(clases),
        "porcentaje_no_evaluable": float(np.mean(y_pred == "no_evaluable") * 100),
    }


def evaluar(modelo, X, y):
    t = time.perf_counter()
    pred = modelo.predict(X)
    m = metricas(y, pred)
    m["tiempo_prediccion_ms"] = 1000 * (time.perf_counter() - t) / max(len(X), 1)
    return m, pred


def guardar(ruta, modelo, tipo, columnas, params, metricas_val=None):
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"modelo": modelo, "tipo": tipo, "columnas": list(columnas), "params": params,
                 "metricas_validacion": metricas_val}, ruta)


def cargar(ruta):
    return joblib.load(ruta)
