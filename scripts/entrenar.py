"""Entrenamiento y selección del clasificador (bloque 2).

1. Partición por partidos: entrenamiento / validación / prueba.
2. Comparación de SVM, Random Forest y Gradient Boosting con parámetros por defecto
   y con distintos subconjuntos de características (validación).
3. Optimización de parámetros y selección de características con el AG (validación).
4. Elección del modelo según la validación, reentrenamiento con
   entrenamiento+validación y evaluación ÚNICA sobre el conjunto de prueba.

Uso:  python scripts/entrenar.py [--generaciones 15 --poblacion 20]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from ojodehalcon import aprendizaje, datos  # noqa: E402
from ojodehalcon.escena import CARACTERISTICAS  # noqa: E402
from ojodehalcon.genetico import AlgoritmoGenetico  # noqa: E402

SUBCONJUNTOS = {
    "geometricas": ["margen_ref", "margen_def", "margen_balon", "s_atacante", "n_def_delante"],
    "geometricas+visibilidad": ["margen_ref", "margen_def", "margen_balon", "s_atacante", "n_def_delante",
                                "n_def_visibles", "cobertura_delante", "balon_visible"],
    "todas": list(CARACTERISTICAS),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--muestras", default=str(RAIZ / "dataset" / "muestras.csv"))
    ap.add_argument("--resultados", default=str(RAIZ / "resultados"))
    ap.add_argument("--modelo", default=str(RAIZ / "modelos" / "clasificador.joblib"))
    ap.add_argument("--generaciones", type=int, default=15)
    ap.add_argument("--poblacion", type=int, default=20)
    ap.add_argument("--max-entrenamiento", type=int, default=12000,
                    help="submuestreo del entrenamiento dentro del AG (velocidad)")
    ap.add_argument("--semilla", type=int, default=0)
    a = ap.parse_args()
    res_dir = Path(a.resultados)

    filas, X, y, grupos = datos.cargar_muestras(a.muestras)
    # Solo hay 9 partidos: 60/20/20 deja ~2 partidos para validación y ~2 para prueba
    particion = datos.particion_por_partidos(grupos, y, proporciones=(0.6, 0.2, 0.2),
                                             semilla=a.semilla, min_partidos=2)
    datos.guardar_json(res_dir / "particion.json", particion)
    m = datos.mascaras(grupos, particion)
    Xe, ye, Xv, yv, Xp, yp = X[m["entrenamiento"]], y[m["entrenamiento"]], X[m["validacion"]], \
        y[m["validacion"]], X[m["prueba"]], y[m["prueba"]]
    resumen = {"n": {k: int(v.sum()) for k, v in m.items()},
               "partidos": {k: len(v) for k, v in particion.items()},
               "clases": {k: {c: int(np.sum(y[v] == c)) for c in np.unique(y)} for k, v in m.items()}}
    print("Partición:", resumen)

    # ---------------------------------------------- 2. comparación inicial
    comparacion = {}
    for sub, cols in SUBCONJUNTOS.items():
        idx = [CARACTERISTICAS.index(c) for c in cols]
        for tipo in ("svm", "rf", "gb"):
            modelo = aprendizaje.crear_modelo(tipo, probabilidad=False, semilla=a.semilla)
            t = aprendizaje.entrenar(modelo, Xe[:, idx], ye)
            met, _ = aprendizaje.evaluar(modelo, Xv[:, idx], yv)
            met["tiempo_entrenamiento_s"] = t
            comparacion[f"{tipo}|{sub}"] = met
            print(f"  {tipo:3s} {sub:25s} acc={met['accuracy']:.4f} F1={met['f1_macro']:.4f} ({t:.1f}s)")
    datos.guardar_json(res_dir / "comparacion_modelos.json", comparacion)

    # ---------------------------------------------------- 3. algoritmo genético
    rng = np.random.default_rng(a.semilla)
    if len(Xe) > a.max_entrenamiento:
        sel = rng.choice(len(Xe), a.max_entrenamiento, replace=False)
        Xe_ag, ye_ag = Xe[sel], ye[sel]
    else:
        Xe_ag, ye_ag = Xe, ye
    ag_res = {}
    for tipo in ("svm", "rf", "gb"):
        ag = AlgoritmoGenetico(tipo, Xe_ag, ye_ag, Xv, yv, poblacion=a.poblacion,
                               generaciones=a.generaciones, semilla=a.semilla)
        r = ag.ejecutar()
        mask = np.array(r["mascara"], bool)
        modelo = aprendizaje.crear_modelo(tipo, r["params"], probabilidad=False, semilla=a.semilla)
        aprendizaje.entrenar(modelo, Xe[:, mask], ye)
        met, _ = aprendizaje.evaluar(modelo, Xv[:, mask], yv)
        r["metricas_validacion"] = met
        r["caracteristicas"] = [c for c, k in zip(CARACTERISTICAS, mask) if k]
        r["antes"] = comparacion[f"{tipo}|todas"]
        ag_res[tipo] = r
        print(f"[AG {tipo}] antes F1={r['antes']['f1_macro']:.4f} -> después F1={met['f1_macro']:.4f} "
              f"params={r['params']} carac={len(r['caracteristicas'])}")
    datos.guardar_json(res_dir / "algoritmo_genetico.json", ag_res)

    # ---------------------------------------------- 4. elección y prueba final
    candidatos = {}
    for clave, met in comparacion.items():
        tipo, sub = clave.split("|")
        candidatos[clave] = (met["f1_macro"], tipo, aprendizaje.PARAMS_DEFECTO[tipo], SUBCONJUNTOS[sub])
    for tipo, r in ag_res.items():
        candidatos[f"{tipo}|AG"] = (r["metricas_validacion"]["f1_macro"], tipo, r["params"], r["caracteristicas"])
    clave = max(candidatos, key=lambda k: candidatos[k][0])
    f1v, tipo, params, cols = candidatos[clave]
    print(f"Modelo elegido por validación: {clave} (F1 val = {f1v:.4f})")
    idx = [CARACTERISTICAS.index(c) for c in cols]
    final = aprendizaje.crear_modelo(tipo, params, probabilidad=True, semilla=a.semilla)
    Xev = np.r_[Xe, Xv][:, idx]
    yev = np.r_[ye, yv]
    t = aprendizaje.entrenar(final, Xev, yev)
    met_p, pred_p = aprendizaje.evaluar(final, Xp[:, idx], yp)
    met_p["tiempo_entrenamiento_s"] = t
    print(f"PRUEBA: acc={met_p['accuracy']:.4f} F1={met_p['f1_macro']:.4f}")
    print("Matriz de confusión (filas=real, cols=pred):", met_p["clases"])
    for fila in met_p["matriz_confusion"]:
        print("   ", fila)
    aprendizaje.guardar(a.modelo, final, tipo, cols, params, {"clave": clave, "f1_validacion": f1v})
    # Prueba también de los demás modelos (para las tablas comparativas; no se usa para elegir)
    prueba_todos = {}
    for k, (f1, tp, pr, cs) in candidatos.items():
        ii = [CARACTERISTICAS.index(c) for c in cs]
        mo = aprendizaje.crear_modelo(tp, pr, probabilidad=False, semilla=a.semilla)
        aprendizaje.entrenar(mo, np.r_[Xe, Xv][:, ii], yev)
        mm, _ = aprendizaje.evaluar(mo, Xp[:, ii], yp)
        prueba_todos[k] = {"f1_validacion": f1, "accuracy_prueba": mm["accuracy"], "f1_prueba": mm["f1_macro"]}
    datos.guardar_json(res_dir / "entrenamiento.json", {
        "resumen": resumen, "elegido": clave, "tipo": tipo, "params": params, "caracteristicas": cols,
        "f1_validacion": f1v, "prueba": met_p, "prueba_todos": prueba_todos,
        "fecha": time.strftime("%Y-%m-%d %H:%M")})


if __name__ == "__main__":
    main()
