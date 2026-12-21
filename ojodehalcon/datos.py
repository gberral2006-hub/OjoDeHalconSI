"""Carga del dataset de ejemplos y partición por partidos (sin fugas entre conjuntos)."""
import csv
import json
from pathlib import Path

import numpy as np

from .escena import CARACTERISTICAS


def cargar_muestras(ruta):
    with open(ruta, encoding="utf-8") as fh:
        filas = list(csv.DictReader(fh))
    X = np.array([[float(f[c]) for c in CARACTERISTICAS] for f in filas], float)
    y = np.array([f["etiqueta"] for f in filas])
    grupos = np.array([f["partido"] for f in filas])
    return filas, X, y, grupos


def particion_por_partidos(grupos, y, proporciones=(0.7, 0.15, 0.15), semilla=0, intentos=200, min_partidos=1):
    """Reparte PARTIDOS completos entre entrenamiento, validación y prueba.

    El número de partidos de cada conjunto sigue las proporciones pedidas (con un
    mínimo de `min_partidos`). Se prueban varias permutaciones aleatorias y se
    elige la que mejor aproxima las proporciones de ejemplos y la frecuencia de
    cada clase (estratificación aproximada por grupos).
    """
    rng = np.random.default_rng(semilla)
    partidos = np.unique(grupos)
    clases = np.unique(y)
    total = np.array([np.mean(y == c) for c in clases])
    mejor, mejor_coste = None, np.inf
    n = len(partidos)
    n_val = max(min_partidos, int(round(proporciones[1] * n)))
    n_pru = max(min_partidos, int(round(proporciones[2] * n)))
    n_ent = n - n_val - n_pru
    if n_ent < 1:
        raise ValueError("No hay partidos suficientes para la partición pedida")
    for _ in range(intentos):
        orden = rng.permutation(partidos)
        conj = {"entrenamiento": orden[:n_ent], "validacion": orden[n_ent:n_ent + n_val],
                "prueba": orden[n_ent + n_val:]}
        coste = 0.0
        for (nombre, ps), prop in zip(conj.items(), proporciones):
            m = np.isin(grupos, ps)
            coste += abs(m.mean() - prop)
            coste += np.abs(np.array([np.mean(y[m] == c) for c in clases]) - total).sum()
        if coste < mejor_coste:
            mejor, mejor_coste = conj, coste
    return {k: sorted(map(str, v)) for k, v in mejor.items()}


def mascaras(grupos, particion):
    return {k: np.isin(grupos, v) for k, v in particion.items()}


def guardar_json(ruta, obj):
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1, default=_conv)


def _conv(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))
