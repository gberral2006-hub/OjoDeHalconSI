"""Bloque 2b: Computación Evolutiva. Algoritmo Genético para optimizar el clasificador.

Siguiendo el tema T11 (Algoritmos Genéticos):
  - Representación: cadena binaria. Los parámetros reales/enteros se codifican
    en binario y se decodifican linealmente (o en escala logarítmica) a su rango.
    Opcionalmente se añade un bit por característica (selección de características).
  - Aptitud: F1-macro sobre el conjunto de VALIDACIÓN de un modelo entrenado con
    el conjunto de entrenamiento (el conjunto de prueba no se usa nunca aquí).
  - Selección de progenitores por torneo, recombinación monopunto, mutación por
    inversión de bits y elitismo.
"""
import time
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import f1_score

from . import aprendizaje
from .conocimiento import CLASES


@dataclass
class Gen:
    nombre: str
    bits: int
    minimo: float
    maximo: float
    escala: str = "lineal"   # 'lineal' | 'log' | 'entero'

    def decodificar(self, cadena):
        entero = int("".join(str(b) for b in cadena), 2)
        frac = entero / (2 ** self.bits - 1)
        if self.escala == "log":
            return float(10 ** (self.minimo + frac * (self.maximo - self.minimo)))
        v = self.minimo + frac * (self.maximo - self.minimo)
        return int(round(v)) if self.escala == "entero" else float(v)


ESPACIOS = {
    "svm": [Gen("C", 8, -2, 3, "log"), Gen("gamma", 8, -4, 1, "log")],
    "rf": [Gen("n_estimators", 6, 10, 400, "entero"), Gen("max_depth", 5, 2, 32, "entero"),
           Gen("min_samples_leaf", 5, 1, 32, "entero"), Gen("max_features", 5, 0.1, 1.0)],
    "gb": [Gen("n_estimators", 6, 20, 400, "entero"), Gen("learning_rate", 6, -2.5, 0, "log"),
           Gen("max_depth", 3, 1, 8, "entero"), Gen("subsample", 4, 0.5, 1.0)],
}


class AlgoritmoGenetico:
    def __init__(self, tipo, X_ent, y_ent, X_val, y_val, seleccionar_caracteristicas=True,
                 poblacion=20, generaciones=15, p_cruce=0.8, p_mutacion=None, torneo=3,
                 elitismo=2, penal_caracteristicas=0.002, semilla=0, verbose=True):
        self.tipo = tipo
        self.genes = ESPACIOS[tipo]
        self.Xe, self.ye, self.Xv, self.yv = X_ent, np.asarray(y_ent), X_val, np.asarray(y_val)
        self.n_carac = X_ent.shape[1] if seleccionar_caracteristicas else 0
        self.long_params = sum(g.bits for g in self.genes)
        self.L = self.long_params + self.n_carac
        self.N = poblacion
        self.G = generaciones
        self.pc = p_cruce
        self.pm = p_mutacion if p_mutacion is not None else 1.0 / self.L
        self.k = torneo
        self.elite = elitismo
        self.penal = penal_caracteristicas
        self.rng = np.random.default_rng(semilla)
        self.cache = {}
        self.historia = []
        self.verbose = verbose

    # ------------------------------------------------------------ codificación
    def decodificar(self, crom):
        params, i = {}, 0
        for g in self.genes:
            params[g.nombre] = g.decodificar(crom[i:i + g.bits])
            i += g.bits
        mascara = (np.array(crom[i:], bool) if self.n_carac else np.ones(self.Xe.shape[1], bool))
        return params, mascara

    def aptitud(self, crom):
        clave = "".join(map(str, crom))
        if clave in self.cache:
            return self.cache[clave]
        params, mascara = self.decodificar(crom)
        if mascara.sum() == 0:
            f = 0.0
        else:
            modelo = aprendizaje.crear_modelo(self.tipo, params, probabilidad=False)
            aprendizaje.entrenar(modelo, self.Xe[:, mascara], self.ye)
            pred = modelo.predict(self.Xv[:, mascara])
            f = f1_score(self.yv, pred, labels=CLASES, average="macro", zero_division=0)
            f -= self.penal * mascara.sum()     # parsimonia: menos características a igual F1
        self.cache[clave] = float(f)
        return float(f)

    # -------------------------------------------------------------- operadores
    def seleccion_torneo(self, pob, apt):
        idx = self.rng.choice(len(pob), self.k, replace=False)
        return pob[idx[np.argmax(apt[idx])]].copy()

    def cruce_monopunto(self, a, b):
        if self.rng.random() < self.pc:
            p = self.rng.integers(1, self.L)
            return np.r_[a[:p], b[p:]], np.r_[b[:p], a[p:]]
        return a.copy(), b.copy()

    def mutacion(self, c):
        m = self.rng.random(self.L) < self.pm
        c[m] = 1 - c[m]
        return c

    # ---------------------------------------------------------------- bucle
    def ejecutar(self, poblacion_inicial=None):
        t0 = time.perf_counter()
        pob = self.rng.integers(0, 2, (self.N, self.L))
        if self.n_carac:
            pob[0, self.long_params:] = 1      # un individuo con todas las características
        if poblacion_inicial is not None:
            for i, c in enumerate(poblacion_inicial[: self.N]):
                pob[i] = c
        apt = np.array([self.aptitud(c) for c in pob])
        for gen in range(self.G):
            self._registrar(gen, apt, t0)
            orden = np.argsort(-apt)
            nueva = [pob[i].copy() for i in orden[: self.elite]]
            while len(nueva) < self.N:
                a = self.seleccion_torneo(pob, apt)
                b = self.seleccion_torneo(pob, apt)
                h1, h2 = self.cruce_monopunto(a, b)
                nueva.append(self.mutacion(h1))
                if len(nueva) < self.N:
                    nueva.append(self.mutacion(h2))
            pob = np.array(nueva)
            apt = np.array([self.aptitud(c) for c in pob])
        self._registrar(self.G, apt, t0)
        mejor = pob[int(np.argmax(apt))]
        params, mascara = self.decodificar(mejor)
        return {"cromosoma": mejor.tolist(), "params": params, "mascara": mascara.tolist(),
                "aptitud": float(apt.max()), "historia": self.historia,
                "evaluaciones": len(self.cache), "tiempo_s": time.perf_counter() - t0}

    def _registrar(self, gen, apt, t0):
        reg = {"generacion": gen, "mejor": float(apt.max()), "media": float(apt.mean()),
               "peor": float(apt.min()), "tiempo_s": time.perf_counter() - t0}
        self.historia.append(reg)
        if self.verbose:
            print(f"[AG {self.tipo}] gen {gen:2d}  mejor={reg['mejor']:.4f}  media={reg['media']:.4f}")
