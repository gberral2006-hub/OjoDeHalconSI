"""Bloque 3b: Lógica borrosa para valorar la FIABILIDAD de la medición.

La lógica borrosa no redefine la Regla 11: solo estima cuánto podemos confiar en
la comparación geométrica. Si la fiabilidad es baja la jugada se declara dudosa.
Se sigue el esquema del cuaderno CP11 (scikit-fuzzy, sistema de control Mamdani).

Entradas:
  distancia    |distancia| entre el atacante y la referencia decisiva (m)
  calidad      calidad global de la imagen (0..1)
  confianza    confianza mínima de las detecciones implicadas (0..1)
  solapamiento solapamiento del atacante / penúltimo con otros jugadores (0..1)
  calibracion  fiabilidad de la homografía (0..1), derivada del error de reproyección
Salida:
  fiabilidad   0..100
"""
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# Umbrales de interpretación de la salida
UMBRAL_BAJA = 40.0
UMBRAL_ALTA = 65.0

# Parámetros de las funciones de pertenencia (ajustables durante las pruebas)
PARAMETROS = {
    "distancia": {"cerca": [0, 0, 0.10, 0.35], "media": [0.15, 0.5, 1.0], "lejos": [0.6, 1.2, 5, 5]},
    "calidad": {"baja": [0, 0, 0.35, 0.55], "media": [0.4, 0.6, 0.8], "alta": [0.65, 0.85, 1, 1]},
    "confianza": {"baja": [0, 0, 0.25, 0.45], "media": [0.3, 0.5, 0.7], "alta": [0.55, 0.75, 1, 1]},
    "solapamiento": {"bajo": [0, 0, 0.15, 0.35], "medio": [0.2, 0.45, 0.7], "alto": [0.55, 0.8, 1, 1]},
    "calibracion": {"baja": [0, 0, 0.35, 0.55], "media": [0.4, 0.6, 0.8], "alta": [0.65, 0.85, 1, 1]},
}


def _mf(universo, p):
    return fuzz.trapmf(universo, p) if len(p) == 4 else fuzz.trimf(universo, p)


class EvaluadorFiabilidad:
    def __init__(self, parametros=None):
        self.p = parametros or PARAMETROS
        p = self.p
        self.distancia = ctrl.Antecedent(np.arange(0, 5.001, 0.01), "distancia")
        self.calidad = ctrl.Antecedent(np.arange(0, 1.001, 0.01), "calidad")
        self.confianza = ctrl.Antecedent(np.arange(0, 1.001, 0.01), "confianza")
        self.solapamiento = ctrl.Antecedent(np.arange(0, 1.001, 0.01), "solapamiento")
        self.calibracion = ctrl.Antecedent(np.arange(0, 1.001, 0.01), "calibracion")
        self.fiabilidad = ctrl.Consequent(np.arange(0, 100.1, 0.5), "fiabilidad", "centroid")

        for var in (self.distancia, self.calidad, self.confianza, self.solapamiento, self.calibracion):
            for etiqueta, params in p[var.label].items():
                var[etiqueta] = _mf(var.universe, params)
        self.fiabilidad["baja"] = fuzz.trapmf(self.fiabilidad.universe, [0, 0, 20, 45])
        self.fiabilidad["media"] = fuzz.trimf(self.fiabilidad.universe, [30, 52, 75])
        self.fiabilidad["alta"] = fuzz.trapmf(self.fiabilidad.universe, [60, 82, 100, 100])

        d, q, c, s, k, f = (self.distancia, self.calidad, self.confianza,
                            self.solapamiento, self.calibracion, self.fiabilidad)
        self.reglas = [
            # Distancia grande respecto a la línea: la decisión es robusta
            ctrl.Rule(d["lejos"] & ~k["baja"] & ~c["baja"], f["alta"]),
            ctrl.Rule(d["lejos"] & (k["baja"] | c["baja"]), f["media"]),
            # Jugada ajustada: solo es fiable con todo a favor
            ctrl.Rule(d["cerca"], f["baja"]),
            ctrl.Rule(d["media"] & q["alta"] & c["alta"] & k["alta"] & s["bajo"], f["alta"]),
            ctrl.Rule(d["media"] & (q["media"] | c["media"] | k["media"] | s["medio"]), f["media"]),
            # Factores que degradan la medición
            ctrl.Rule(k["baja"] & ~d["lejos"], f["baja"]),
            ctrl.Rule(q["baja"] & ~d["lejos"], f["baja"]),
            ctrl.Rule(c["baja"] & ~d["lejos"], f["baja"]),
            ctrl.Rule(s["alto"] & ~d["lejos"], f["baja"]),
            ctrl.Rule(s["alto"] & d["lejos"], f["media"]),
        ]
        self.sistema = ctrl.ControlSystem(self.reglas)

    def evaluar(self, distancia, calidad, confianza, solapamiento, calibracion):
        sim = ctrl.ControlSystemSimulation(self.sistema)
        sim.input["distancia"] = float(np.clip(abs(distancia), 0, 5))
        sim.input["calidad"] = float(np.clip(calidad, 0, 1))
        sim.input["confianza"] = float(np.clip(confianza, 0, 1))
        sim.input["solapamiento"] = float(np.clip(solapamiento, 0, 1))
        sim.input["calibracion"] = float(np.clip(calibracion, 0, 1))
        sim.compute()
        return float(sim.output["fiabilidad"]), sim

    @staticmethod
    def etiqueta(valor):
        if valor < UMBRAL_BAJA:
            return "baja"
        if valor < UMBRAL_ALTA:
            return "media"
        return "alta"


def fiabilidad_calibracion(error_m):
    """Convierte el error de reproyección (m) en una fiabilidad 0..1."""
    return float(np.clip(1.0 - (error_m - 0.1) / 0.9, 0.0, 1.0))


def entradas_desde_hechos(mt):
    """Construye las entradas borrosas a partir de la memoria de trabajo final.

    La 'distancia' es la que decide la regla aplicada: al balón, al penúltimo
    adversario o a la línea de medio campo.
    """
    s_att = mt["s_atacante"]
    pos = mt.get("posicion")
    confs = [mt.get("conf_atacante", 1.0)]
    solaps = [mt.get("solap_atacante", 0.0)]
    if pos == "legal" and mt.get("en_campo_contrario") is False:
        dist = s_att
    elif pos == "legal" and mt.get("por_delante_balon") is False:
        dist = s_att - mt["s_balon"]
        confs.append(mt.get("conf_balon", 0.0))
    elif pos == "legal" and mt.get("dos_adversarios_delante"):
        dist = s_att - (mt["s_penultimo"] if mt.get("s_penultimo") is not None else s_att)
        confs.append(mt.get("conf_penultimo", 0.0))
        solaps.append(mt.get("solap_penultimo", 0.0))
    elif mt.get("margen") is not None:
        dist = mt["margen"]
        ref = mt.get("referencia_es") or ""
        confs.append(mt.get("conf_balon", 0.0) if ref.startswith("balon")
                     else mt.get("conf_penultimo", 0.0))
        if "no visible" in ref:
            confs.append(0.3)
        solaps.append(mt.get("solap_penultimo", 0.0))
    else:
        dist = 0.0
        confs.append(0.0)
    return {
        "distancia": abs(dist),
        "calidad": mt.get("calidad", 0.5),
        "confianza": min(confs),
        "solapamiento": max(solaps),
        "calibracion": fiabilidad_calibracion(mt.get("error_calibracion", 0.5)),
    }
