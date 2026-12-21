"""Representación de la escena y extracción de características geométricas.

Una Escena reúne lo que el bloque de percepción (o el marcado manual) ha
obtenido de una imagen: homografía, jugadores con su equipo, balón, dirección de
ataque y calidad. A partir de ella se calculan:
  - los HECHOS que usa la base de conocimiento (Regla 11), y
  - el VECTOR DE CARACTERÍSTICAS que recibe el clasificador supervisado.

Todas las posiciones se expresan en el eje de ataque s (metros), positivo hacia
la portería contraria (ver campo.py). Para cada jugador se usa la proyección
sobre el césped de las esquinas inferiores de su caja: es la estimación de la
parte válida más adelantada (pies / cuerpo proyectado verticalmente).
"""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from . import campo, homografia


@dataclass
class Jugador:
    id: int
    bbox: tuple                     # (x, y, w, h) en píxeles
    equipo: str = "otro"            # 'atacante' | 'defensor' | 'otro'
    rol: str = "jugador"            # 'jugador' | 'portero' | 'arbitro'
    confianza: float = 1.0
    solapamiento: float = 0.0
    manual: bool = False
    # Punto adelantado marcado a mano (en imagen, sobre el césped), opcional
    punto_manual: Optional[tuple] = None

    def puntos_suelo(self):
        if self.punto_manual is not None:
            return np.array([self.punto_manual], float)
        x, y, w, h = self.bbox
        return np.array([[x, y + h], [x + w / 2.0, y + h], [x + w, y + h]], float)


@dataclass
class Escena:
    forma: tuple                    # (alto, ancho) de la imagen
    H: np.ndarray                   # homografía imagen -> campo
    direccion: int                  # +1 ataca hacia x>0, -1 hacia x<0
    jugadores: list
    id_atacante: int
    balon_img: Optional[np.ndarray] = None
    conf_balon: float = 0.0
    balon_manual: bool = False
    error_calibracion_m: float = 0.5
    calidad: dict = field(default_factory=dict)
    visibilidad: Optional[np.ndarray] = None
    extra: dict = field(default_factory=dict)

    # ---------------------------------------------------------- posiciones
    def s_jugador(self, j):
        """(s_adelantado, y) del jugador: máximo de s sobre sus puntos de suelo."""
        pc = homografia.proyectar(self.H, j.puntos_suelo())
        s = campo.a_eje_ataque(pc[:, 0], self.direccion)
        k = int(np.argmax(s))
        return float(s[k]), float(pc[k, 1])

    def atacante(self):
        for j in self.jugadores:
            if j.id == self.id_atacante:
                return j
        raise KeyError(f"No existe el atacante {self.id_atacante}")

    def defensores(self):
        return [j for j in self.jugadores if j.equipo == "defensor" and j.id != self.id_atacante]

    def s_balon(self):
        if self.balon_img is None:
            return None
        pc = homografia.proyectar(self.H, [self.balon_img])[0]
        return float(campo.a_eje_ataque(pc[0], self.direccion))


# Orden fijo de las características del clasificador
CARACTERISTICAS = [
    "margen_ref",          # s_atacante - max(s_balon, s_penultimo)  (m)
    "margen_def",          # s_atacante - s_penultimo  (m)
    "margen_balon",        # s_atacante - s_balon  (m)
    "s_atacante",          # distancia a la línea de medio campo (m, >0 campo contrario)
    "n_def_visibles",      # adversarios localizados
    "n_def_delante",       # adversarios con s >= s_atacante
    "cobertura_delante",   # fracción visible del campo por delante del atacante
    "balon_visible",
    "conf_balon",
    "conf_atacante",
    "solap_atacante",
    "conf_penultimo",
    "solap_penultimo",
    "calidad",
    "nitidez",
    "error_calibracion",
    "px_por_metro",
    "incertidumbre_m",
]


def hechos(esc: Escena):
    """Calcula los hechos geométricos de la escena (diccionario)."""
    att = esc.atacante()
    s_att, y_att = esc.s_jugador(att)
    defs = []
    for d in esc.defensores():
        s, y = esc.s_jugador(d)
        defs.append((s, y, d))
    defs.sort(key=lambda t: -t[0])          # el más cercano a su línea de meta primero
    s_bal = esc.s_balon()

    h = {
        "s_atacante": s_att,
        "y_atacante": y_att,
        "en_campo_contrario": s_att > 0.0,
        "n_def_visibles": len(defs),
        "n_def_delante": int(sum(1 for s, _, _ in defs if s >= s_att)),
        "s_ultimo": defs[0][0] if len(defs) >= 1 else None,
        "s_penultimo": defs[1][0] if len(defs) >= 2 else None,
        "id_penultimo": defs[1][2].id if len(defs) >= 2 else None,
        "id_ultimo": defs[0][2].id if len(defs) >= 1 else None,
        "s_balon": s_bal,
        "balon_visible": s_bal is not None,
        "conf_balon": float(esc.conf_balon) if s_bal is not None else 0.0,
        "balon_manual": bool(esc.balon_manual),
        "conf_atacante": float(att.confianza),
        "solap_atacante": float(att.solapamiento),
        "atacante_manual": bool(att.manual),
    }
    pen = defs[1][2] if len(defs) >= 2 else None
    h["conf_penultimo"] = float(pen.confianza) if pen else 0.0
    h["solap_penultimo"] = float(pen.solapamiento) if pen else 0.0

    # Visibilidad: ¿podría haber adversarios fuera de la imagen por delante del atacante?
    if esc.visibilidad is not None:
        h["cobertura_delante"] = homografia.cobertura_por_delante(esc.visibilidad, s_att, esc.direccion)
    else:
        h["cobertura_delante"] = 0.0

    # Referencia de la Regla 11: x_ref = max(x_balón, x_penúltimo)
    if h["s_penultimo"] is not None and s_bal is not None:
        h["s_referencia"] = max(s_bal, h["s_penultimo"])
        h["referencia_es"] = "balon" if s_bal >= h["s_penultimo"] else "penultimo"
    elif s_bal is not None:
        # Solo hay un adversario visible: el penúltimo está fuera de la imagen o por
        # detrás del atacante. El margen respecto al balón es una cota superior.
        h["s_referencia"] = s_bal
        h["referencia_es"] = "balon (penúltimo no visible)"
    else:
        h["s_referencia"] = None
        h["referencia_es"] = None
    h["margen"] = (s_att - h["s_referencia"]) if h["s_referencia"] is not None else None

    # Escala e incertidumbre de la medición (m)
    try:
        ppm = homografia.pixeles_por_metro(esc.H, att.puntos_suelo()[len(att.puntos_suelo()) // 2])
    except Exception:
        ppm = 1.0
    h["px_por_metro"] = float(ppm)
    q = esc.calidad or {}
    h["calidad"] = float(q.get("calidad", 0.5))
    h["nitidez"] = float(q.get("nitidez", 0.5))
    h["error_calibracion"] = float(esc.error_calibracion_m)
    # Un error de unos 3 px al localizar cada punto, más la calibración y el solapamiento
    err_px = 3.0 * (1 + 2 * h["solap_atacante"]) / max(ppm, 1e-3)
    h["incertidumbre_m"] = float(np.hypot(err_px * 1.4, esc.error_calibracion_m))
    return h


def vector_caracteristicas(h):
    """Convierte los hechos en el vector numérico del clasificador.

    Los valores ausentes se codifican de forma conservadora: si no se ve un
    segundo adversario se asume en su línea de meta (s = 52.5) y si no se ve el
    balón se usa el margen al penúltimo; las variables indicadoras (balón
    visible, número de adversarios, cobertura) informan de esa ausencia.
    """
    s_att = h["s_atacante"]
    s_pen = h["s_penultimo"] if h["s_penultimo"] is not None else campo.MEDIO_LARGO
    s_bal = h["s_balon"] if h["s_balon"] is not None else s_pen
    margen_ref = s_att - max(s_bal, s_pen)
    v = {
        "margen_ref": margen_ref,
        "margen_def": s_att - s_pen,
        "margen_balon": s_att - s_bal,
        "s_atacante": s_att,
        "n_def_visibles": h["n_def_visibles"],
        "n_def_delante": h["n_def_delante"],
        "cobertura_delante": h["cobertura_delante"],
        "balon_visible": float(h["balon_visible"]),
        "conf_balon": h["conf_balon"],
        "conf_atacante": h["conf_atacante"],
        "solap_atacante": h["solap_atacante"],
        "conf_penultimo": h["conf_penultimo"],
        "solap_penultimo": h["solap_penultimo"],
        "calidad": h["calidad"],
        "nitidez": h["nitidez"],
        "error_calibracion": h["error_calibracion"],
        "px_por_metro": h["px_por_metro"],
        "incertidumbre_m": h["incertidumbre_m"],
    }
    return np.array([v[k] for k in CARACTERISTICAS], float)
