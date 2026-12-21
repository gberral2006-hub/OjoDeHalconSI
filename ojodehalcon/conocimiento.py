"""Bloque 3a: Representación del conocimiento (Regla 11 de IFAB).

Sistema de producción sencillo con encadenamiento hacia delante:
  - La MEMORIA DE TRABAJO contiene hechos (pares atributo-valor) obtenidos de la
    percepción: posiciones en el eje de ataque, balón, adversarios, visibilidad...
  - La BASE DE CONOCIMIENTO es un conjunto de reglas SI-ENTONCES. Unas reglas
    derivan hechos intermedios y otras concluyen la posición del atacante.
  - El MOTOR selecciona en cada ciclo las reglas aplicables (conjunto conflicto),
    dispara la de mayor prioridad que aporte algo nuevo y repite hasta que no
    quedan reglas aplicables. Las reglas disparadas forman la explicación.

La regla de decisión (apartado 6 del diseño):
    x_ref = max(x_balón, x_penúltimo_adversario)
    fuera de juego  <=>  atacante en campo contrario  y  x_atacante > x_ref
La igualdad (estar en línea) NO es fuera de juego.
"""
from dataclasses import dataclass
from typing import Callable

FUERA = "fuera_de_juego"
LEGAL = "legal"
NO_EVALUABLE = "no_evaluable"
DUDOSO = "dudoso"

CLASES = [LEGAL, FUERA, NO_EVALUABLE]


@dataclass
class Regla:
    nombre: str
    prioridad: int
    condicion: Callable[[dict], bool]
    conclusion: Callable[[dict], dict]
    explicacion: Callable[[dict], str]


def _f(v, nd=2):
    return "?" if v is None else f"{v:.{nd}f}"


def _definido(h, *claves):
    return all(h.get(k) is not None for k in claves)


# Umbral de visibilidad: por encima se asume que cualquier adversario situado por
# delante del atacante aparecería en la imagen.
COBERTURA_COMPLETA = 0.95

BASE_CONOCIMIENTO = [
    # ----------------------------------------------------- hechos derivados
    Regla("R0a_campo_contrario", 100,
          lambda h: "en_campo_contrario" not in h and _definido(h, "s_atacante"),
          lambda h: {"en_campo_contrario": h["s_atacante"] > 0.0},
          lambda h: f"El atacante está a {_f(h['s_atacante'])} m de la línea de medio campo."),
    Regla("R0b_adversarios_ocultos", 95,
          lambda h: "posibles_ocultos" not in h and _definido(h, "cobertura_delante"),
          lambda h: {"posibles_ocultos": h["cobertura_delante"] < COBERTURA_COMPLETA},
          lambda h: (f"La imagen muestra el {100 * h['cobertura_delante']:.0f}% del campo por delante "
                     f"del atacante" + ("; podría haber adversarios fuera de la imagen."
                                        if h["cobertura_delante"] < COBERTURA_COMPLETA else
                                        "; todos los adversarios por delante son visibles."))),
    Regla("R0c_por_delante_balon", 90,
          lambda h: "por_delante_balon" not in h and _definido(h, "s_atacante", "s_balon"),
          lambda h: {"por_delante_balon": h["s_atacante"] > h["s_balon"]},
          lambda h: f"Margen respecto al balón: {_f(h['s_atacante'] - h['s_balon'])} m."),
    Regla("R0d_dos_adversarios", 90,
          lambda h: "dos_adversarios_delante" not in h and _definido(h, "n_def_delante"),
          lambda h: {"dos_adversarios_delante": h["n_def_delante"] >= 2},
          lambda h: f"Adversarios en línea o por delante del atacante: {h['n_def_delante']}."),

    # ----------------------------------------------------------- decisiones
    Regla("R1_campo_propio", 50,
          lambda h: "posicion" not in h and h.get("en_campo_contrario") is False,
          lambda h: {"posicion": LEGAL},
          lambda h: "Regla 11: el atacante está en su propio campo (la línea de medio campo cuenta "
                    "como campo propio) -> no hay posición de fuera de juego."),
    Regla("R2_detras_del_balon", 45,
          lambda h: "posicion" not in h and h.get("por_delante_balon") is False,
          lambda h: {"posicion": LEGAL},
          lambda h: "Regla 11: el atacante está en línea o por detrás del balón -> posición legal."),
    Regla("R3_dos_adversarios", 45,
          lambda h: "posicion" not in h and h.get("dos_adversarios_delante") is True,
          lambda h: {"posicion": LEGAL},
          lambda h: "Regla 11: hay al menos dos adversarios (incluido el portero) en línea o más "
                    "cerca de su línea de meta -> posición legal."),
    Regla("R4_fuera_de_juego", 40,
          lambda h: ("posicion" not in h and h.get("en_campo_contrario") is True
                     and h.get("por_delante_balon") is True
                     and h.get("dos_adversarios_delante") is False
                     and h.get("posibles_ocultos") is False),
          lambda h: {"posicion": FUERA},
          lambda h: (f"Regla 11: en campo contrario y más cerca de la línea de meta que el balón y "
                     f"que el penúltimo adversario (margen {_f(h.get('margen'))} m) -> posición de "
                     f"fuera de juego.")),
    Regla("R5_sin_balon", 30,
          lambda h: "posicion" not in h and h.get("en_campo_contrario") is True
          and h.get("s_balon") is None,
          lambda h: {"posicion": NO_EVALUABLE},
          lambda h: "No se conoce la posición del balón en el instante del pase -> no evaluable."),
    Regla("R6_adversarios_ocultos", 30,
          lambda h: "posicion" not in h and h.get("en_campo_contrario") is True
          and h.get("dos_adversarios_delante") is False and h.get("posibles_ocultos") is True,
          lambda h: {"posicion": NO_EVALUABLE},
          lambda h: "No se puede asegurar quién es el penúltimo adversario porque parte del campo "
                    "por delante del atacante no aparece en la imagen -> no evaluable."),
    Regla("R7_por_defecto", 0,
          lambda h: "posicion" not in h,
          lambda h: {"posicion": NO_EVALUABLE},
          lambda h: "Faltan datos para aplicar la Regla 11 -> no evaluable."),
]


def inferir(hechos, base=None, max_ciclos=50):
    """Encadenamiento hacia delante. Devuelve (memoria_de_trabajo, traza)."""
    base = BASE_CONOCIMIENTO if base is None else base
    mt = dict(hechos)
    traza = []
    for _ in range(max_ciclos):
        conflicto = []
        for r in base:
            try:
                if r.condicion(mt):
                    conflicto.append(r)
            except (KeyError, TypeError):
                continue
        disparada = None
        for r in sorted(conflicto, key=lambda r: -r.prioridad):
            nuevos = r.conclusion(mt)
            if any(mt.get(k, object()) != v for k, v in nuevos.items()):
                disparada = r
                break
        if disparada is None:
            break
        mt.update(nuevos)
        traza.append((disparada.nombre, disparada.explicacion(mt)))
    return mt, traza


def posicion_reglamentaria(hechos):
    """Atajo: devuelve (posicion, traza)."""
    mt, traza = inferir(hechos)
    return mt["posicion"], traza
