"""Modelo geométrico del terreno de juego.

Sistema de coordenadas del campo (el mismo que usa SoccerNet):
  - Origen en el punto central, unidades en metros.
  - Eje x a lo largo del campo: portería izquierda en x = -52.5, derecha en x = +52.5.
  - Eje y a lo ancho: banda superior en y = -34, banda inferior en y = +34.

Para aplicar la Regla 11 se usa un eje longitudinal "s" cuyo sentido positivo
apunta hacia la portería contraria:  s = direccion * x, con direccion = +1 si el
equipo atacante ataca hacia la portería derecha y -1 si ataca hacia la izquierda.
La línea de medio campo es s = 0 y la línea de meta atacada es s = +52.5.
"""
import numpy as np

LARGO = 105.0
ANCHO = 68.0
MEDIO_LARGO = LARGO / 2
MEDIO_ANCHO = ANCHO / 2

# Medidas reglamentarias (Regla 1)
AREA_GRANDE_FONDO = 16.5
AREA_GRANDE_MEDIO_ANCHO = 20.16
AREA_PEQ_FONDO = 5.5
AREA_PEQ_MEDIO_ANCHO = 9.16
PENALTI = 11.0
RADIO_CIRCULO = 9.15
POSTE = 3.66

_X1 = MEDIO_LARGO
_XG = MEDIO_LARGO - AREA_GRANDE_FONDO
_XP = MEDIO_LARGO - AREA_PEQ_FONDO

# Puntos de referencia con nombre, utilizados para calibrar la homografía
# (marcado manual o ajuste automático). izq: x<0, der: x>0, sup: y<0, inf: y>0.
PUNTOS_REFERENCIA = {
    "esquina_izq_sup": (-_X1, -MEDIO_ANCHO),
    "esquina_izq_inf": (-_X1, MEDIO_ANCHO),
    "esquina_der_sup": (_X1, -MEDIO_ANCHO),
    "esquina_der_inf": (_X1, MEDIO_ANCHO),
    "medio_sup": (0.0, -MEDIO_ANCHO),
    "medio_inf": (0.0, MEDIO_ANCHO),
    "centro": (0.0, 0.0),
    "circulo_sup": (0.0, -RADIO_CIRCULO),
    "circulo_inf": (0.0, RADIO_CIRCULO),
    "area_izq_sup_meta": (-_X1, -AREA_GRANDE_MEDIO_ANCHO),
    "area_izq_inf_meta": (-_X1, AREA_GRANDE_MEDIO_ANCHO),
    "area_izq_sup": (-_XG, -AREA_GRANDE_MEDIO_ANCHO),
    "area_izq_inf": (-_XG, AREA_GRANDE_MEDIO_ANCHO),
    "area_der_sup_meta": (_X1, -AREA_GRANDE_MEDIO_ANCHO),
    "area_der_inf_meta": (_X1, AREA_GRANDE_MEDIO_ANCHO),
    "area_der_sup": (_XG, -AREA_GRANDE_MEDIO_ANCHO),
    "area_der_inf": (_XG, AREA_GRANDE_MEDIO_ANCHO),
    "areapeq_izq_sup_meta": (-_X1, -AREA_PEQ_MEDIO_ANCHO),
    "areapeq_izq_inf_meta": (-_X1, AREA_PEQ_MEDIO_ANCHO),
    "areapeq_izq_sup": (-_XP, -AREA_PEQ_MEDIO_ANCHO),
    "areapeq_izq_inf": (-_XP, AREA_PEQ_MEDIO_ANCHO),
    "areapeq_der_sup_meta": (_X1, -AREA_PEQ_MEDIO_ANCHO),
    "areapeq_der_inf_meta": (_X1, AREA_PEQ_MEDIO_ANCHO),
    "areapeq_der_sup": (_XP, -AREA_PEQ_MEDIO_ANCHO),
    "areapeq_der_inf": (_XP, AREA_PEQ_MEDIO_ANCHO),
    "penalti_izq": (-(MEDIO_LARGO - PENALTI), 0.0),
    "penalti_der": (MEDIO_LARGO - PENALTI, 0.0),
    "poste_izq_sup": (-_X1, -POSTE),
    "poste_izq_inf": (-_X1, POSTE),
    "poste_der_sup": (_X1, -POSTE),
    "poste_der_inf": (_X1, POSTE),
}

# Segmentos rectos del campo (para dibujar el plano y comparar con líneas detectadas).
# Las claves coinciden con los nombres de líneas de SoccerNet.
SEGMENTOS = {
    "Side line top": ((-_X1, -MEDIO_ANCHO), (_X1, -MEDIO_ANCHO)),
    "Side line bottom": ((-_X1, MEDIO_ANCHO), (_X1, MEDIO_ANCHO)),
    "Side line left": ((-_X1, -MEDIO_ANCHO), (-_X1, MEDIO_ANCHO)),
    "Side line right": ((_X1, -MEDIO_ANCHO), (_X1, MEDIO_ANCHO)),
    "Middle line": ((0, -MEDIO_ANCHO), (0, MEDIO_ANCHO)),
    "Big rect. left main": ((-_XG, -AREA_GRANDE_MEDIO_ANCHO), (-_XG, AREA_GRANDE_MEDIO_ANCHO)),
    "Big rect. left top": ((-_X1, -AREA_GRANDE_MEDIO_ANCHO), (-_XG, -AREA_GRANDE_MEDIO_ANCHO)),
    "Big rect. left bottom": ((-_X1, AREA_GRANDE_MEDIO_ANCHO), (-_XG, AREA_GRANDE_MEDIO_ANCHO)),
    "Big rect. right main": ((_XG, -AREA_GRANDE_MEDIO_ANCHO), (_XG, AREA_GRANDE_MEDIO_ANCHO)),
    "Big rect. right top": ((_X1, -AREA_GRANDE_MEDIO_ANCHO), (_XG, -AREA_GRANDE_MEDIO_ANCHO)),
    "Big rect. right bottom": ((_X1, AREA_GRANDE_MEDIO_ANCHO), (_XG, AREA_GRANDE_MEDIO_ANCHO)),
    "Small rect. left main": ((-_XP, -AREA_PEQ_MEDIO_ANCHO), (-_XP, AREA_PEQ_MEDIO_ANCHO)),
    "Small rect. left top": ((-_X1, -AREA_PEQ_MEDIO_ANCHO), (-_XP, -AREA_PEQ_MEDIO_ANCHO)),
    "Small rect. left bottom": ((-_X1, AREA_PEQ_MEDIO_ANCHO), (-_XP, AREA_PEQ_MEDIO_ANCHO)),
    "Small rect. right main": ((_XP, -AREA_PEQ_MEDIO_ANCHO), (_XP, AREA_PEQ_MEDIO_ANCHO)),
    "Small rect. right top": ((_X1, -AREA_PEQ_MEDIO_ANCHO), (_XP, -AREA_PEQ_MEDIO_ANCHO)),
    "Small rect. right bottom": ((_X1, AREA_PEQ_MEDIO_ANCHO), (_XP, AREA_PEQ_MEDIO_ANCHO)),
}


def direccion_a_signo(direccion):
    """Convierte la dirección de ataque a +1 (hacia x positivo) o -1."""
    if isinstance(direccion, (int, float, np.integer, np.floating)):
        return 1 if direccion >= 0 else -1
    d = str(direccion).strip().lower()
    if d in ("derecha", "der", "right", "+x", "+1", "1"):
        return 1
    if d in ("izquierda", "izq", "left", "-x", "-1"):
        return -1
    raise ValueError(f"Dirección de ataque no reconocida: {direccion!r}")


def a_eje_ataque(x, direccion):
    """Coordenada longitudinal s (positiva hacia la portería atacada)."""
    return direccion_a_signo(direccion) * np.asarray(x, dtype=float)


def dentro_del_campo(x, y, margen=0.0):
    return (abs(x) <= MEDIO_LARGO + margen) and (abs(y) <= MEDIO_ANCHO + margen)


def puntos_circulo(cx=0.0, cy=0.0, r=RADIO_CIRCULO, n=48):
    t = np.linspace(0, 2 * np.pi, n)
    return np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], axis=1)
