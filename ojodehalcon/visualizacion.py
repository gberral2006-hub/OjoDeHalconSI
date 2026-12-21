"""Imagen anotada de salida: línea de referencia, puntos usados, distancia y fiabilidad."""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import campo, homografia

COLOR = {  # BGR
    "atacante": (40, 40, 230),
    "defensor": (230, 140, 30),
    "otro": (150, 150, 150),
    "seleccionado": (0, 0, 255),
    "penultimo": (255, 200, 0),
    "balon": (0, 220, 255),
    "ref": (255, 255, 0),
    "linea_att": (0, 0, 255),
}
COLOR_DECISION = {
    "fuera_de_juego": (30, 30, 220),
    "legal": (60, 170, 40),
    "dudoso": (0, 160, 230),
    "no_evaluable": (120, 120, 120),
}
TEXTO_DECISION = {
    "fuera_de_juego": "POSICIÓN DE FUERA DE JUEGO",
    "legal": "POSICIÓN LEGAL",
    "dudoso": "DUDOSO",
    "no_evaluable": "NO EVALUABLE",
}


def _fuente(tam):
    for nombre in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(nombre, tam)
        except OSError:
            continue
    return ImageFont.load_default()


def _textos(img, items):
    """Dibuja textos (con acentos) usando PIL. items: (texto, (x,y), tamaño, color BGR, fondo BGR|None)."""
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil)
    for texto, (x, y), tam, color, fondo in items:
        f = _fuente(tam)
        if fondo is not None:
            caja = dr.textbbox((x, y), texto, font=f)
            dr.rectangle([caja[0] - 4, caja[1] - 3, caja[2] + 4, caja[3] + 3], fill=fondo[::-1])
        dr.text((x, y), texto, font=f, fill=color[::-1])
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def _linea_campo(img, H, x_campo, color, grosor):
    seg = homografia.linea_transversal_en_imagen(H, x_campo, img.shape)
    if seg is not None:
        a, b = seg
        cv2.line(img, tuple(np.int32(a)), tuple(np.int32(b)), color, grosor, cv2.LINE_AA)


def minimapa(esc, mt, ancho=360):
    """Vista cenital del campo con las posiciones proyectadas por la homografía."""
    esc_px = ancho / campo.LARGO
    alto = int(campo.ANCHO * esc_px)
    m = 12
    img = np.full((alto + 2 * m, ancho + 2 * m, 3), (60, 130, 60), np.uint8)

    def a_px(x, y):
        return int(m + (x + campo.MEDIO_LARGO) * esc_px), int(m + (y + campo.MEDIO_ANCHO) * esc_px)

    if esc.visibilidad is not None:
        vis = cv2.resize(esc.visibilidad.astype(np.uint8) * 255, (ancho, alto), interpolation=cv2.INTER_NEAREST)
        capa = img[m:m + alto, m:m + ancho]
        capa[vis > 0] = (capa[vis > 0] * 0.55 + np.array([120, 200, 120]) * 0.45).astype(np.uint8)
    for (p, q) in campo.SEGMENTOS.values():
        cv2.line(img, a_px(*p), a_px(*q), (255, 255, 255), 1, cv2.LINE_AA)
    circ = campo.puntos_circulo()
    cv2.polylines(img, [np.array([a_px(x, y) for x, y in circ], np.int32)], True, (255, 255, 255), 1, cv2.LINE_AA)

    sig = esc.direccion
    if mt.get("s_referencia") is not None:
        x = sig * mt["s_referencia"]
        cv2.line(img, a_px(x, -campo.MEDIO_ANCHO), a_px(x, campo.MEDIO_ANCHO), COLOR["ref"], 2)
    for j in esc.jugadores:
        pc = homografia.proyectar(esc.H, j.puntos_suelo()).mean(0)
        if not campo.dentro_del_campo(pc[0], pc[1], margen=5):
            continue
        c = COLOR.get(j.equipo, COLOR["otro"])
        r = 6 if j.id == esc.id_atacante else 4
        cv2.circle(img, a_px(*pc), r, c, -1, cv2.LINE_AA)
        if j.id == esc.id_atacante:
            cv2.circle(img, a_px(*pc), r + 3, (255, 255, 255), 2, cv2.LINE_AA)
    if esc.balon_img is not None:
        pb = homografia.proyectar(esc.H, [esc.balon_img])[0]
        if campo.dentro_del_campo(pb[0], pb[1], margen=5):
            cv2.circle(img, a_px(*pb), 4, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, a_px(*pb), 4, (0, 0, 0), 1, cv2.LINE_AA)
    # Flecha de dirección de ataque
    y0 = m + alto + m // 2 - 6
    xa, xb = (m + 10, m + 60) if sig > 0 else (m + 60, m + 10)
    cv2.arrowedLine(img, (xa, y0), (xb, y0), (255, 255, 255), 2, tipLength=0.3)
    return img


def anotar(img, esc, mt, resultado):
    """Genera la imagen anotada final."""
    out = img.copy()
    h_img, w_img = out.shape[:2]
    grosor = max(2, w_img // 640)
    sig = esc.direccion

    # Líneas: referencia (balón/penúltimo) y atacante
    if mt.get("s_referencia") is not None:
        _linea_campo(out, esc.H, sig * mt["s_referencia"], COLOR["ref"], grosor + 1)
    _linea_campo(out, esc.H, sig * mt["s_atacante"], COLOR["linea_att"], grosor)

    textos = []
    for j in esc.jugadores:
        x, y, w, h = [int(v) for v in j.bbox]
        c = COLOR.get(j.equipo, COLOR["otro"])
        g = grosor
        etiqueta = None
        if j.id == esc.id_atacante:
            c, g, etiqueta = COLOR["seleccionado"], grosor + 2, "ATACANTE"
        elif j.id == mt.get("id_penultimo"):
            c, g, etiqueta = COLOR["penultimo"], grosor + 1, "PENÚLTIMO"
        cv2.rectangle(out, (x, y), (x + w, y + h), c, g)
        for p in j.puntos_suelo():
            cv2.circle(out, tuple(np.int32(p)), g + 1, c, -1)
        if etiqueta:
            textos.append((etiqueta, (x, max(0, y - 26)), 20, (255, 255, 255), c))
    if esc.balon_img is not None:
        cv2.circle(out, tuple(np.int32(esc.balon_img)), 10 + grosor, COLOR["balon"], grosor)

    # Panel de resultados
    dec = resultado["decision"]
    col = COLOR_DECISION.get(dec, (80, 80, 80))
    margen = mt.get("margen")
    lineas = [
        (TEXTO_DECISION.get(dec, dec.upper()), 34, (255, 255, 255), col),
        (f"Regla 11 (geometría): {TEXTO_DECISION.get(resultado['posicion_reglamentaria'], '')}", 20,
         (255, 255, 255), (40, 40, 40)),
        (f"Distancia a la referencia: {'—' if margen is None else f'{100 * margen:+.0f} cm'}"
         f"  ({mt.get('referencia_es') or 'sin referencia'})", 20, (255, 255, 255), (40, 40, 40)),
        (f"Fiabilidad: {resultado['fiabilidad']:.0f}/100 ({resultado['fiabilidad_etiqueta']})", 20,
         (255, 255, 255), (40, 40, 40)),
    ]
    if resultado.get("clasificador"):
        cl = resultado["clasificador"]
        lineas.append((f"Clasificador ({cl['modelo']}): {TEXTO_DECISION.get(cl['prediccion'], cl['prediccion'])}"
                       f"  p={cl['probabilidad']:.2f}", 20, (255, 255, 255), (40, 40, 40)))
    y = 14
    for texto, tam, c_txt, fondo in lineas:
        textos.append((texto, (16, y), tam, c_txt, fondo))
        y += tam + 14
    out = _textos(out, textos)

    mini = minimapa(esc, mt, ancho=min(360, w_img // 4))
    mh, mw = mini.shape[:2]
    out[h_img - mh - 10:h_img - 10, w_img - mw - 10:w_img - 10] = mini
    return out
