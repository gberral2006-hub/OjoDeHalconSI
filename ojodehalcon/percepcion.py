"""Bloque 1: Percepción Computacional.

Técnicas (siguiendo los cuadernos de prácticas de la asignatura):
  - Espacios de color RGB/HSV/Lab e histogramas (CP02, CP06).
  - Filtrado gaussiano, mediana, bilateral y ecualización CLAHE (CP04).
  - Umbralización y segmentación por color (CP08).
  - Morfología matemática: apertura, cierre, top-hat (CP05).
  - Canny y transformada de Hough (CP10).
  - Contornos, componentes conexas y watershed (CP09, Problema 1).
  - K-means de color para separar equipaciones (Problema 9).
"""
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from skimage import measure


# ---------------------------------------------------------------- utilidades

def cargar_imagen(ruta):
    """Lee una imagen BGR (admite rutas con acentos en Windows)."""
    datos = np.fromfile(str(ruta), dtype=np.uint8)
    img = cv2.imdecode(datos, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"No se puede leer la imagen: {ruta}")
    return img


def guardar_imagen(ruta, img):
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(ruta.suffix or ".jpg", img)
    if not ok:
        raise IOError(f"No se puede guardar {ruta}")
    buf.tofile(str(ruta))


def _kernel(n, forma=cv2.MORPH_ELLIPSE):
    return cv2.getStructuringElement(forma, (n, n))


# ------------------------------------------------------------ preprocesado

def preprocesar(img, filtro="bilateral", ecualizar=True):
    """Reduce ruido y mejora el contraste.

    filtro: 'ninguno' | 'gaussiano' | 'mediana' | 'bilateral'
    ecualizar: aplica CLAHE sobre la luminancia (canal L de Lab), sin alterar el color.
    """
    if filtro == "gaussiano":
        out = cv2.GaussianBlur(img, (5, 5), 0)
    elif filtro == "mediana":
        out = cv2.medianBlur(img, 5)
    elif filtro == "bilateral":
        out = cv2.bilateralFilter(img, 7, 50, 50)
    elif filtro in (None, "ninguno"):
        out = img.copy()
    else:
        raise ValueError(f"Filtro desconocido: {filtro}")
    if ecualizar:
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return out


def calidad_imagen(img):
    """Medidas de calidad normalizadas en [0, 1] (1 = mejor)."""
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Normalizamos a 720 px de alto para que la nitidez no dependa de la resolución
    esc = 720.0 / gris.shape[0]
    g = cv2.resize(gris, None, fx=esc, fy=esc, interpolation=cv2.INTER_AREA)
    var_lap = float(cv2.Laplacian(g, cv2.CV_64F).var())
    nitidez = float(np.clip((np.log10(var_lap + 1) - 1.0) / 1.5, 0, 1))   # 10 -> 0, ~316 -> 1
    contraste = float(np.clip(g.std() / 60.0, 0, 1))
    resolucion = float(np.clip(gris.shape[0] / 1080.0, 0, 1))
    # Ruido: diferencia con una versión filtrada con la mediana
    ruido = float(np.abs(g.astype(np.int16) - cv2.medianBlur(g, 3).astype(np.int16)).mean())
    limpieza = float(np.clip(1 - (ruido - 2.0) / 8.0, 0, 1))
    global_ = 0.45 * nitidez + 0.2 * contraste + 0.2 * resolucion + 0.15 * limpieza
    return {"nitidez": nitidez, "var_laplaciano": var_lap, "contraste": contraste,
            "resolucion": resolucion, "limpieza": limpieza, "calidad": float(global_)}


# ------------------------------------------------------------------ césped

def mascara_cesped(img):
    """Segmenta el césped por color en HSV.

    El tono del césped se obtiene del pico del histograma de H entre los píxeles
    saturados (así se adapta a la iluminación de cada estadio). Devuelve:
      cesped: píxeles de césped (uint8 0/255)
      campo:  región del terreno de juego (componente principal de césped con
              los huecos rellenos), que incluye a jugadores y líneas pero
              excluye gradas y publicidad.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    sat = (s > 40) & (v > 30)
    hist = cv2.calcHist([h], [0], sat.astype(np.uint8), [180], [0, 180]).ravel()
    hist[:25] = 0
    hist[100:] = 0       # el verde está entre ~25 y ~100 en OpenCV
    hist = np.convolve(hist, np.ones(5) / 5, mode="same")
    pico = int(np.argmax(hist)) if hist.max() > 0 else 50
    margen = 14
    cesped = ((h >= pico - margen) & (h <= pico + margen) & (s > 35) & (v > 25)).astype(np.uint8) * 255
    cesped = cv2.morphologyEx(cesped, cv2.MORPH_OPEN, _kernel(3))

    # Región del campo: mayor componente tras un cierre, con los huecos rellenos
    # (los huecos son jugadores, líneas y balón rodeados de césped)
    grande = cv2.morphologyEx(cesped, cv2.MORPH_CLOSE, _kernel(15))
    n, etiquetas, stats, _ = cv2.connectedComponentsWithStats(grande, 8)
    campo = np.zeros_like(cesped)
    if n > 1:
        idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        comp = (etiquetas == idx).astype(np.uint8) * 255
        contornos, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(campo, [max(contornos, key=cv2.contourArea)], -1, 255, -1)
    return cesped, campo, pico


# ----------------------------------------------------------------- líneas

def mascara_lineas(img, campo, cesped=None):
    """Píxeles de líneas blancas del campo: top-hat sobre la luminancia + umbral."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0]
    tophat = cv2.morphologyEx(L, cv2.MORPH_TOPHAT, _kernel(15))
    _, m = cv2.threshold(tophat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    blanco = ((hsv[:, :, 1] < 90) & (hsv[:, :, 2] > 130)).astype(np.uint8) * 255
    m = cv2.bitwise_and(m, blanco)
    m = cv2.bitwise_and(m, campo)
    return m


def detectar_lineas(img, campo, cesped=None, min_long_rel=0.06):
    """Canny + Hough probabilístico sobre la máscara de líneas.

    Devuelve una lista de segmentos [x1, y1, x2, y2] y sus intersecciones.
    """
    m = mascara_lineas(img, campo, cesped)
    bordes = cv2.Canny(m, 50, 150)
    min_long = int(min_long_rel * img.shape[1])
    segs = cv2.HoughLinesP(bordes, 1, np.pi / 360, threshold=60,
                           minLineLength=min_long, maxLineGap=20)
    segs = [] if segs is None else [s[0].astype(float) for s in segs]
    segs = _fusionar_segmentos(segs)
    return segs, intersecciones(segs, img.shape)


def _fusionar_segmentos(segs, tol_ang=2.0, tol_dist=12.0):
    """Une segmentos casi colineales (los dos bordes de cada línea pintada)."""
    grupos = []
    for s in sorted(segs, key=lambda s: -np.hypot(s[2] - s[0], s[3] - s[1])):
        ang = np.degrees(np.arctan2(s[3] - s[1], s[2] - s[0])) % 180
        for g in grupos:
            dang = abs(ang - g["ang"])
            dang = min(dang, 180 - dang)
            if dang < tol_ang and _dist_punto_recta(((s[0] + s[2]) / 2, (s[1] + s[3]) / 2), g["seg"]) < tol_dist:
                g["pts"].extend([(s[0], s[1]), (s[2], s[3])])
                break
        else:
            grupos.append({"ang": ang, "seg": s, "pts": [(s[0], s[1]), (s[2], s[3])]})
    out = []
    for g in grupos:
        p = np.array(g["pts"])
        d = np.array([np.cos(np.radians(g["ang"])), np.sin(np.radians(g["ang"]))])
        t = (p - p.mean(0)) @ d
        a, b = p.mean(0) + t.min() * d, p.mean(0) + t.max() * d
        out.append(np.array([a[0], a[1], b[0], b[1]]))
    return out


def _dist_punto_recta(p, s):
    x1, y1, x2, y2 = s
    num = abs((y2 - y1) * p[0] - (x2 - x1) * p[1] + x2 * y1 - y2 * x1)
    return num / (np.hypot(x2 - x1, y2 - y1) + 1e-9)


def intersecciones(segs, forma, ang_min=20.0):
    """Puntos de corte entre pares de rectas no paralelas que caen en la imagen."""
    h, w = forma[:2]
    pts = []
    for i in range(len(segs)):
        for j in range(i + 1, len(segs)):
            a, b = segs[i], segs[j]
            da = np.array([a[2] - a[0], a[3] - a[1]])
            db = np.array([b[2] - b[0], b[3] - b[1]])
            cosang = abs(da @ db) / (np.linalg.norm(da) * np.linalg.norm(db) + 1e-9)
            if np.degrees(np.arccos(np.clip(cosang, -1, 1))) < ang_min:
                continue
            A = np.array([da, -db]).T
            try:
                t, _ = np.linalg.solve(A, np.array([b[0] - a[0], b[1] - a[1]]))
            except np.linalg.LinAlgError:
                continue
            p = np.array([a[0], a[1]]) + t * da
            if 0 <= p[0] < w and 0 <= p[1] < h:
                pts.append(p)
    return np.array(pts) if pts else np.zeros((0, 2))


# --------------------------------------------------------------- jugadores

@dataclass
class Deteccion:
    bbox: tuple                 # (x, y, w, h) en píxeles
    confianza: float = 1.0      # 0..1
    color: np.ndarray = None    # color medio de la camiseta en Lab
    grupo: int = -1             # cluster de color (equipación)
    solapamiento: float = 0.0   # 0..1: grado de contacto con otras detecciones
    manual: bool = False        # marcada/corregida a mano
    extra: dict = field(default_factory=dict)

    @property
    def pie(self):
        x, y, w, h = self.bbox
        return np.array([x + w / 2.0, y + h], float)

    @property
    def pies(self):
        """Esquinas inferiores izquierda, centro y derecha (sobre el césped)."""
        x, y, w, h = self.bbox
        return np.array([[x, y + h], [x + w / 2.0, y + h], [x + w, y + h]], float)


def mascara_objetos(img, cesped, campo):
    """Píxeles que no son césped dentro del terreno, sin las líneas finas."""
    no_cesped = cv2.bitwise_and(cv2.bitwise_not(cesped), campo)
    # Las líneas pintadas son estructuras blancas finas: se eliminan con una
    # apertura (lo que sobrevive a la apertura es "grueso", p. ej. una camiseta).
    # El grosor aparente de las líneas crece hacia la parte baja de la imagen
    # (más cerca de la cámara): se usa un elemento estructurante mayor en cada franja.
    lineas = mascara_lineas(img, campo)
    alto = img.shape[0]
    gruesas = np.zeros_like(lineas)
    franjas = [(0.0, 0.4, 0.006), (0.4, 0.7, 0.010), (0.7, 1.0, 0.014)]
    for a, b, k in franjas:
        y0, y1 = int(a * alto), int(b * alto)
        kk = max(5, int(k * alto) | 1)
        y0e = max(0, y0 - kk)
        op = cv2.morphologyEx(lineas[y0e:y1 + kk], cv2.MORPH_OPEN, _kernel(kk))
        gruesas[y0:y1] = op[y0 - y0e:y0 - y0e + (y1 - y0)]
    finas = cv2.subtract(lineas, gruesas)
    m = cv2.subtract(no_cesped, cv2.dilate(finas, _kernel(3)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _kernel(3))
    # Cierre vertical para unir cabeza, tronco y piernas
    # (la altura del elemento estructurante es proporcional a la de la imagen; une
    #  también las piernas cuando el pantalón tiene un color parecido al césped)
    alto = max(11, int(0.022 * img.shape[0]) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, alto)))
    # Recortar el borde del campo para no confundir la publicidad con jugadores
    borde = cv2.erode(campo, _kernel(9))
    return cv2.bitwise_and(m, borde)


def detectar_jugadores(img, cesped=None, campo=None, H=None, separar=True):
    """Localiza jugadores como componentes conexas no-césped dentro del campo.

    Si se dispone de la homografía H se filtran las regiones por su altura
    esperada (~1.8 m) según la escala local de la perspectiva.
    """
    if cesped is None or campo is None:
        cesped, campo, _ = mascara_cesped(img)
    m = mascara_objetos(img, cesped, campo)
    alto_img = img.shape[0]
    n, etq, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    dets = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if h < 0.025 * alto_img or h > 0.45 * alto_img or area < 60:
            continue
        aspecto = h / max(w, 1)
        if aspecto < 0.6:
            # Demasiado ancho: varios jugadores juntos -> watershed
            if separar and aspecto > 0.25:
                dets.extend(_separar_watershed(etq[y:y + h, x:x + w] == i, x, y))
            continue
        extension = area / float(w * h)
        if extension < 0.2 or aspecto > 6.0 or w < 0.004 * img.shape[1]:
            continue   # restos de líneas: muy alargados o muy estrechos
        # Descriptores de forma con scikit-image (CP11-CP13): solidez y excentricidad
        props = measure.regionprops((etq[y:y + h, x:x + w] == i).astype(np.uint8))[0]
        dets.append(Deteccion((int(x), int(y), int(w), int(h)),
                              extra={"area": int(area), "solidez": float(props.solidity),
                                     "excentricidad": float(props.eccentricity)}))

    if H is not None:
        dets = [d for d in dets if _altura_plausible(d, H)]
    for d in dets:
        d.confianza = _confianza_forma(d)
    _calcular_solapamiento(dets)
    return dets


def _separar_watershed(mask, ox, oy):
    """Separa una región con varios jugadores mediante watershed sobre la transformada de distancia."""
    m = mask.astype(np.uint8) * 255
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    if dist.max() <= 0:
        return []
    _, picos = cv2.threshold(dist, 0.5 * dist.max(), 255, cv2.THRESH_BINARY)
    picos = picos.astype(np.uint8)
    n, marcadores = cv2.connectedComponents(picos)
    if n <= 2:
        h, w = m.shape
        return [Deteccion((ox, oy, w, h), confianza=0.4, extra={"fusion": True})]
    marcadores = marcadores + 1
    marcadores[(m > 0) & (picos == 0)] = 0
    color = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
    marcadores = cv2.watershed(color, marcadores.astype(np.int32))
    out = []
    for k in range(2, n + 1):
        ys, xs = np.where(marcadores == k)
        if len(xs) < 30:
            continue
        x, y, w, h = xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
        out.append(Deteccion((int(ox + x), int(oy + y), int(w), int(h)), confianza=0.5,
                             extra={"watershed": True}))
    return out


def _altura_plausible(det, H, alto_m=1.8, tol=(0.35, 2.2)):
    from .homografia import pixeles_por_metro
    try:
        ppm = pixeles_por_metro(H, det.pie)
    except Exception:
        return True
    if not np.isfinite(ppm) or ppm <= 0:
        return True
    esperado = alto_m * ppm
    det.extra["altura_esperada_px"] = esperado
    return tol[0] * esperado <= det.bbox[3] <= tol[1] * esperado


def _confianza_forma(det):
    x, y, w, h = det.bbox
    aspecto = h / max(w, 1)
    c_aspecto = float(np.exp(-((aspecto - 2.6) / 1.4) ** 2))
    c_ext = float(np.clip(det.extra.get("area", w * h * 0.5) / (w * h) / 0.5, 0, 1))
    c_sol = float(np.clip((det.extra.get("solidez", 0.7) - 0.3) / 0.5, 0, 1))
    c = 0.5 * c_aspecto + 0.25 * c_ext + 0.25 * c_sol
    if "altura_esperada_px" in det.extra:
        r = h / det.extra["altura_esperada_px"]
        c *= float(np.exp(-((r - 1.0) / 0.5) ** 2)) * 0.5 + 0.5
    if det.extra.get("watershed") or det.extra.get("fusion"):
        c *= 0.7
    return float(np.clip(c, 0.05, 1.0))


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / float(aw * ah + bw * bh - inter + 1e-9)


def _calcular_solapamiento(dets):
    for i, d in enumerate(dets):
        x, y, w, h = d.bbox
        expandida = (x - 0.15 * w, y, 1.3 * w, h)
        s = 0.0
        for j, e in enumerate(dets):
            if i != j:
                s = max(s, iou(expandida, e.bbox) * 3)
        if d.extra.get("fusion") or d.extra.get("watershed"):
            s = max(s, 0.6)
        d.solapamiento = float(np.clip(s, 0, 1))


def solapamiento_bbox(bbox, otras):
    """Grado de solapamiento (0..1) de una caja con un conjunto de cajas."""
    x, y, w, h = bbox
    exp = (x - 0.15 * w, y, 1.3 * w, h)
    s = 0.0
    for o in otras:
        if tuple(o) != tuple(bbox):
            s = max(s, iou(exp, o) * 3)
    return float(np.clip(s, 0, 1))


# ------------------------------------------------------------- equipaciones

def color_camiseta(img, bbox, cesped=None):
    """Color mediano (Lab) de la zona del tronco, excluyendo píxeles de césped."""
    x, y, w, h = [int(round(v)) for v in bbox]
    H_, W_ = img.shape[:2]
    y0, y1 = y + int(0.12 * h), y + int(0.42 * h)
    x0, x1 = x + int(0.2 * w), x + int(0.8 * w)
    y0, y1 = max(0, y0), min(H_, max(y1, y0 + 1))
    x0, x1 = max(0, x0), min(W_, max(x1, x0 + 1))
    roi = img[y0:y1, x0:x1]
    if roi.size == 0:
        return None
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    if cesped is not None:
        mask = cesped[y0:y1, x0:x1].reshape(-1) == 0
        if mask.sum() >= 10:
            lab = lab[mask]
    return np.median(lab, axis=0)


def _rasgo_color(c):
    # Luminancia muy atenuada: lo que distingue las equipaciones es el croma (a, b)
    return [0.3 * c[0], 1.5 * (c[1] - 128), 1.5 * (c[2] - 128)]


def agrupar_equipos(img, dets, cesped=None, k=3):
    """Agrupa las detecciones por color de camiseta con k-means (cv2.kmeans).

    Se usan los canales Lab con la luminancia atenuada, para ser más robustos
    frente a sombras. Devuelve los centros de los grupos.
    """
    feats, idx = [], []
    for i, d in enumerate(dets):
        c = color_camiseta(img, d.bbox, cesped)
        d.color = c
        if c is not None:
            feats.append(_rasgo_color(c))
            idx.append(i)
    if len(feats) < k:
        for i in idx:
            dets[i].grupo = 0
        return np.array(feats, np.float32)
    datos = np.array(feats, np.float32)
    criterio = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
    _, etq, centros = cv2.kmeans(datos, k, None, criterio, 5, cv2.KMEANS_PP_CENTERS)
    for j, i in enumerate(idx):
        dets[i].grupo = int(etq[j, 0])
        dist = np.linalg.norm(datos[j] - centros[etq[j, 0]])
        dets[i].extra["dist_color"] = float(dist)
    return centros


def asignar_roles(dets, idx_atacante, centros):
    """A partir del atacante seleccionado decide qué grupo es atacante y cuál defensor.

    Los dos grupos más numerosos son los equipos; el resto (árbitros, porteros)
    queda como 'otro'. Si el atacante cae en un grupo minoritario se le asocia al
    equipo con el color más parecido.
    """
    grupos = [d.grupo for d in dets if d.grupo >= 0]
    if not grupos:
        return {}
    cuenta = np.bincount(grupos, minlength=len(centros) if len(centros) else 1)
    orden = list(np.argsort(-cuenta))
    equipos = orden[:2]
    g_att = dets[idx_atacante].grupo
    if g_att not in equipos and len(equipos) == 2 and dets[idx_atacante].color is not None:
        c = dets[idx_atacante].color
        f = np.array(_rasgo_color(c), np.float32)
        g_att = min(equipos, key=lambda g: np.linalg.norm(centros[g] - f))
    g_def = [g for g in equipos if g != g_att]
    g_def = g_def[0] if g_def else -99
    roles = {}
    for i, d in enumerate(dets):
        if i == idx_atacante or d.grupo == g_att:
            roles[i] = "atacante"
        elif d.grupo == g_def:
            roles[i] = "defensor"
        else:
            roles[i] = "otro"
    return roles


# ------------------------------------------------------------------ balón

def detectar_balon(img, cesped=None, campo=None, H=None, dets=None):
    """Busca el balón: región pequeña, clara y circular sobre el césped.

    Devuelve (punto_imagen, confianza) o (None, 0).
    """
    if cesped is None or campo is None:
        cesped, campo, _ = mascara_cesped(img)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    claro = ((hsv[:, :, 2] > 150) & (hsv[:, :, 1] < 110)).astype(np.uint8) * 255
    cand = cv2.bitwise_and(claro, cv2.bitwise_not(cesped))
    cand = cv2.bitwise_and(cand, cv2.erode(campo, _kernel(9)))
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, _kernel(2))
    contornos, _ = cv2.findContours(cand, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mejor, mejor_p = None, 0.0
    for c in contornos:
        area = cv2.contourArea(c)
        if area < 6:
            continue
        (cx, cy), r = cv2.minEnclosingCircle(c)
        if r < 2 or r > 0.03 * img.shape[0]:
            continue
        perim = cv2.arcLength(c, True)
        circularidad = 4 * np.pi * area / (perim * perim + 1e-9)
        llenado = area / (np.pi * r * r + 1e-9)
        p = float(np.clip(circularidad, 0, 1) * np.clip(llenado / 0.7, 0, 1))
        # El balón está rodeado de césped (descarta redes, postes y camisetas)
        anillo = np.zeros(cesped.shape, np.uint8)
        cv2.circle(anillo, (int(cx), int(cy)), int(2.5 * r + 2), 255, -1)
        cv2.circle(anillo, (int(cx), int(cy)), int(1.3 * r + 1), 0, -1)
        x0, y0 = max(0, int(cx - 3 * r - 3)), max(0, int(cy - 3 * r - 3))
        sub_a = anillo[y0:int(cy + 3 * r + 3), x0:int(cx + 3 * r + 3)]
        sub_c = cesped[y0:int(cy + 3 * r + 3), x0:int(cx + 3 * r + 3)]
        frac = float((sub_c[sub_a > 0] > 0).mean()) if (sub_a > 0).any() else 0.0
        p *= float(np.clip((frac - 0.3) / 0.5, 0, 1))
        if H is not None:
            from .homografia import pixeles_por_metro, proyectar
            try:
                # Fuera del rectángulo de juego (p. ej. la red de la portería) no puede estar
                xb, yb = proyectar(H, [(cx, cy + r)])[0]
                if abs(xb) > 53.0 or abs(yb) > 34.5:
                    continue
                # Tamaño esperado (0.22 m); el desenfoque de movimiento lo agranda
                esperado = 0.22 * pixeles_por_metro(H, (cx, cy + r)) / 2
                p *= float(np.exp(-np.log(r / max(esperado, 1e-3) / 1.5) ** 2 / (2 * 0.6 ** 2)))
            except Exception:
                pass
        # Penalizar candidatos que estén en el tronco o la cabeza de un jugador
        if dets:
            for d in dets:
                x, y, w, h = d.bbox
                if x <= cx <= x + w and y <= cy <= y + 0.8 * h:
                    p *= 0.1
                    break
        if p > mejor_p:
            mejor, mejor_p = np.array([cx, cy + r]), p
    if mejor is None or mejor_p < 0.15:
        return None, 0.0
    return mejor, float(mejor_p)


# --------------------------------------------------------------- resumen

def percibir(img, H=None, filtro="bilateral", ecualizar=True, con_lineas=True):
    """Ejecuta toda la cadena de percepción sobre una imagen BGR."""
    pre = preprocesar(img, filtro, ecualizar)
    cesped, campo, pico = mascara_cesped(pre)
    dets = detectar_jugadores(pre, cesped, campo, H=H)
    centros = agrupar_equipos(pre, dets, cesped)
    balon, conf_balon = detectar_balon(pre, cesped, campo, H=H, dets=dets)
    segs, inter = (detectar_lineas(pre, campo, cesped) if con_lineas else ([], np.zeros((0, 2))))
    return {
        "preprocesada": pre,
        "cesped": cesped,
        "campo": campo,
        "tono_cesped": pico,
        "jugadores": dets,
        "centros_color": centros,
        "balon": balon,
        "conf_balon": conf_balon,
        "lineas": segs,
        "intersecciones": inter,
        "calidad": calidad_imagen(img),
    }
