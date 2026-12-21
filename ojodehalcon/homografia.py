"""Corrección de perspectiva: homografía entre la imagen y el plano del césped.

La homografía H transforma puntos de la imagen (píxeles) a coordenadas del campo
(metros). Solo es válida para puntos que están sobre el plano del césped (pies,
balón en el suelo, líneas). Por eso, para cada jugador se proyecta el borde
inferior de su caja (la zona de los pies) y no la cabeza o el tronco.
"""
import cv2
import numpy as np

from . import campo


def estimar(pts_imagen, pts_campo, ransac=True, umbral_m=1.0):
    """Estima H (imagen -> campo) a partir de correspondencias.

    Devuelve (H, info) donde info contiene el error de reproyección medio en
    metros y el número de puntos usados/inliers.
    """
    pi = np.asarray(pts_imagen, dtype=np.float64).reshape(-1, 2)
    pc = np.asarray(pts_campo, dtype=np.float64).reshape(-1, 2)
    if len(pi) < 4:
        raise ValueError("Se necesitan al menos 4 correspondencias para la homografía")
    metodo = cv2.RANSAC if (ransac and len(pi) > 4) else 0
    H, mask = cv2.findHomography(pi, pc, metodo, umbral_m)
    if H is None:
        raise ValueError("No se ha podido estimar la homografía (puntos degenerados)")
    mask = np.ones(len(pi), bool) if mask is None else mask.ravel().astype(bool)
    H = normalizar_signo(H, pi[mask].mean(axis=0))
    err = np.linalg.norm(proyectar(H, pi) - pc, axis=1)
    info = {
        "error_medio_m": float(err[mask].mean()),
        "error_max_m": float(err[mask].max()),
        "n_puntos": int(len(pi)),
        "n_inliers": int(mask.sum()),
    }
    return H, info


def normalizar_signo(H, punto_img):
    """La homografía está definida salvo un factor de escala, que puede ser negativo.
    Se fija el signo para que los puntos visibles de la imagen tengan w > 0; así la
    coordenada homogénea w permite distinguir lo que está delante de la cámara."""
    H = np.asarray(H, dtype=np.float64)
    w = H[2] @ np.array([punto_img[0], punto_img[1], 1.0])
    return -H if w < 0 else H


def proyectar(H, pts):
    """Aplica la homografía a un conjunto de puntos (N,2)."""
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(p, np.asarray(H, dtype=np.float64)).reshape(-1, 2)


def inversa(H):
    return np.linalg.inv(np.asarray(H, dtype=np.float64))


def linea_transversal_en_imagen(H, x_campo, forma_imagen, y_min=-campo.MEDIO_ANCHO, y_max=campo.MEDIO_ANCHO):
    """Proyecta a la imagen la recta del campo x = x_campo (paralela a la línea de meta).

    Devuelve los dos extremos en píxeles recortados al rectángulo de la imagen,
    o None si la recta no es visible.
    """
    h, w = forma_imagen[:2]
    Hi = inversa(normalizar_signo(H, (w / 2.0, h - 1.0)))
    ys = np.linspace(y_min, y_max, 200)
    pts = np.stack([np.full_like(ys, x_campo), ys], axis=1)
    # Descartar puntos detrás de la cámara (w <= 0)
    ph = np.c_[pts, np.ones(len(pts))] @ Hi.T
    validos = ph[:, 2] > 1e-9
    if validos.sum() < 2:
        return None
    img = ph[validos, :2] / ph[validos, 2:3]
    dentro = (img[:, 0] >= 0) & (img[:, 0] < w) & (img[:, 1] >= 0) & (img[:, 1] < h)
    if dentro.sum() >= 2:
        sel = img[dentro]
        return sel[0], sel[-1]
    # La recta cruza la imagen aunque ningún punto muestreado caiga dentro: recortar
    p1, p2 = img[0], img[-1]
    ok, a, b = cv2.clipLine((0, 0, w, h), tuple(np.int32(np.clip(p1, -1e6, 1e6))),
                            tuple(np.int32(np.clip(p2, -1e6, 1e6))))
    if not ok:
        return None
    return np.array(a, float), np.array(b, float)


def mapa_visibilidad(H, forma_imagen, mascara=None, paso_px=8, celda_m=1.0):
    """Rejilla booleana del campo (celdas de celda_m metros) visible en la imagen.

    Se proyectan al campo los píxeles de la imagen (opcionalmente solo los de la
    máscara de césped). La rejilla tiene forma (ny, nx) y cubre [-52.5,52.5]x[-34,34].
    """
    h, w = forma_imagen[:2]
    H = normalizar_signo(H, (w / 2.0, h - 1.0))
    us, vs = np.meshgrid(np.arange(0, w, paso_px), np.arange(0, h, paso_px))
    pix = np.stack([us.ravel(), vs.ravel()], axis=1).astype(np.float64)
    if mascara is not None:
        pix = pix[mascara[pix[:, 1].astype(int), pix[:, 0].astype(int)] > 0]
    nx = int(np.ceil(campo.LARGO / celda_m))
    ny = int(np.ceil(campo.ANCHO / celda_m))
    vis = np.zeros((ny, nx), bool)
    if len(pix) == 0:
        return vis
    ph = np.c_[pix, np.ones(len(pix))] @ np.asarray(H, float).T
    ok = ph[:, 2] > 1e-9
    pc = ph[ok, :2] / ph[ok, 2:3]
    ix = np.floor((pc[:, 0] + campo.MEDIO_LARGO) / celda_m).astype(int)
    iy = np.floor((pc[:, 1] + campo.MEDIO_ANCHO) / celda_m).astype(int)
    dentro = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    vis[iy[dentro], ix[dentro]] = True
    # Cerrar huecos debidos al muestreo (las celdas lejanas ocupan pocos píxeles)
    vis = cv2.morphologyEx(vis.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    return vis


def cobertura_por_delante(vis, s_desde, direccion, celda_m=1.0):
    """Fracción visible del campo entre s_desde y la línea de meta atacada.

    Si es 1.0, cualquier adversario situado por delante del atacante tendría
    que aparecer en la imagen.
    """
    sig = campo.direccion_a_signo(direccion)
    nx = vis.shape[1]
    xs = (np.arange(nx) + 0.5) * celda_m - campo.MEDIO_LARGO
    s = sig * xs
    cols = s >= s_desde
    if cols.sum() == 0:
        return 1.0
    return float(vis[:, cols].mean())


def pixeles_por_metro(H, punto_img):
    """Escala local aproximada (px/m) alrededor de un punto de la imagen."""
    Hi = inversa(H)
    pc = proyectar(H, [punto_img])[0]
    a = proyectar(Hi, [pc, pc + [1.0, 0.0], pc + [0.0, 1.0]])
    return float(0.5 * (np.linalg.norm(a[1] - a[0]) + np.linalg.norm(a[2] - a[0])))


def refinar_con_intersecciones(pts_imagen, intersecciones, radio_px=15):
    """Ajusta puntos marcados a mano a la intersección de líneas detectada más cercana."""
    pts = np.asarray(pts_imagen, float).copy()
    if intersecciones is None or len(intersecciones) == 0:
        return pts, np.zeros(len(pts), bool)
    inter = np.asarray(intersecciones, float)
    movidos = np.zeros(len(pts), bool)
    for i, p in enumerate(pts):
        d = np.linalg.norm(inter - p, axis=1)
        j = int(np.argmin(d))
        if d[j] <= radio_px:
            pts[i] = inter[j]
            movidos[i] = True
    return pts, movidos
