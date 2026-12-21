"""Construcción del dataset a partir de SoccerNet Game State Reconstruction (GSR).

SoccerNet-GSR proporciona, para cada fotograma de clips de 30 s de partidos
reales, las cajas de jugadores, porteros, árbitros y balón, el equipo de cada
jugador (left/right) y su posición sobre el campo en metros. NO incluye
etiquetas de fuera de juego: se generan aquí anotaciones específicas del
proyecto aplicando la Regla 11 (la misma base de conocimiento del sistema) a
las posiciones de referencia, y se registra todo en un JSON propio por imagen.

Para cada ejemplo (fotograma, atacante) se calculan además las características
que obtiene el sistema con su percepción automática (modo semiautomático: el
usuario indica el atacante y, si el detector falla, marca el balón).
"""
import json
import zipfile

import cv2
import numpy as np

from . import campo, conocimiento, escena, homografia, percepcion
from .sistema import OjoDeHalcon

ROLES_JUGADOR = ("player", "goalkeeper")


# ------------------------------------------------------------------- lectura

def secuencias(zf):
    return sorted({n.split("/")[0] for n in zf.namelist() if n.endswith("Labels-GameState.json")})


def cargar_etiquetas(zf, seq):
    return json.loads(zf.read(f"{seq}/Labels-GameState.json"))


def leer_imagen(zf, seq, nombre):
    datos = zf.read(f"{seq}/img1/{nombre}")
    return cv2.imdecode(np.frombuffer(datos, np.uint8), cv2.IMREAD_COLOR), datos


def objetos_por_imagen(etq):
    por = {}
    for a in etq["annotations"]:
        if a.get("supercategory") == "object":
            por.setdefault(a["image_id"], []).append(a)
    return por


def _pies_img(a):
    b = a["bbox_image"]
    return [[b["x"], b["y"] + b["h"]], [b["x_center"], b["y"] + b["h"]], [b["x"] + b["w"], b["y"] + b["h"]]]


def _pitch(a):
    """Posición sobre el campo del fotograma. Se usa 'bbox_pitch_raw' (proyección
    directa con la calibración de ese fotograma, coherente con la imagen) en lugar
    de 'bbox_pitch', que está suavizada temporalmente con el seguimiento."""
    return a.get("bbox_pitch_raw") or a.get("bbox_pitch")


def _pies_campo(a):
    q = _pitch(a)
    return [[q["x_bottom_left"], q["y_bottom_left"]], [q["x_bottom_middle"], q["y_bottom_middle"]],
            [q["x_bottom_right"], q["y_bottom_right"]]]


def homografia_referencia(objs):
    """Homografía imagen->campo ajustada a las anotaciones del fotograma."""
    pi, pc = [], []
    for a in objs:
        if _pitch(a) and a.get("bbox_image"):
            pi += _pies_img(a)
            pc += _pies_campo(a)
    if len(pi) < 12:          # al menos 4 personas
        return None, None
    try:
        return homografia.estimar(pi, pc, ransac=True, umbral_m=0.5)
    except ValueError:
        return None, None


def direccion_equipos(etq, por_img):
    """Sentido de ataque de cada equipo en el clip.

    Por convención el equipo 'left' defiende la portería izquierda (x<0) y ataca
    hacia x>0. Se comprueba con la posición mediana de los porteros.
    """
    xs = {"left": [], "right": []}
    for objs in por_img.values():
        for a in objs:
            at = a["attributes"]
            if at.get("role") == "goalkeeper" and at.get("team") in xs and _pitch(a):
                xs[at["team"]].append(_pitch(a)["x_bottom_middle"])
    signo = 1
    if xs["left"] and np.median(xs["left"]) > 20:
        signo = -1
    elif xs["right"] and np.median(xs["right"]) < -20:
        signo = -1
    return {"left": signo, "right": -signo}, {k: (float(np.median(v)) if v else None) for k, v in xs.items()}


# ---------------------------------------------------------- etiqueta de referencia

def s_objeto(a, direccion):
    return float(max(campo.a_eje_ataque(np.array(_pies_campo(a))[:, 0], direccion)))


def hechos_referencia(att, objs, direccion, vis, equipo):
    """Hechos geométricos con las posiciones anotadas (verdad de referencia)."""
    s_att = s_objeto(att, direccion)
    defs = [a for a in objs if a["attributes"].get("role") in ROLES_JUGADOR
            and a["attributes"].get("team") not in (None, equipo) and _pitch(a)]
    s_defs = sorted((s_objeto(a, direccion) for a in defs), reverse=True)
    bal = [a for a in objs if a["attributes"].get("role") == "ball" and _pitch(a)]
    s_bal = (float(campo.a_eje_ataque(_pitch(bal[0])["x_bottom_middle"], direccion)) if bal else None)
    h = {
        "s_atacante": s_att,
        "s_balon": s_bal,
        "n_def_visibles": len(s_defs),
        "n_def_delante": int(sum(s >= s_att for s in s_defs)),
        "s_penultimo": s_defs[1] if len(s_defs) >= 2 else None,
        "cobertura_delante": homografia.cobertura_por_delante(vis, s_att, direccion),
    }
    if h["s_penultimo"] is not None and s_bal is not None:
        h["margen"] = s_att - max(s_bal, h["s_penultimo"])
    elif s_bal is not None:
        h["margen"] = s_att - s_bal
    else:
        h["margen"] = None
    return h


def etiqueta_referencia(h):
    mt, traza = conocimiento.inferir(h)
    return mt["posicion"], traza


# ------------------------------------------------------------- procesamiento

def seleccionar_atacantes(cands, direccion, rng, max_por_equipo=3, p_campo_propio=0.15):
    """Elige atacantes a evaluar: los más adelantados en campo contrario y,
    ocasionalmente, alguno en su propio campo (casos legales triviales)."""
    con_s = [(s_objeto(a, direccion), a) for a in cands]
    contrario = sorted([t for t in con_s if t[0] > 0], key=lambda t: -t[0])
    propio = [t for t in con_s if t[0] <= 0]
    elegidos = contrario[:1]
    resto = contrario[1:]
    rng.shuffle(resto)
    elegidos += resto[: max_por_equipo - 1]
    if propio and rng.random() < p_campo_propio:
        elegidos.append(propio[rng.integers(len(propio))])
    return [a for _, a in elegidos]


def evaluar_percepcion(percep, objs, H, forma):
    """Métricas de percepción de un fotograma frente a la anotación."""
    gt = [a for a in objs if a["attributes"].get("role") in ("player", "goalkeeper", "referee")]
    gt_boxes = [(a["bbox_image"]["x"], a["bbox_image"]["y"], a["bbox_image"]["w"], a["bbox_image"]["h"])
                for a in gt]
    dets = percep["jugadores"]
    usados, tp50, tp30, errores = set(), 0, 0, []
    for gi, gb in enumerate(gt_boxes):
        mejor, mj = 0.0, -1
        for j, d in enumerate(dets):
            if j in usados:
                continue
            v = percepcion.iou(gb, d.bbox)
            if v > mejor:
                mejor, mj = v, j
        if mejor >= 0.3:
            usados.add(mj)
            tp30 += 1
            tp50 += mejor >= 0.5
            if _pitch(gt[gi]):
                p_det = homografia.proyectar(H, [dets[mj].pie])[0]
                q = _pitch(gt[gi])
                errores.append(float(np.hypot(p_det[0] - q["x_bottom_middle"], p_det[1] - q["y_bottom_middle"])))
    bal = [a for a in objs if a["attributes"].get("role") == "ball"]
    err_bal = None
    if bal and percep["balon"] is not None and _pitch(bal[0]):
        pb = homografia.proyectar(H, [percep["balon"]])[0]
        q = _pitch(bal[0])
        err_bal = float(np.hypot(pb[0] - q["x_bottom_middle"], pb[1] - q["y_bottom_middle"]))
    # Pureza de los grupos de color frente a los equipos anotados
    pureza = None
    pares = []
    for gi, gb in enumerate(gt_boxes):
        t = gt[gi]["attributes"].get("team")
        if t is None:
            continue
        for d in dets:
            if d.grupo >= 0 and percepcion.iou(gb, d.bbox) >= 0.3:
                pares.append((t, d.grupo))
                break
    if pares:
        tot = 0
        for g in {p[1] for p in pares}:
            eq = [p[0] for p in pares if p[1] == g]
            tot += max(eq.count("left"), eq.count("right"))
        pureza = tot / len(pares)
    return {
        "n_gt": len(gt), "n_det": len(dets),
        "recall30": tp30 / max(len(gt), 1), "recall50": tp50 / max(len(gt), 1),
        "precision30": tp30 / max(len(dets), 1),
        "error_pies_m": float(np.median(errores)) if errores else None,
        "balon_gt": bool(bal), "balon_det": percep["balon"] is not None,
        "error_balon_m": err_bal, "pureza_equipos": pureza,
    }


def _es_ajustada(etiqueta, h):
    """Fuera de juego, o posición legal en campo contrario a menos de 1 m de la referencia."""
    if etiqueta == "fuera_de_juego":
        return True
    return (etiqueta == "legal" and h["s_atacante"] > 0 and h["margen"] is not None
            and -1.0 <= h["margen"] <= 0.0)


def procesar_secuencia(ruta_zip, seq, salida, paso=25, max_por_equipo=3, semilla=0, guardar_imagenes=True,
                       mineria=False, paso_base=25):
    """Genera los ejemplos de un clip. Devuelve (filas_muestras, filas_percepcion).

    mineria=False: muestreo regular (un fotograma de cada `paso`) y hasta
        `max_por_equipo` atacantes por equipo.
    mineria=True: minería de casos poco frecuentes. Se recorren los fotogramas con
        `paso` (p. ej. 5), saltando los del muestreo regular, y solo se conservan los
        atacantes en fuera de juego o en posición legal ajustada (< 1 m). La
        etiqueta se calcula antes de ejecutar la percepción, que solo se aplica a
        los fotogramas seleccionados.
    """
    from pathlib import Path
    salida = Path(salida)
    rng = np.random.default_rng(abs(hash((seq, semilla))) % (2 ** 32))
    sis = OjoDeHalcon(ruta_modelo=None)
    filas, filas_p = [], []
    with zipfile.ZipFile(ruta_zip) as zf:
        etq = cargar_etiquetas(zf, seq)
        info = etq["info"]
        por_img = objetos_por_imagen(etq)
        dirs, gk = direccion_equipos(etq, por_img)
        imagenes = [im for im in etq["images"] if im.get("is_labeled", True) and im.get("has_labeled_person", True)]
        imagenes = sorted(imagenes, key=lambda im: im["file_name"])
        imagenes = [im for k, im in enumerate(imagenes) if k % paso == 0 and not (mineria and k % paso_base == 0)]
        for im in imagenes:
            objs = por_img.get(im["image_id"], [])
            H, info_h = homografia_referencia(objs)
            if H is None or info_h["error_medio_m"] > 1.0:
                continue
            forma = (int(im.get("height", 1080)), int(im.get("width", 1920)), 3)
            vis = homografia.mapa_visibilidad(H, forma)
            # Selección de atacantes y etiqueta de referencia (no requiere la imagen)
            seleccion = []
            for equipo in ("left", "right"):
                d = dirs[equipo]
                cands = [a for a in objs if a["attributes"].get("role") == "player"
                         and a["attributes"].get("team") == equipo and _pitch(a)]
                elegidos = cands if mineria else seleccionar_atacantes(cands, d, rng, max_por_equipo)
                for att in elegidos:
                    h_ref = hechos_referencia(att, objs, d, vis, equipo)
                    etiqueta, traza = etiqueta_referencia(h_ref)
                    if mineria and not _es_ajustada(etiqueta, h_ref):
                        continue
                    seleccion.append((equipo, d, att, h_ref, etiqueta, traza))
            if mineria:
                fuera = [t for t in seleccion if t[4] == "fuera_de_juego"]
                ajust = [t for t in seleccion if t[4] != "fuera_de_juego"]
                rng.shuffle(ajust)
                seleccion = fuera + ajust[:2]
            if not seleccion:
                continue
            img, bytes_img = leer_imagen(zf, seq, im["file_name"])
            forma = img.shape
            percep = percepcion.percibir(img, H=H)
            ev = evaluar_percepcion(percep, objs, H, forma)
            id_img = f"{seq}_{im['file_name'][:-4]}"
            ev.update({"id_imagen": id_img, "secuencia": seq, "partido": info.get("game_id"),
                       "origen": "mineria" if mineria else "muestreo",
                       "error_calibracion_m": info_h["error_medio_m"],
                       **{f"calidad_{k}": v for k, v in percep["calidad"].items()}})
            filas_p.append(ev)

            bal = [a for a in objs if a["attributes"].get("role") == "ball" and _pitch(a)]
            anotacion = {
                "imagen": f"imagenes/{id_img}.jpg", "partido": info.get("game_id"), "secuencia": seq,
                "fotograma": im["file_name"], "accion_clip": info.get("action_class"),
                "split_original": Path(ruta_zip).stem, "origen": "mineria" if mineria else "muestreo",
                "direccion_ataque": {k: ("derecha" if v > 0 else "izquierda") for k, v in dirs.items()},
                "homografia": H.tolist(), "error_calibracion_m": info_h["error_medio_m"],
                "balon": ({"imagen": [bal[0]["bbox_image"]["x_center"],
                                      bal[0]["bbox_image"]["y"] + bal[0]["bbox_image"]["h"]],
                           "campo": [_pitch(bal[0])["x_bottom_middle"],
                                     _pitch(bal[0])["y_bottom_middle"]]} if bal else None),
                "jugadores": [{"track_id": a["track_id"], "rol": a["attributes"].get("role"),
                               "equipo": a["attributes"].get("team"),
                               "bbox": [a["bbox_image"][k] for k in ("x", "y", "w", "h")],
                               "campo": (_pies_campo(a)[1] if _pitch(a) else None)}
                              for a in objs if a["attributes"].get("role") in ("player", "goalkeeper", "referee")],
                "evaluaciones": [],
            }
            for equipo, d, att, h_ref, etiqueta, traza in seleccion:
                fila = _caracteristicas_sistema(sis, img, percep, H, info_h, att, d, bal)
                if fila is None:
                    continue
                fila.update({
                    "origen": "mineria" if mineria else "muestreo",
                    "id_imagen": id_img, "secuencia": seq, "partido": info.get("game_id"),
                    "accion_clip": info.get("action_class"), "split_original": Path(ruta_zip).stem,
                    "track_id": att["track_id"], "equipo": equipo, "direccion": d,
                    "etiqueta": etiqueta,
                    "ref_s_atacante": h_ref["s_atacante"], "ref_s_penultimo": h_ref["s_penultimo"],
                    "ref_s_balon": h_ref["s_balon"], "ref_margen": h_ref["margen"],
                    "ref_n_def_delante": h_ref["n_def_delante"], "ref_cobertura": h_ref["cobertura_delante"],
                })
                filas.append(fila)
                anotacion["evaluaciones"].append({
                    "atacante_track_id": att["track_id"], "equipo_atacante": equipo,
                    "direccion_ataque": "derecha" if d > 0 else "izquierda",
                    "s_atacante": h_ref["s_atacante"], "s_penultimo": h_ref["s_penultimo"],
                    "s_balon": h_ref["s_balon"], "margen": h_ref["margen"],
                    "etiqueta": etiqueta, "justificacion": [t for _, t in traza],
                })
            if anotacion["evaluaciones"]:
                (salida / "anotaciones").mkdir(parents=True, exist_ok=True)
                with open(salida / "anotaciones" / f"{id_img}.json", "w", encoding="utf-8") as f:
                    json.dump(anotacion, f, ensure_ascii=False, indent=1)
                if guardar_imagenes:
                    (salida / "imagenes").mkdir(parents=True, exist_ok=True)
                    (salida / "imagenes" / f"{id_img}.jpg").write_bytes(bytes_img)
    return filas, filas_p


def entrada_semiautomatica(H, error_cal, bbox_atacante, direccion, balon_img_ref, balon_detectado):
    """Entrada del sistema tal y como la daría un usuario en modo semiautomático.

    El usuario indica el atacante (su caja) y la calibración. El balón lo pone el
    detector; si este falla (a más de 1.5 m del balón real) el usuario lo marca.
    Devuelve (entrada, balon_manual).
    """
    entrada = {"direccion_ataque": direccion, "homografia": np.asarray(H).tolist(),
               "error_calibracion_m": error_cal, "atacante": {"bbox": list(bbox_atacante)}}
    if balon_img_ref is None:
        return entrada, False
    p_ref = np.asarray(balon_img_ref, float)
    if balon_detectado is not None:
        d = np.linalg.norm(homografia.proyectar(H, [balon_detectado])[0] - homografia.proyectar(H, [p_ref])[0])
        if d < 1.5:
            return entrada, False
    entrada["balon"] = p_ref.tolist()
    return entrada, True


def copiar_percepcion(percep):
    """Copia superficial de la percepción con detecciones independientes (se modifican al construir la escena)."""
    copia = dict(percep)
    copia["jugadores"] = [percepcion.Deteccion(d.bbox, d.confianza, d.color, d.grupo, d.solapamiento,
                                               d.manual, dict(d.extra)) for d in percep["jugadores"]]
    return copia


def _caracteristicas_sistema(sis, img, percep, H, info_h, att, direccion, bal_gt):
    """Ejecuta el sistema (percepción + hechos) como lo haría un usuario."""
    b = att["bbox_image"]
    bb = (b["x"], b["y"], b["w"], b["h"])
    p_bal = ([bal_gt[0]["bbox_image"]["x_center"], bal_gt[0]["bbox_image"]["y"] + bal_gt[0]["bbox_image"]["h"]]
             if bal_gt else None)
    entrada, balon_manual = entrada_semiautomatica(H, info_h["error_medio_m"], bb, direccion, p_bal, percep["balon"])
    detectado = any(percepcion.iou(bb, d.bbox) > 0.3 for d in percep["jugadores"])
    try:
        esc, _ = sis.construir_escena(img, entrada, percep=copiar_percepcion(percep), H=H, info_cal=info_h)
        h = escena.hechos(esc)
    except Exception:  # noqa: BLE001  (escena degenerada: se descarta el ejemplo)
        return None
    mt, _ = conocimiento.inferir(h)
    v = escena.vector_caracteristicas(h)
    fila = {k: float(x) for k, x in zip(escena.CARACTERISTICAS, v)}
    fila.update({"balon_manual": balon_manual, "regla_sistema": mt["posicion"],
                 "sis_margen": h["margen"], "sis_s_penultimo": h["s_penultimo"], "sis_s_balon": h["s_balon"],
                 "atacante_detectado": detectado})
    return fila
