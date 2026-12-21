"""Evaluación del sistema integrado sobre el conjunto de PRUEBA (partidos no vistos).

Para cada imagen de prueba se ejecuta la cadena completa (percepción -> hechos ->
clasificador -> reglas + lógica borrosa) en modo semiautomático y se compara la
decisión final con la etiqueta de referencia. Además:
  - se comparan "solo reglas", "solo clasificador" y el sistema completo;
  - se mide el tiempo de procesamiento por imagen;
  - experimento de lógica borrosa: fiabilidad en imágenes claras, ajustadas,
    borrosas, de baja resolución, con ruido y con oclusión.

Uso:  python scripts/evaluar_sistema.py [--max-imagenes 400 --robustez 120]
"""
import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from ojodehalcon import aprendizaje, datos, percepcion  # noqa: E402
from ojodehalcon.conocimiento import CLASES, DUDOSO  # noqa: E402
from ojodehalcon.dataset import copiar_percepcion, entrada_semiautomatica  # noqa: E402
from ojodehalcon.sistema import OjoDeHalcon  # noqa: E402

DECISIONES = CLASES + [DUDOSO]


def degradar(img, tipo, rng):
    if tipo == "original":
        return img
    if tipo == "borrosa":
        return cv2.GaussianBlur(img, (0, 0), 4)
    if tipo == "baja_resolucion":
        h, w = img.shape[:2]
        peq = cv2.resize(img, (w // 5, h // 5), interpolation=cv2.INTER_AREA)
        return cv2.resize(peq, (w, h), interpolation=cv2.INTER_LINEAR)
    if tipo == "ruido":
        return np.clip(img.astype(np.float32) + rng.normal(0, 25, img.shape), 0, 255).astype(np.uint8)
    raise ValueError(tipo)


def analizar_imagen(sis, img, anot, evaluaciones):
    """Analiza todos los atacantes anotados de una imagen reutilizando la percepción."""
    H = np.array(anot["homografia"])
    info = {"error_medio_m": anot["error_calibracion_m"], "origen": "referencia"}
    t0 = time.perf_counter()
    percep = percepcion.percibir(img, H=H)
    t_percep = time.perf_counter() - t0
    por_id = {j["track_id"]: j for j in anot["jugadores"]}
    bal = anot["balon"]["imagen"] if anot.get("balon") else None
    salida = []
    for ev in evaluaciones:
        att = por_id[ev["atacante_track_id"]]
        entrada, _ = entrada_semiautomatica(H, info["error_medio_m"], att["bbox"], ev["direccion_ataque"],
                                            bal, percep["balon"])
        t1 = time.perf_counter()
        try:
            esc, _ = sis.construir_escena(img, entrada, percep=copiar_percepcion(percep), H=H, info_cal=info)
            res, mt = sis.decidir(esc)
        except Exception as e:  # noqa: BLE001
            print("  error:", anot["imagen"], e)
            continue
        res["tiempo_s"] = t_percep + time.perf_counter() - t1
        salida.append((ev, res, mt, esc))
    return salida, t_percep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(RAIZ / "dataset"))
    ap.add_argument("--resultados", default=str(RAIZ / "resultados"))
    ap.add_argument("--max-imagenes", type=int, default=0)
    ap.add_argument("--robustez", type=int, default=120, help="imágenes para el experimento borroso")
    ap.add_argument("--ejemplos", type=int, default=12)
    a = ap.parse_args()
    ds, res_dir = Path(a.dataset), Path(a.resultados)
    particion = json.load(open(res_dir / "particion.json", encoding="utf-8"))
    partidos_prueba = set(particion["prueba"])
    anots = []
    for f in sorted((ds / "anotaciones").glob("*.json")):
        an = json.load(open(f, encoding="utf-8"))
        if str(an["partido"]) in partidos_prueba:
            anots.append(an)
    rng = np.random.default_rng(0)
    if a.max_imagenes and len(anots) > a.max_imagenes:
        anots = [anots[i] for i in sorted(rng.choice(len(anots), a.max_imagenes, replace=False))]
    print(f"{len(anots)} imágenes de prueba")

    sis = OjoDeHalcon()
    sin_modelo = sis.modelo is None
    reales, finales, reglas, clasif, fiabs, tiempos, margenes, origenes = [], [], [], [], [], [], [], []
    ejemplos_dir = res_dir / "ejemplos"
    ejemplos_dir.mkdir(parents=True, exist_ok=True)
    guardados = Counter()
    t_ini = time.time()
    for i, an in enumerate(anots, 1):
        img = percepcion.cargar_imagen(ds / an["imagen"])
        salida, t_p = analizar_imagen(sis, img, an, an["evaluaciones"])
        tiempos.append(t_p)
        for ev, res, mt, esc in salida:
            reales.append(ev["etiqueta"])
            finales.append(res["decision"])
            reglas.append(res["posicion_reglamentaria"])
            clasif.append(res["clasificador"]["prediccion"] if res["clasificador"] else res["posicion_reglamentaria"])
            fiabs.append(res["fiabilidad"])
            margenes.append(ev["margen"])
            origenes.append(an.get("origen", "muestreo"))
            clave = (ev["etiqueta"], res["decision"])
            if guardados[clave] < 2 and sum(guardados.values()) < a.ejemplos * 2:
                guardados[clave] += 1
                from ojodehalcon import visualizacion
                anot_img = visualizacion.anotar(img, esc, mt, res)
                nombre = f"{Path(an['imagen']).stem}_t{ev['atacante_track_id']}_real-{ev['etiqueta']}_sis-{res['decision']}.jpg"
                percepcion.guardar_imagen(ejemplos_dir / nombre, cv2.resize(anot_img, None, fx=0.6, fy=0.6))
        if i % 25 == 0:
            print(f"  [{i}/{len(anots)}] {time.time() - t_ini:.0f}s")

    reales, finales, reglas, clasif = map(np.array, (reales, finales, reglas, clasif))
    decididas = finales != DUDOSO
    mat = [[int(np.sum((reales == r) & (finales == d))) for d in DECISIONES] for r in CLASES]
    resultado = {
        "n_ejemplos": int(len(reales)), "n_imagenes": len(anots),
        "distribucion_real": dict(Counter(reales.tolist())),
        "sistema": {
            "accuracy_global": float(np.mean(finales == reales)),
            "accuracy_decididas": float(np.mean(finales[decididas] == reales[decididas])) if decididas.any() else None,
            "porcentaje_dudoso": float(100 * np.mean(~decididas)),
            "porcentaje_no_evaluable": float(100 * np.mean(finales == "no_evaluable")),
            "metricas_decididas": aprendizaje.metricas(reales[decididas], finales[decididas]),
            "matriz_confusion_4": {"filas_real": CLASES, "columnas_decision": DECISIONES, "valores": mat},
        },
        "solo_reglas": aprendizaje.metricas(reales, reglas),
        "solo_clasificador": None if sin_modelo else aprendizaje.metricas(reales, clasif),
        "tiempo_percepcion_s": {"media": float(np.mean(tiempos)), "mediana": float(np.median(tiempos)),
                                "max": float(np.max(tiempos))},
        "fiabilidad_media_por_clase_real": {c: float(np.mean(np.array(fiabs)[reales == c])) for c in CLASES
                                            if np.any(reales == c)},
    }
    org = np.array(origenes)
    resultado["por_origen"] = {}
    for o in np.unique(org):
        k = org == o
        dk = k & decididas
        resultado["por_origen"][o] = {
            "n": int(k.sum()), "distribucion_real": dict(Counter(reales[k].tolist())),
            "accuracy_global": float(np.mean(finales[k] == reales[k])),
            "accuracy_decididas": float(np.mean(finales[dk] == reales[dk])) if dk.any() else None,
            "porcentaje_dudoso": float(100 * np.mean(finales[k] == DUDOSO)),
            "metricas_reglas": aprendizaje.metricas(reales[k], reglas[k]),
            "metricas_decididas": aprendizaje.metricas(reales[dk], finales[dk]) if dk.any() else None,
        }
    # Fiabilidad según lo ajustada que es la jugada (margen de referencia)
    m = np.array([abs(x) if x is not None else np.nan for x in margenes])
    bins = {"<0.3 m": m < 0.3, "0.3-1 m": (m >= 0.3) & (m < 1), "1-3 m": (m >= 1) & (m < 3), ">=3 m": m >= 3}
    resultado["por_margen"] = {k: {"n": int(v.sum()), "fiabilidad_media": float(np.mean(np.array(fiabs)[v])) if v.any() else None,
                                   "porcentaje_dudoso": float(100 * np.mean(finales[v] == DUDOSO)) if v.any() else None,
                                   "accuracy_decididas": float(np.mean((finales == reales)[v & decididas])) if (v & decididas).any() else None}
                               for k, v in bins.items()}
    print(json.dumps({k: resultado["sistema"][k] for k in ("accuracy_global", "accuracy_decididas",
                                                          "porcentaje_dudoso", "porcentaje_no_evaluable")}, indent=1))
    print("solo reglas acc:", resultado["solo_reglas"]["accuracy"],
          "| solo clasificador acc:", None if sin_modelo else resultado["solo_clasificador"]["accuracy"])

    # --------------------------------------------- experimento de robustez (borroso)
    if a.robustez:
        sub = [anots[i] for i in sorted(rng.choice(len(anots), min(a.robustez, len(anots)), replace=False))]
        robust = defaultdict(lambda: {"fiabilidad": [], "decision": [], "real": [], "calidad": [], "solap": []})
        for an in sub:
            img0 = percepcion.cargar_imagen(ds / an["imagen"])
            evs = [ev for ev in an["evaluaciones"] if ev["etiqueta"] != "no_evaluable"]
            if not evs:
                continue
            for tipo in ("original", "borrosa", "baja_resolucion", "ruido"):
                img = degradar(img0, tipo, rng)
                salida, _ = analizar_imagen(sis, img, an, evs)
                for ev, res, mt, esc in salida:
                    r = robust[tipo]
                    r["fiabilidad"].append(res["fiabilidad"])
                    r["decision"].append(res["decision"])
                    r["real"].append(ev["etiqueta"])
                    r["calidad"].append(mt.get("calidad"))
                    r["solap"].append(mt.get("solap_atacante"))
                    # Subgrupos de la imagen original
                    if tipo == "original":
                        if ev["margen"] is not None and abs(ev["margen"]) < 0.5:
                            g = robust["ajustada (<0.5 m)"]
                        elif mt.get("solap_atacante", 0) >= 0.5:
                            g = robust["ocluida (solapamiento)"]
                        else:
                            g = robust["clara"]
                        g["fiabilidad"].append(res["fiabilidad"])
                        g["decision"].append(res["decision"])
                        g["real"].append(ev["etiqueta"])
                        g["calidad"].append(mt.get("calidad"))
                        g["solap"].append(mt.get("solap_atacante"))
        resultado["robustez"] = {}
        for tipo, r in robust.items():
            dec, real = np.array(r["decision"]), np.array(r["real"])
            resultado["robustez"][tipo] = {
                "n": len(dec), "fiabilidad_media": float(np.mean(r["fiabilidad"])),
                "calidad_media": float(np.mean(r["calidad"])),
                "porcentaje_dudoso": float(100 * np.mean(dec == DUDOSO)),
                "accuracy_decididas": float(np.mean(dec[dec != DUDOSO] == real[dec != DUDOSO])) if np.any(dec != DUDOSO) else None,
                "distribucion": dict(Counter(dec.tolist())),
            }
            print(f"  robustez {tipo:24s} fiab={resultado['robustez'][tipo]['fiabilidad_media']:.1f} "
                  f"dudoso={resultado['robustez'][tipo]['porcentaje_dudoso']:.1f}% n={len(dec)}")
    datos.guardar_json(res_dir / "sistema_prueba.json", resultado)


if __name__ == "__main__":
    main()
