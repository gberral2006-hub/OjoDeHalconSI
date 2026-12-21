"""Sistema integrado OjoDeHalcón.

Flujo (apartado 4 del diseño):
  imagen y datos de entrada -> preprocesamiento y detección -> extracción de
  características -> clasificador supervisado -> aplicación de reglas y
  valoración borrosa -> resultado visual.

Entrada (diccionario o JSON). Todos los campos salvo la imagen, la dirección de
ataque, el atacante y la calibración son opcionales:
{
  "direccion_ataque": "derecha" | "izquierda",        # portería atacada en el plano del campo
  "homografia": [[...],[...],[...]],                  # imagen -> campo, o bien:
  "correspondencias": [{"imagen": [u, v], "campo": "area_der_sup"}, ...],  # >= 4 puntos
  "refinar_con_lineas": true,                         # ajusta los puntos a cruces de líneas detectados
  "atacante": {"punto": [u, v]} | {"bbox": [x, y, w, h]} | {"indice": i},
  "punto_adelantado": [u, v],                         # parte válida más adelantada, proyectada al césped
  "balon": [u, v],                                    # marcado manual del balón (punto de apoyo)
  "jugadores": [{"bbox": [...], "equipo": "defensor", "rol": "portero"}, ...],  # añadir/corregir
  "descartar": [indices de detecciones erróneas]
}
"""
import time
from pathlib import Path

import numpy as np

from . import aprendizaje, borroso, campo, conocimiento, escena, homografia, percepcion, visualizacion
from .conocimiento import DUDOSO, FUERA, LEGAL, NO_EVALUABLE

RAIZ = Path(__file__).resolve().parent.parent
MODELO_DEFECTO = RAIZ / "modelos" / "clasificador.joblib"


class OjoDeHalcon:
    def __init__(self, ruta_modelo=MODELO_DEFECTO, filtro="bilateral", ecualizar=True):
        self.filtro = filtro
        self.ecualizar = ecualizar
        self.modelo = None
        if ruta_modelo and Path(ruta_modelo).exists():
            self.modelo = aprendizaje.cargar(ruta_modelo)
        self.fuzzy = borroso.EvaluadorFiabilidad()

    # ------------------------------------------------------------ calibración
    def calibrar(self, img, entrada, percep=None):
        if entrada.get("homografia") is not None:
            H = np.asarray(entrada["homografia"], float)
            return H, {"error_medio_m": float(entrada.get("error_calibracion_m", 0.3)), "origen": "dada"}
        corr = entrada.get("correspondencias") or []
        if len(corr) < 4:
            raise ValueError("Se necesita la homografía o al menos 4 correspondencias imagen-campo")
        pi = np.array([c["imagen"] for c in corr], float)
        pc = np.array([campo.PUNTOS_REFERENCIA[c["campo"]] if isinstance(c["campo"], str) else c["campo"]
                       for c in corr], float)
        movidos = np.zeros(len(pi), bool)
        if entrada.get("refinar_con_lineas", True) and percep is not None:
            pi, movidos = homografia.refinar_con_intersecciones(pi, percep["intersecciones"])
        H, info = homografia.estimar(pi, pc, ransac=len(pi) >= 6, umbral_m=1.0)
        # Con exactamente 4 puntos el error de reproyección es 0: se asume un error típico
        if len(pi) <= 4:
            info["error_medio_m"] = max(info["error_medio_m"], 0.35)
        info.update({"origen": "correspondencias", "puntos_ajustados_a_lineas": int(movidos.sum())})
        return H, info

    # --------------------------------------------------------------- escena
    def construir_escena(self, img, entrada, percep=None, H=None, info_cal=None):
        direccion = campo.direccion_a_signo(entrada["direccion_ataque"])
        if percep is None:
            percep = percepcion.percibir(img, H=None, filtro=self.filtro, ecualizar=self.ecualizar)
        if H is None:
            H, info_cal = self.calibrar(img, entrada, percep)
            # Repetir la detección con la homografía: filtro de altura por perspectiva
            # y tamaño/posición esperados del balón
            pre = percep["preprocesada"]
            dets = percepcion.detectar_jugadores(pre, percep["cesped"], percep["campo"], H=H)
            percep["centros_color"] = percepcion.agrupar_equipos(pre, dets, percep["cesped"])
            percep["jugadores"] = dets
            percep["balon"], percep["conf_balon"] = percepcion.detectar_balon(
                pre, percep["cesped"], percep["campo"], H=H, dets=dets)
        dets = list(percep["jugadores"])
        descartar = set(entrada.get("descartar", []))
        dets = [d for i, d in enumerate(dets) if i not in descartar]

        # --- atacante seleccionado
        idx_att = self._localizar_atacante(entrada["atacante"], dets, H)
        att = dets[idx_att]
        if entrada.get("punto_adelantado") is not None:
            att.extra["punto_manual"] = tuple(entrada["punto_adelantado"])

        # --- equipos por color
        centros = percep.get("centros_color")
        if centros is None or len(centros) == 0:
            centros = percepcion.agrupar_equipos(percep["preprocesada"], dets, percep["cesped"])
        for d in dets:   # detecciones añadidas a mano: calcular su color y grupo
            if d.color is None:
                d.color = percepcion.color_camiseta(percep["preprocesada"], d.bbox, percep["cesped"])
                if d.color is not None and len(centros):
                    f = np.array(percepcion._rasgo_color(d.color), np.float32)
                    d.grupo = int(np.argmin(np.linalg.norm(centros - f, axis=1)))
        roles = percepcion.asignar_roles(dets, idx_att, centros) if len(centros) else {}

        jugadores = []
        for i, d in enumerate(dets):
            jugadores.append(escena.Jugador(id=i, bbox=d.bbox, equipo=roles.get(i, "otro"),
                                            confianza=d.confianza, solapamiento=d.solapamiento,
                                            manual=d.manual, punto_manual=d.extra.get("punto_manual")))
        # --- jugadores añadidos o corregidos a mano
        otras = [j.bbox for j in jugadores]
        for k, jm in enumerate(entrada.get("jugadores", [])):
            bbox = tuple(jm["bbox"])
            rep = None
            for j in jugadores:
                if percepcion.iou(j.bbox, bbox) > 0.3 and j.id != idx_att:
                    rep = j
            nuevo = escena.Jugador(id=rep.id if rep else 1000 + k, bbox=bbox,
                                   equipo=jm.get("equipo", "defensor"), rol=jm.get("rol", "jugador"),
                                   confianza=0.95, solapamiento=percepcion.solapamiento_bbox(bbox, otras),
                                   manual=True, punto_manual=jm.get("punto_adelantado"))
            if rep:
                jugadores[jugadores.index(rep)] = nuevo
            else:
                jugadores.append(nuevo)
        self._identificar_portero(jugadores, H, direccion)

        # --- balón
        if entrada.get("balon") is not None:
            balon, conf_b, manual_b = np.array(entrada["balon"], float), 0.95, True
        else:
            balon, conf_b, manual_b = percep["balon"], percep["conf_balon"], False

        vis = homografia.mapa_visibilidad(H, img.shape)
        esc = escena.Escena(forma=img.shape[:2], H=H, direccion=direccion, jugadores=jugadores,
                            id_atacante=idx_att, balon_img=balon, conf_balon=conf_b, balon_manual=manual_b,
                            error_calibracion_m=info_cal.get("error_medio_m", 0.5),
                            calidad=percep["calidad"], visibilidad=vis,
                            extra={"calibracion": info_cal})
        return esc, percep

    def _localizar_atacante(self, sel, dets, H):
        if "indice" in sel:
            return int(sel["indice"])
        if "bbox" in sel:
            bbox = tuple(sel["bbox"])
            mejores = [(percepcion.iou(d.bbox, bbox), i) for i, d in enumerate(dets)]
            if mejores and max(mejores)[0] > 0.3:
                i = max(mejores)[1]
                dets[i].bbox, dets[i].manual = bbox, True
                dets[i].color, dets[i].grupo = None, -1    # recalcular el color con la caja corregida
                dets[i].confianza = max(dets[i].confianza, 0.9)
                return i
            dets.append(percepcion.Deteccion(bbox, confianza=0.95, manual=True,
                                             solapamiento=percepcion.solapamiento_bbox(bbox, [d.bbox for d in dets])))
            return len(dets) - 1
        p = np.array(sel["punto"], float)
        for i, d in enumerate(dets):
            x, y, w, h = d.bbox
            if x - 5 <= p[0] <= x + w + 5 and y - 5 <= p[1] <= y + h + 5:
                return i
        # Sin detección: caja aproximada a partir de la escala (1.8 m de alto)
        ppm = homografia.pixeles_por_metro(H, p) if H is not None else 50
        h, w = 1.8 * ppm, 0.7 * ppm
        bbox = (int(p[0] - w / 2), int(p[1] - h), int(w), int(h))
        dets.append(percepcion.Deteccion(bbox, confianza=0.6, manual=True))
        return len(dets) - 1

    @staticmethod
    def _identificar_portero(jugadores, H, direccion):
        """Un jugador de color minoritario dentro del área defendida se toma como portero."""
        for j in jugadores:
            if j.equipo != "otro" or j.manual:
                continue
            x, y, w, h = j.bbox
            pc = homografia.proyectar(H, [[x + w / 2, y + h]])[0]
            s = campo.a_eje_ataque(pc[0], direccion)
            if s > campo.MEDIO_LARGO - campo.AREA_GRANDE_FONDO and abs(pc[1]) < campo.AREA_GRANDE_MEDIO_ANCHO:
                j.equipo, j.rol = "defensor", "portero"
                j.confianza *= 0.8

    # -------------------------------------------------------------- decisión
    def decidir(self, esc):
        h = escena.hechos(esc)
        mt, traza = conocimiento.inferir(h)
        pos = mt["posicion"]
        ent = borroso.entradas_desde_hechos(mt)
        if pos == NO_EVALUABLE:
            fiab = 0.0
        else:
            fiab, _ = self.fuzzy.evaluar(**ent)
        etiqueta = self.fuzzy.etiqueta(fiab)

        clasif = None
        if self.modelo is not None:
            x = escena.vector_caracteristicas(h)
            cols = self.modelo["columnas"]
            idx = [escena.CARACTERISTICAS.index(c) for c in cols]
            m = self.modelo["modelo"]
            xx = x[idx].reshape(1, -1)
            pred = m.predict(xx)[0]
            prob = float(np.max(m.predict_proba(xx))) if hasattr(m, "predict_proba") else 1.0
            clasif = {"modelo": self.modelo["tipo"].upper(), "prediccion": str(pred), "probabilidad": prob}

        explicacion = [t for _, t in traza]
        if pos == NO_EVALUABLE:
            decision = NO_EVALUABLE
        elif etiqueta == "baja":
            decision = DUDOSO
            explicacion.append(f"Fiabilidad baja ({fiab:.0f}/100): la medición no permite decidir con seguridad.")
        elif etiqueta == "media" and clasif and clasif["prediccion"] != pos:
            decision = DUDOSO
            explicacion.append(f"Fiabilidad media ({fiab:.0f}/100) y el clasificador no coincide con la "
                               f"geometría ({clasif['prediccion']}) -> se declara dudosa.")
        else:
            decision = pos
            if clasif and clasif["prediccion"] != pos:
                explicacion.append(f"El clasificador propone '{clasif['prediccion']}', pero la fiabilidad "
                                   f"es alta y prevalece la regla geométrica.")
        return {
            "decision": decision,
            "posicion_reglamentaria": pos,
            "fiabilidad": fiab,
            "fiabilidad_etiqueta": etiqueta,
            "entradas_borrosas": ent,
            "clasificador": clasif,
            "hechos": {k: (v if not isinstance(v, np.generic) else v.item()) for k, v in mt.items()},
            "explicacion": explicacion,
        }, mt

    # -------------------------------------------------------------- principal
    def analizar(self, imagen, entrada, anotar=True):
        t0 = time.perf_counter()
        img = percepcion.cargar_imagen(imagen) if isinstance(imagen, (str, Path)) else imagen
        esc, percep = self.construir_escena(img, entrada)
        t1 = time.perf_counter()
        res, mt = self.decidir(esc)
        res["tiempo_s"] = {"percepcion": t1 - t0, "decision": time.perf_counter() - t1}
        res["calibracion"] = esc.extra["calibracion"]
        res["n_jugadores"] = len(esc.jugadores)
        if anotar:
            res["imagen_anotada"] = visualizacion.anotar(img, esc, mt, res)
        res["tiempo_s"]["total"] = time.perf_counter() - t0
        res["escena"] = esc
        res["percepcion"] = percep
        return res
