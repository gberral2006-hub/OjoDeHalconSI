"""Analiza una imagen con OjoDeHalcón.

Ejemplos:
  # Con una entrada JSON ya preparada (ver ojodehalcon/sistema.py para el formato)
  python scripts/analizar.py imagen.jpg --entrada entrada.json --salida resultado.jpg

  # Marcando a mano los puntos del campo, el atacante, etc.
  python scripts/analizar.py imagen.jpg --marcar --salida resultado.jpg

  # Imagen del dataset: usa su anotación (calibración, atacante y balón de referencia)
  python scripts/analizar.py dataset/imagenes/SNGS-117_000001.jpg --anotacion 0
"""
import argparse
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from ojodehalcon import percepcion  # noqa: E402
from ojodehalcon.sistema import OjoDeHalcon  # noqa: E402
from ojodehalcon.visualizacion import TEXTO_DECISION  # noqa: E402


def entrada_desde_anotacion(ruta_img, indice):
    ruta_anot = RAIZ / "dataset" / "anotaciones" / (Path(ruta_img).stem + ".json")
    an = json.load(open(ruta_anot, encoding="utf-8"))
    ev = an["evaluaciones"][indice]
    att = {j["track_id"]: j for j in an["jugadores"]}[ev["atacante_track_id"]]
    entrada = {"direccion_ataque": ev["direccion_ataque"], "homografia": an["homografia"],
               "error_calibracion_m": an["error_calibracion_m"], "atacante": {"bbox": att["bbox"]}}
    if an.get("balon"):
        entrada["balon"] = an["balon"]["imagen"]
    print(f"Etiqueta de referencia de la anotación: {ev['etiqueta']}")
    return entrada


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("imagen")
    ap.add_argument("--entrada", help="JSON con la entrada del sistema")
    ap.add_argument("--marcar", action="store_true", help="marcado manual interactivo")
    ap.add_argument("--anotacion", type=int, help="usar la evaluación N de la anotación del dataset")
    ap.add_argument("--salida", help="ruta de la imagen anotada")
    ap.add_argument("--modelo", default=str(RAIZ / "modelos" / "clasificador.joblib"))
    a = ap.parse_args()

    if a.marcar:
        from ojodehalcon.marcado import marcar
        entrada = marcar(a.imagen, salida_json=Path(a.imagen).with_suffix(".entrada.json"))
    elif a.anotacion is not None:
        entrada = entrada_desde_anotacion(a.imagen, a.anotacion)
    elif a.entrada:
        entrada = json.load(open(a.entrada, encoding="utf-8"))
    else:
        ap.error("Indica --entrada, --marcar o --anotacion")

    sis = OjoDeHalcon(ruta_modelo=a.modelo)
    res = sis.analizar(a.imagen, entrada)
    print("\n=== OjoDeHalcón ===")
    print(f"Decisión:   {TEXTO_DECISION[res['decision']]}")
    print(f"Regla 11:   {TEXTO_DECISION[res['posicion_reglamentaria']]}")
    m = res["hechos"].get("margen")
    print(f"Margen:     {'—' if m is None else f'{100 * m:+.0f} cm'} respecto a {res['hechos'].get('referencia_es')}")
    print(f"Fiabilidad: {res['fiabilidad']:.0f}/100 ({res['fiabilidad_etiqueta']})")
    if res["clasificador"]:
        c = res["clasificador"]
        print(f"Clasificador {c['modelo']}: {c['prediccion']} (p={c['probabilidad']:.2f})")
    print("Explicación:")
    for t in res["explicacion"]:
        print("  -", t)
    print(f"Tiempo: {res['tiempo_s']['total']:.2f} s")
    salida = a.salida or str(Path(a.imagen).with_name(Path(a.imagen).stem + "_resultado.jpg"))
    percepcion.guardar_imagen(salida, res["imagen_anotada"])
    print(f"Imagen anotada: {salida}")


if __name__ == "__main__":
    main()
