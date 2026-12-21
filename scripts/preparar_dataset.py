"""Genera el dataset de OjoDeHalcón a partir de los zips de SoccerNet-GSR.

Uso:
    python scripts/preparar_dataset.py --zips data/soccernet/gamestate-2024/*.zip --paso 25

Salida (carpeta dataset/):
    imagenes/<secuencia>_<fotograma>.jpg   fotogramas seleccionados
    anotaciones/<id>.json                  anotación propia del proyecto por imagen
    muestras.csv                           un ejemplo (fotograma, atacante) por fila
    percepcion.csv                         métricas de percepción por fotograma
"""
import argparse
import csv
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from ojodehalcon import dataset  # noqa: E402


def _trabajo(args):
    ruta_zip, seq, salida, paso, max_por_equipo, mineria = args
    import cv2
    cv2.setNumThreads(1)
    return seq, dataset.procesar_secuencia(ruta_zip, seq, salida, paso=paso,
                                                  max_por_equipo=max_por_equipo, mineria=mineria)


def _escribir(ruta, filas):
    if not filas:
        return
    claves = []
    for f in filas:
        for k in f:
            if k not in claves:
                claves.append(k)
    with open(ruta, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=claves)
        w.writeheader()
        w.writerows(filas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zips", nargs="+", required=True)
    ap.add_argument("--salida", default=str(RAIZ / "dataset"))
    ap.add_argument("--paso", type=int, default=25, help="un fotograma de cada N (25 = 1 por segundo)")
    ap.add_argument("--max-por-equipo", type=int, default=3)
    ap.add_argument("--procesos", type=int, default=6)
    ap.add_argument("--limite-secuencias", type=int, default=0)
    ap.add_argument("--anexar", action="store_true", help="añadir a los CSV existentes")
    ap.add_argument("--mineria", action="store_true",
                    help="minería de fueras de juego y jugadas ajustadas (usar con --paso 5 --anexar)")
    a = ap.parse_args()

    tareas = []
    for z in a.zips:
        with zipfile.ZipFile(z) as zf:
            seqs = dataset.secuencias(zf)
        if a.limite_secuencias:
            seqs = seqs[: a.limite_secuencias]
        tareas += [(z, s, a.salida, a.paso, a.max_por_equipo, a.mineria) for s in seqs]
    print(f"{len(tareas)} secuencias a procesar")
    Path(a.salida).mkdir(parents=True, exist_ok=True)
    filas, filas_p = [], []
    if a.anexar:
        for nombre, lista in (("muestras.csv", filas), ("percepcion.csv", filas_p)):
            ruta = Path(a.salida) / nombre
            if ruta.exists():
                with open(ruta, encoding="utf-8") as fh:
                    lista += list(csv.DictReader(fh))
        print(f"Anexando a {len(filas)} ejemplos existentes")
    t0 = time.time()
    with ProcessPoolExecutor(a.procesos) as ex:
        futuros = [ex.submit(_trabajo, t) for t in tareas]
        for i, fu in enumerate(as_completed(futuros), 1):
            seq, (f, fp) = fu.result()
            filas += f
            filas_p += fp
            print(f"[{i}/{len(tareas)}] {seq}: {len(f)} ejemplos, {len(fp)} fotogramas "
                  f"({time.time() - t0:.0f} s)", flush=True)
            if i % 20 == 0:
                _escribir(Path(a.salida) / "muestras.csv", filas)
                _escribir(Path(a.salida) / "percepcion.csv", filas_p)
    _escribir(Path(a.salida) / "muestras.csv", filas)
    _escribir(Path(a.salida) / "percepcion.csv", filas_p)
    print(f"Total: {len(filas)} ejemplos de {len(filas_p)} fotogramas en {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
