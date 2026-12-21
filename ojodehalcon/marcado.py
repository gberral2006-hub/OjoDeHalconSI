"""Marcado manual interactivo (primera versión semiautomática).

Permite al usuario indicar sobre la imagen, con el ratón (matplotlib.ginput):
  1. Puntos de referencia del campo (>= 4) para la homografía.
  2. La caja del atacante a evaluar (dos clics: esquina superior izquierda e inferior derecha).
  3. Opcionalmente, la parte válida más adelantada del atacante proyectada al césped.
  4. Opcionalmente, el balón (punto de apoyo en el césped).
  5. Opcionalmente, adversarios que el detector no haya localizado (cajas).
El resultado es el diccionario de entrada del sistema, que se puede guardar en JSON.
"""
import json

import cv2
import matplotlib.pyplot as plt

from . import campo


def _pedir(texto, opciones=None):
    while True:
        r = input(texto).strip()
        if opciones is None or r in opciones:
            return r
        print("  Opción no válida.")


def _clics(fig, n, mensaje, timeout=0):
    fig.suptitle(mensaje, fontsize=10)
    fig.canvas.draw()
    return plt.ginput(n=n, timeout=timeout, show_clicks=True)


def marcar(ruta_imagen, salida_json=None):
    from .percepcion import cargar_imagen
    img = cargar_imagen(ruta_imagen)
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ax.set_axis_off()
    plt.ion()
    plt.show()

    entrada = {}
    d = _pedir("Dirección de ataque en el plano del campo [derecha/izquierda]: ", {"derecha", "izquierda"})
    entrada["direccion_ataque"] = d

    nombres = list(campo.PUNTOS_REFERENCIA)
    print("\nPuntos de referencia disponibles:")
    for i, n in enumerate(nombres):
        print(f"  {i:2d}: {n} {campo.PUNTOS_REFERENCIA[n]}")
    corr = []
    while True:
        r = _pedir(f"Número del punto a marcar ({len(corr)} marcados; ENTER para terminar si hay >= 4): ")
        if r == "":
            if len(corr) >= 4:
                break
            print("  Hacen falta al menos 4 puntos.")
            continue
        if not r.isdigit() or int(r) >= len(nombres):
            continue
        p = _clics(fig, 1, f"Haz clic en: {nombres[int(r)]}")
        if p:
            corr.append({"imagen": [float(p[0][0]), float(p[0][1])], "campo": nombres[int(r)]})
            ax.plot(p[0][0], p[0][1], "c+", ms=14, mew=2)
            ax.annotate(nombres[int(r)], p[0], color="cyan", fontsize=8)
    entrada["correspondencias"] = corr

    p = _clics(fig, 2, "ATACANTE: clic en esquina superior izquierda y en esquina inferior derecha de su caja")
    (x1, y1), (x2, y2) = p
    entrada["atacante"] = {"bbox": [min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1)]}
    ax.add_patch(plt.Rectangle((min(x1, x2), min(y1, y2)), abs(x2 - x1), abs(y2 - y1), fill=False, ec="red", lw=2))

    if _pedir("¿Marcar la parte válida más adelantada del atacante sobre el césped? [s/N]: ").lower() == "s":
        p = _clics(fig, 1, "Clic en la proyección sobre el césped de la parte más adelantada (no brazos)")
        entrada["punto_adelantado"] = [float(p[0][0]), float(p[0][1])]

    if _pedir("¿Marcar el balón a mano? [s/N]: ").lower() == "s":
        p = _clics(fig, 1, "Clic en el punto de apoyo del balón")
        entrada["balon"] = [float(p[0][0]), float(p[0][1])]
        ax.plot(p[0][0], p[0][1], "yo", ms=10, mfc="none", mew=2)

    jugadores = []
    while _pedir("¿Añadir un adversario no detectado? [s/N]: ").lower() == "s":
        p = _clics(fig, 2, "ADVERSARIO: esquina superior izquierda e inferior derecha")
        (x1, y1), (x2, y2) = p
        rol = "portero" if _pedir("¿Es el portero? [s/N]: ").lower() == "s" else "jugador"
        jugadores.append({"bbox": [min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1)],
                          "equipo": "defensor", "rol": rol})
        ax.add_patch(plt.Rectangle((min(x1, x2), min(y1, y2)), abs(x2 - x1), abs(y2 - y1),
                                   fill=False, ec="blue", lw=2))
    if jugadores:
        entrada["jugadores"] = jugadores
    plt.close(fig)
    if salida_json:
        with open(salida_json, "w", encoding="utf-8") as fh:
            json.dump(entrada, fh, ensure_ascii=False, indent=1)
        print(f"Entrada guardada en {salida_json}")
    return entrada
