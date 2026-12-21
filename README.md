# OjoDeHalcón

Sistema inteligente para el análisis de fueras de juego a partir de un fotograma
(Trabajo Final de Sistemas Inteligentes, curso 2026-2027).

Dada una imagen del instante del primer contacto con el balón, la dirección de
ataque y el atacante a evaluar, el sistema determina si está en **posición de
fuera de juego**, en **posición legal**, o si el caso es **dudoso / no evaluable**,
y genera una imagen anotada con la línea de referencia, los puntos usados, la
distancia estimada y una valoración de fiabilidad.

## Arquitectura

```
imagen + entrada ─► PERCEPCIÓN ─► hechos y características ─► CLASIFICADOR ─► REGLAS (Regla 11) + LÓGICA BORROSA ─► resultado visual
```

| Bloque | Módulo | Técnicas |
|---|---|---|
| Percepción Computacional | `ojodehalcon/percepcion.py`, `homografia.py`, `campo.py` | HSV + histograma, filtros gaussiano/mediana/bilateral, CLAHE, umbralización (Otsu), morfología (apertura, cierre, top-hat), Canny + Hough, componentes conexas, watershed, regionprops (scikit-image), k-means de color, homografía |
| Aprendizaje Automático | `aprendizaje.py`, `escena.py`, `datos.py` | SVM, Random Forest, Gradient Boosting (scikit-learn); partición por partidos |
| Computación Evolutiva | `genetico.py` | AG binario: torneo, cruce monopunto, mutación de bits, elitismo; optimiza hiperparámetros y selecciona características |
| Representación del Conocimiento | `conocimiento.py` | Sistema de producción con encadenamiento hacia delante; reglas de la Regla 11 con explicación |
| Lógica Borrosa | `borroso.py` | scikit-fuzzy (Mamdani): distancia, calidad, confianza, solapamiento, calibración → fiabilidad |
| Integración y salida | `sistema.py`, `visualizacion.py`, `marcado.py` | Fusión de decisiones, imagen anotada con vista cenital, marcado manual |

### Regla de decisión

Con el eje `s` positivo hacia la portería atacada (`s = 0` es la línea de medio campo):

```
s_ref = max(s_balón, s_penúltimo_adversario)
fuera de juego  ⇔  s_atacante > 0  y  s_atacante > s_ref       (la igualdad es legal)
```

La posición de cada jugador se obtiene proyectando con la homografía el borde
inferior de su caja (pies), porque la homografía solo es válida en el plano del
césped. Opcionalmente se puede marcar a mano la proyección sobre el césped de la
parte válida más adelantada.

La decisión final combina:
1. la **regla geométrica**, que es la que decide;
2. la **fiabilidad borrosa**: si es baja, el resultado es *dudoso*;
3. el **clasificador**: si la fiabilidad es media y el clasificador no coincide
   con la regla, el resultado es *dudoso*. El clasificador nunca cambia el criterio
   reglamentario.

## Dataset

Las imágenes salen de **SoccerNet Game State Reconstruction (GSR 2024)**: clips de
partidos reales con jugadores, balón, equipos y posiciones sobre el campo
anotados. SoccerNet no incluye etiquetas de fuera de juego, así que
`scripts/preparar_dataset.py` crea anotaciones propias del proyecto. Para ello
aplica la base de conocimiento a las posiciones de referencia y tiene en cuenta
qué parte del campo es visible: si podría haber un adversario fuera de la imagen,
el caso es *no evaluable*.

```
dataset/
  imagenes/        fotogramas seleccionados (1 por segundo de cada clip)
  anotaciones/     JSON por imagen: partido, dirección de ataque, atacantes, balón,
                   penúltimo adversario, etiqueta y justificación
  muestras.csv     un ejemplo (fotograma, atacante) por fila: características + etiqueta
  percepcion.csv   métricas de percepción por fotograma
```

La división en entrenamiento, validación y prueba se hace **por partidos completos**.

## Uso

```bash
pip install -r requirements.txt

# 1. Descargar SoccerNet-GSR (~30 GB) y generar el dataset
python -c "from SoccerNet.Downloader import SoccerNetDownloader as D; D(LocalDirectory='data/soccernet').downloadDataTask(task='gamestate-2024', split=['train','valid','test'])"
python scripts/preparar_dataset.py --zips data/soccernet/gamestate-2024/train.zip data/soccernet/gamestate-2024/valid.zip data/soccernet/gamestate-2024/test.zip

# 2. Entrenar (comparación de modelos + algoritmo genético + prueba final)
python scripts/entrenar.py

# 3. Evaluar el sistema integrado en los partidos de prueba
python scripts/evaluar_sistema.py

# 4. Analizar una imagen
python scripts/analizar.py foto.jpg --marcar                 # marcado manual interactivo
python scripts/analizar.py foto.jpg --entrada entrada.json   # entrada preparada
python scripts/analizar.py dataset/imagenes/SNGS-117_000001.jpg --anotacion 0

# 5. Cuadernos de experimentación
python scripts/crear_cuadernos.py
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

Formato de `entrada.json`:

```json
{
  "direccion_ataque": "derecha",
  "correspondencias": [
    {"imagen": [812, 455], "campo": "area_der_sup"},
    {"imagen": [1530, 470], "campo": "areapeq_der_sup"},
    {"imagen": [640, 820], "campo": "area_der_inf"},
    {"imagen": [1700, 600], "campo": "penalti_der"}
  ],
  "atacante": {"punto": [1330, 610]},
  "balon": [699, 465]
}
```

Los nombres de los puntos del campo están en `ojodehalcon/campo.py`
(`PUNTOS_REFERENCIA`). También se puede dar directamente una `"homografia"` de 3×3.

## Resultados

Dataset generado a partir de SoccerNet Game State Reconstruction 2024, con 164
secuencias de 9 partidos. Contiene 22 515 casos (atacante, fotograma) en 9 179
fotogramas: 18 943 legales, 705 fuera de juego y 2 867 no evaluables. La
partición se hace por partidos completos: entrenamiento 2, 3, 4, 5 y 9;
validación 6 y 7; prueba 8 y 11 (`resultados/particion.json`).

**Clasificador.** Esta tabla da el F1 macro en validación
(`resultados/comparacion_modelos.json` y `resultados/algoritmo_genetico.json`):

| Modelo | geométricas | geom.+visibilidad | todas (18) | AG (parámetros + selección) |
|---|---|---|---|---|
| SVM (RBF) | 0.653 | 0.743 | 0.709 | **0.766** (7 rasgos) |
| Random Forest | 0.819 | **0.840** | 0.832 | 0.836 (9 rasgos) |
| Gradient Boosting | 0.790 | 0.808 | 0.805 | 0.828 (9 rasgos) |

El AG mejora claramente el SVM (+0.06) y el GB (+0.02). En el RF da el mismo
F1 con la mitad de los rasgos. Por validación se eligió el modelo
`rf | geometricas+visibilidad`. En prueba, evaluado una sola vez, obtiene
accuracy 0.876 y F1 macro 0.830.

**Sistema integrado.** Son 4 451 casos de los partidos de prueba
(`resultados/sistema_prueba.json`):

| Métrica | Valor |
|---|---|
| Accuracy global (dudoso cuenta como error) | 0.801 |
| Accuracy sobre los casos decididos | 0.847 |
| Fuera de juego: precisión / recall | 0.986 / 1.000 |
| Legales declarados fuera de juego | 0 |
| Casos "dudoso" | 5.4 % |
| Casos "no evaluable" | 24.0 % |
| Solo reglas / solo clasificador (accuracy) | 0.851 / 0.873 |
| Tiempo de percepción por fotograma | 0.20 s (máximo 0.70 s) |

Esta tabla da la fiabilidad borrosa media en el experimento de robustez:

| Condición | Fiabilidad | % dudoso |
|---|---|---|
| imagen clara | 69.6 | 2.8 |
| original | 64.3 | 5.7 |
| ruido | 65.7 | 4.4 |
| desenfocada | 60.2 | 15.4 |
| baja resolución | 60.2 | 11.0 |
| atacante ocluido | 59.7 | 13.3 |
| jugada ajustada (< 0.5 m) | 37.3 | 18.2 |

La fiabilidad cae en los casos ajustados o degradados, que es justo donde el
sistema debe declararlos dudosos.

## Limitaciones

- La detección de jugadores es de visión clásica: falla con jugadores solapados,
  pegados al borde del campo o con equipaciones del color del césped. Por eso la
  versión es semiautomática y permite marcar elementos a mano. Un detector tipo
  YOLO y la estimación de pose quedan como ampliación.
- La parte válida más adelantada se aproxima con las esquinas inferiores de la
  caja, proyectadas sobre el césped. Las manos y los brazos pueden quedar dentro
  de la caja.
- Las etiquetas de referencia proceden de las posiciones anotadas en SoccerNet
  (sus cajas y su calibración), no de una decisión arbitral.
- El error más frecuente es abstenerse sin necesidad. La detección clásica pierde
  defensores (recall de detección ≈ 0.5), así que la base de conocimiento no puede
  descartar que haya adversarios ocultos y declara "no evaluable" casos que en
  realidad son legales (577 de 3 730). El sistema prefiere abstenerse antes que
  pitar un fuera de juego que no existe.
- No se modelan las excepciones de la regla 11: saque de esquina, de banda y de
  puerta.
- Se evalúa la posición geométrica en el fotograma dado. No se detecta el instante
  del pase ni se valora la intervención activa en el juego.
