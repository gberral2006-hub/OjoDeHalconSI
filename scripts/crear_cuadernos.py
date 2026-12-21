"""Genera los cuadernos Jupyter de experimentación en notebooks/.

Después se ejecutan con:
    jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
"""
from pathlib import Path

import nbformat as nbf

RAIZ = Path(__file__).resolve().parent.parent
NB = RAIZ / "notebooks"

CABECERA = """import sys, json, glob, csv
from pathlib import Path
RAIZ = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0, str(RAIZ))
import numpy as np, cv2, matplotlib.pyplot as plt
plt.rcParams['figure.dpi'] = 100
DS = RAIZ / 'dataset'; RES = RAIZ / 'resultados'
def mostrar(img, titulo='', ax=None):
    ax = ax or plt.gca()
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img, cmap='gray')
    ax.set_title(titulo); ax.axis('off')
def leer_csv(ruta):
    with open(ruta, encoding='utf-8') as fh:
        return list(csv.DictReader(fh))
def num(v):
    return float(v) if v not in ('', None, 'None') else np.nan"""


def md(t):
    return nbf.v4.new_markdown_cell(t)


def code(t):
    return nbf.v4.new_code_cell(t)


def guardar(nombre, celdas):
    nb = nbf.v4.new_notebook()
    nb["cells"] = celdas
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    NB.mkdir(exist_ok=True)
    nbf.write(nb, NB / nombre)
    print("creado", NB / nombre)


# ------------------------------------------------------------------ 01
guardar("01_percepcion.ipynb", [
    md("# 1. Percepción Computacional\n\nPreparación de la imagen, segmentación del césped, líneas, "
       "jugadores, equipos, balón y corrección de perspectiva (apartado 5.1 del diseño). Se comparan "
       "métodos de filtrado y segmentación y se mide el **error de localización** frente a las "
       "anotaciones de referencia de SoccerNet."),
    code(CABECERA + """
from ojodehalcon import percepcion as P, homografia as Hm, campo
anots = sorted(glob.glob(str(DS / 'anotaciones' / '*.json')))
an = json.load(open(anots[len(anots) // 3], encoding='utf-8'))
img = P.cargar_imagen(DS / an['imagen']); H = np.array(an['homografia'])
print(an['imagen'], img.shape, '| partido', an['partido'], '| acción del clip:', an['accion_clip'])
mostrar(img, 'Fotograma original')"""),
    md("## 1.1 Filtrado y mejora de contraste\nFiltros gaussiano, mediana y bilateral (CP04) y "
       "ecualización adaptativa CLAHE sobre la luminancia. Se muestran recortes ampliados y las medidas "
       "de calidad (nitidez por varianza del laplaciano, contraste, ruido)."),
    code("""fig, axs = plt.subplots(2, 2, figsize=(14, 8))
h, w = img.shape[:2]; rec = (slice(h//3, h//3 + 300), slice(w//3, w//3 + 500))
for ax, f in zip(axs.ravel(), ['ninguno', 'gaussiano', 'mediana', 'bilateral']):
    pre = P.preprocesar(img, f, ecualizar=(f != 'ninguno'))
    q = P.calidad_imagen(pre)
    mostrar(pre[rec], f"{f}{' + CLAHE' if f != 'ninguno' else ''}  nitidez={q['nitidez']:.2f} limpieza={q['limpieza']:.2f}", ax)
plt.tight_layout()"""),
    md("## 1.2 Segmentación del césped en HSV\nEl tono del césped se toma del pico del histograma del "
       "canal H (CP02, CP06) entre los píxeles saturados; después se limpia la máscara con apertura y "
       "cierre (CP05) y se rellena la región principal para obtener el terreno de juego."),
    code("""pre = P.preprocesar(img)
hsv = cv2.cvtColor(pre, cv2.COLOR_BGR2HSV)
ces, cam, pico = P.mascara_cesped(pre)
fig, axs = plt.subplots(1, 3, figsize=(16, 4))
axs[0].plot(cv2.calcHist([hsv], [0], None, [180], [0, 180])); axs[0].axvline(pico, c='r')
axs[0].set_title(f'Histograma de H (pico del césped = {pico})'); axs[0].set_xlabel('H')
mostrar(ces, 'Máscara de césped', axs[1]); mostrar(cam, 'Región del campo', axs[2]); plt.tight_layout()"""),
    md("## 1.3 Líneas del campo: top-hat, Canny y Hough\nLas líneas blancas se realzan con un top-hat "
       "morfológico, se umbralizan con Otsu (CP08), se detectan bordes con Canny y segmentos con la "
       "transformada de Hough probabilística (CP10). Los cruces de líneas sirven para ajustar los puntos "
       "marcados a mano en la calibración."),
    code("""segs, inter = P.detectar_lineas(pre, cam, ces)
lin = P.mascara_lineas(pre, cam)
vis = pre.copy()
for s in segs: cv2.line(vis, tuple(map(int, s[:2])), tuple(map(int, s[2:])), (0, 255, 255), 3)
for p in inter: cv2.circle(vis, tuple(map(int, p)), 8, (255, 0, 255), -1)
fig, axs = plt.subplots(1, 2, figsize=(16, 5))
mostrar(lin, 'Máscara de líneas (top-hat + Otsu + blanco)', axs[0]); mostrar(vis, f'{len(segs)} rectas (Hough) y {len(inter)} cruces', axs[1])"""),
    md("### Error de localización de las líneas\nSe proyectan las líneas rectas del modelo del campo con "
       "la homografía de referencia y se mide la distancia (en píxeles) de los extremos de cada segmento "
       "detectado a la línea del modelo más cercana."),
    code("""def error_lineas(segs, H, forma):
    Hi = Hm.inversa(H); modelos = []
    for (p, q) in campo.SEGMENTOS.values():
        a, b = Hm.proyectar(Hi, [p, q]); modelos.append((a, b))
    errs = []
    for s in segs:
        d = []
        for a, b in modelos:
            v = b - a; n = np.array([-v[1], v[0]]) / (np.linalg.norm(v) + 1e-9)
            d.append(max(abs((s[:2] - a) @ n), abs((s[2:] - a) @ n)))
        errs.append(min(d))
    return np.array(errs)
todos = []
for f in anots[::max(1, len(anots)//60)]:
    a2 = json.load(open(f, encoding='utf-8')); im2 = P.cargar_imagen(DS / a2['imagen'])
    pr = P.preprocesar(im2); c2, k2, _ = P.mascara_cesped(pr); s2, _ = P.detectar_lineas(pr, k2, c2)
    todos += list(error_lineas(s2, np.array(a2['homografia']), im2.shape))
todos = np.array(todos)
print(f'{len(todos)} segmentos: mediana {np.median(todos):.1f} px, {np.mean(todos < 10)*100:.0f}% a menos de 10 px')
plt.hist(np.clip(todos, 0, 100), 50); plt.xlabel('error (px)'); plt.title('Distancia de los segmentos detectados a la línea del modelo');"""),
    md("## 1.4 Jugadores, equipos y balón\nJugadores: componentes conexas de lo que no es césped dentro "
       "del campo, eliminando antes las líneas finas (apertura por franjas), uniendo cabeza-tronco-piernas "
       "con un cierre vertical y separando grupos con watershed (Problema 1). Equipos: k-means sobre el "
       "color Lab de la camiseta (Problema 9). Balón: región pequeña, clara, circular y rodeada de césped. "
       "En verde, las cajas de referencia."),
    code("""r = P.percibir(img, H=H)
vis = r['preprocesada'].copy()
for j in an['jugadores']:
    x, y, w_, h_ = map(int, j['bbox']); cv2.rectangle(vis, (x, y), (x+w_, y+h_), (0, 255, 0), 2)
colores = [(255, 0, 0), (0, 0, 255), (0, 255, 255), (255, 0, 255)]
for d in r['jugadores']:
    x, y, w_, h_ = d.bbox; cv2.rectangle(vis, (x, y), (x+w_, y+h_), colores[d.grupo % 4], 4)
if r['balon'] is not None: cv2.circle(vis, tuple(map(int, r['balon'])), 15, (0, 140, 255), 4)
plt.figure(figsize=(16, 9)); mostrar(vis, f"{len(r['jugadores'])} detecciones (color = grupo k-means), balón conf={r['conf_balon']:.2f}")"""),
    md("## 1.5 Homografía y vista cenital\nLa homografía solo es válida para puntos del plano del césped: "
       "se proyecta el borde inferior de cada caja (pies), nunca la cabeza o el tronco."),
    code("""from ojodehalcon.escena import Escena, Jugador
from ojodehalcon import visualizacion
js = [Jugador(i, d.bbox, equipo=['atacante', 'defensor', 'otro'][d.grupo % 3]) for i, d in enumerate(r['jugadores'])]
esc = Escena(img.shape[:2], H, 1, js, 0, r['balon'], visibilidad=Hm.mapa_visibilidad(H, img.shape))
plt.figure(figsize=(8, 5)); mostrar(visualizacion.minimapa(esc, {'s_atacante': 0}, 600), 'Vista cenital (zona clara = visible en la imagen)')"""),
    md("## 1.6 Evaluación cuantitativa sobre todo el dataset\nMétricas por fotograma calculadas al generar "
       "el dataset (`dataset/percepcion.csv`)."),
    code("""pc = leer_csv(DS / 'percepcion.csv')
col = lambda k: np.array([num(f[k]) for f in pc])
tabla = {'recall (IoU>=0.3)': col('recall30'), 'recall (IoU>=0.5)': col('recall50'), 'precision (IoU>=0.3)': col('precision30'),
         'error pies (m)': col('error_pies_m'), 'error balón (m)': col('error_balon_m'), 'pureza equipos': col('pureza_equipos'),
         'error calibración (m)': col('error_calibracion_m'), 'calidad imagen': col('calidad_calidad')}
print(f'{len(pc)} fotogramas')
for k, v in tabla.items(): print(f'{k:24s} media={np.nanmean(v):.3f}  mediana={np.nanmedian(v):.3f}')
bal_gt = np.array([f['balon_gt'] == 'True' for f in pc]); eb = col('error_balon_m')
print(f"Balón visible: {bal_gt.mean()*100:.0f}% de fotogramas; detectado a <1.5 m en {np.mean(eb[bal_gt] < 1.5)*100:.0f}% de ellos")
fig, axs = plt.subplots(1, 3, figsize=(16, 4))
axs[0].hist(col('recall30'), 20); axs[0].set_title('Recall de jugadores por fotograma')
axs[1].hist(np.clip(col('error_pies_m'), 0, 5), 40); axs[1].set_title('Error de localización de los pies (m)')
axs[2].hist(np.clip(eb[~np.isnan(eb)], 0, 20), 40); axs[2].set_title('Error del balón detectado (m)'); plt.tight_layout()"""),
    md("## 1.7 Comparación de métodos de filtrado\nSe repite la detección con cada filtro sobre una muestra "
       "de fotogramas y se compara recall, precisión y error de localización."),
    code("""from ojodehalcon.dataset import evaluar_percepcion
muestra = anots[::max(1, len(anots)//40)]
filas = []
for filtro, ecu in [('ninguno', False), ('gaussiano', True), ('mediana', True), ('bilateral', False), ('bilateral', True)]:
    ms = []
    for f in muestra:
        a2 = json.load(open(f, encoding='utf-8')); im2 = P.cargar_imagen(DS / a2['imagen']); H2 = np.array(a2['homografia'])
        r2 = P.percibir(im2, H=H2, filtro=filtro, ecualizar=ecu, con_lineas=False)
        objs = [{'attributes': {'role': j['rol'], 'team': j['equipo']}, 'bbox_image': {'x': j['bbox'][0], 'y': j['bbox'][1], 'w': j['bbox'][2], 'h': j['bbox'][3]},
                 'bbox_pitch_raw': None if j['campo'] is None else {'x_bottom_middle': j['campo'][0], 'y_bottom_middle': j['campo'][1]}} for j in a2['jugadores']]
        ms.append(evaluar_percepcion(r2, objs, H2, im2.shape))
    filas.append((f"{filtro}{' + CLAHE' if ecu else ''}", np.mean([m['recall30'] for m in ms]), np.mean([m['precision30'] for m in ms]),
                  np.nanmedian([m['error_pies_m'] if m['error_pies_m'] is not None else np.nan for m in ms]),
                  np.nanmean([m['pureza_equipos'] if m['pureza_equipos'] is not None else np.nan for m in ms])))
print(f"{'método':22s} {'recall':>7s} {'precis.':>7s} {'err.pies':>8s} {'pureza':>7s}")
for f_ in filas: print(f'{f_[0]:22s} {f_[1]:7.3f} {f_[2]:7.3f} {f_[3]:8.2f} {f_[4]:7.3f}')"""),
])

# ------------------------------------------------------------------ 02
guardar("02_aprendizaje.ipynb", [
    md("# 2. Aprendizaje Automático\n\nComparación de SVM, Random Forest y Gradient Boosting sobre las "
       "características geométricas extraídas por la percepción. La partición se hace **por partidos "
       "completos** y el conjunto de prueba solo se usa en la evaluación final (`scripts/entrenar.py`)."),
    code(CABECERA + """
from ojodehalcon import datos, aprendizaje
from ojodehalcon.escena import CARACTERISTICAS
filas, X, y, grupos = datos.cargar_muestras(DS / 'muestras.csv')
ent = json.load(open(RES / 'entrenamiento.json', encoding='utf-8'))
print('Ejemplos por conjunto:', ent['resumen']['n']); print('Partidos por conjunto:', ent['resumen']['partidos'])
for k, v in ent['resumen']['clases'].items(): print(f'  {k:14s}', v)"""),
    md("## 2.1 Distribución de clases y de las características principales"),
    code("""clases = ['legal', 'fuera_de_juego', 'no_evaluable']
fig, axs = plt.subplots(1, 3, figsize=(16, 4))
axs[0].bar(clases, [np.sum(y == c) for c in clases]); axs[0].set_title('Ejemplos por clase')
i = CARACTERISTICAS.index('margen_ref')
for c in clases: axs[1].hist(np.clip(X[y == c, i], -15, 15), 60, alpha=.5, label=c)
axs[1].legend(); axs[1].set_title('margen_ref (m)')
i = CARACTERISTICAS.index('cobertura_delante')
for c in clases: axs[2].hist(X[y == c, i], 30, alpha=.5, label=c)
axs[2].set_title('cobertura_delante'); plt.tight_layout()"""),
    md("## 2.2 Comparación de modelos y subconjuntos de características (validación)"),
    code("""comp = json.load(open(RES / 'comparacion_modelos.json', encoding='utf-8'))
print(f"{'modelo|características':36s} {'acc':>6s} {'F1':>6s} {'F1 fuera':>8s} {'F1 noeval':>9s} {'t(s)':>6s}")
for k, m in comp.items():
    print(f"{k:36s} {m['accuracy']:6.3f} {m['f1_macro']:6.3f} {m['por_clase']['fuera_de_juego']['f1']:8.3f} {m['por_clase']['no_evaluable']['f1']:9.3f} {m['tiempo_entrenamiento_s']:6.1f}")
claves = list(comp); fig, ax = plt.subplots(figsize=(12, 4))
ax.barh(claves, [comp[k]['f1_macro'] for k in claves]); ax.set_xlabel('F1-macro (validación)'); ax.set_xlim(min(comp[k]['f1_macro'] for k in claves) - .05, 1); plt.tight_layout()"""),
    md("## 2.3 Modelo elegido y resultados en PRUEBA"),
    code("""print('Elegido por validación:', ent['elegido'], '| parámetros:', ent['params'])
print('Características:', ent['caracteristicas'])
p = ent['prueba']
print(f"PRUEBA  accuracy={p['accuracy']:.3f}  F1-macro={p['f1_macro']:.3f}  % no evaluable predicho={p['porcentaje_no_evaluable']:.1f}")
for c, v in p['por_clase'].items(): print(f"  {c:15s} precision={v['precision']:.3f} recall={v['recall']:.3f} F1={v['f1']:.3f} (n={v['soporte']})")
cm = np.array(p['matriz_confusion']); fig, ax = plt.subplots(figsize=(5, 4))
ax.imshow(cm, cmap='Blues'); ax.set_xticks(range(3), p['clases'], rotation=30); ax.set_yticks(range(3), p['clases'])
for i in range(3):
    for j in range(3): ax.text(j, i, cm[i, j], ha='center', va='center')
ax.set_xlabel('predicción'); ax.set_ylabel('real'); ax.set_title('Matriz de confusión (prueba)'); plt.tight_layout()
print('\\nTodos los modelos en prueba (solo informativo, la elección se hizo en validación):')
for k, v in ent['prueba_todos'].items(): print(f"  {k:36s} F1 val={v['f1_validacion']:.3f}  F1 prueba={v['f1_prueba']:.3f}")"""),
    md("## 2.4 Importancia de las características (Random Forest)"),
    code("""m = datos.mascaras(grupos, json.load(open(RES / 'particion.json', encoding='utf-8')))
rf = aprendizaje.crear_modelo('rf'); aprendizaje.entrenar(rf, X[m['entrenamiento']], y[m['entrenamiento']])
o = np.argsort(rf.feature_importances_)
plt.figure(figsize=(8, 5)); plt.barh(np.array(CARACTERISTICAS)[o], rf.feature_importances_[o]); plt.title('Importancia (RF)'); plt.tight_layout()"""),
])

# ------------------------------------------------------------------ 03
guardar("03_algoritmo_genetico.ipynb", [
    md("# 3. Computación Evolutiva: optimización con un Algoritmo Genético\n\nCada individuo es una cadena "
       "binaria que codifica los hiperparámetros del clasificador (valores reales en cadenas binarias, "
       "T11) y una máscara de selección de características. Aptitud = F1-macro en validación "
       "(menos una pequeña penalización por número de características). Selección por torneo, "
       "recombinación monopunto, mutación por inversión de bits y elitismo."),
    code(CABECERA + """
from ojodehalcon.genetico import ESPACIOS
ag = json.load(open(RES / 'algoritmo_genetico.json', encoding='utf-8'))
for tipo, genes in ESPACIOS.items():
    print(tipo, [(g.nombre, g.bits, g.minimo, g.maximo, g.escala) for g in genes])"""),
    md("## 3.1 Evolución de la aptitud"),
    code("""fig, axs = plt.subplots(1, len(ag), figsize=(5 * len(ag), 4), squeeze=False)
for ax, (tipo, r) in zip(axs[0], ag.items()):
    h = r['historia']; g = [x['generacion'] for x in h]
    ax.plot(g, [x['mejor'] for x in h], 'o-', label='mejor'); ax.plot(g, [x['media'] for x in h], 's--', label='media')
    ax.fill_between(g, [x['peor'] for x in h], [x['mejor'] for x in h], alpha=.15)
    ax.set_title(f'{tipo.upper()} ({r["evaluaciones"]} evaluaciones, {r["tiempo_s"]:.0f}s)'); ax.set_xlabel('generación'); ax.set_ylabel('aptitud'); ax.legend()
plt.tight_layout()"""),
    md("## 3.2 Antes y después de la optimización (validación)"),
    code("""print(f"{'modelo':6s} {'F1 antes':>9s} {'F1 después':>11s} {'acc antes':>10s} {'acc después':>12s}  parámetros")
for tipo, r in ag.items():
    a, d = r['antes'], r['metricas_validacion']
    print(f"{tipo:6s} {a['f1_macro']:9.4f} {d['f1_macro']:11.4f} {a['accuracy']:10.4f} {d['accuracy']:12.4f}  {r['params']}")
    print(f"        características ({len(r['caracteristicas'])}): {r['caracteristicas']}")"""),
])

# ------------------------------------------------------------------ 04
guardar("04_logica_borrosa.ipynb", [
    md("# 4. Representación del conocimiento y lógica borrosa\n\nLa base de conocimiento aplica la Regla "
       "11 mediante reglas SI-ENTONCES con encadenamiento hacia delante. La lógica borrosa (scikit-fuzzy, "
       "como en CP11) estima la **fiabilidad** de la medición; no es una probabilidad de fuera de juego."),
    code(CABECERA + """
from ojodehalcon import conocimiento, borroso
for r in conocimiento.BASE_CONOCIMIENTO: print(f'{r.prioridad:4d}  {r.nombre}')"""),
    md("## 4.1 Ejemplo de inferencia con explicación"),
    code("""hechos = {'s_atacante': 30.4, 's_balon': 12.0, 'n_def_delante': 1, 'cobertura_delante': 1.0, 'margen': 0.18}
mt, traza = conocimiento.inferir(hechos)
for n, t in traza: print(f'{n:28s} {t}')
print('=>', mt['posicion'])"""),
    md("## 4.2 Variables lingüísticas y funciones de pertenencia"),
    code("""ev = borroso.EvaluadorFiabilidad()
for v in (ev.distancia, ev.calidad, ev.confianza, ev.solapamiento, ev.calibracion, ev.fiabilidad): v.view()"""),
    md("## 4.3 Superficie de fiabilidad\nFiabilidad en función de la distancia a la línea y de la calidad "
       "de imagen (resto de entradas fijas en valores buenos)."),
    code("""ds_ = np.linspace(0, 2.5, 26); qs = np.linspace(0, 1, 21)
Z = np.array([[ev.evaluar(d, q, 0.9, 0.05, 0.9)[0] for d in ds_] for q in qs])
plt.figure(figsize=(8, 5)); plt.contourf(ds_, qs, Z, 20, cmap='RdYlGn'); plt.colorbar(label='fiabilidad')
plt.xlabel('distancia a la referencia (m)'); plt.ylabel('calidad de imagen')
plt.axhline(.5, c='k', lw=.5); plt.title('Superficie de la fiabilidad');"""),
    md("## 4.4 Casos de ejemplo"),
    code("""casos = {'clara y lejos': (2.0, .9, .9, .0, .9), 'ajustada (10 cm)': (.1, .9, .9, .0, .9),
         'distancia media': (.5, .9, .85, .1, .9), 'borrosa': (.5, .2, .8, .1, .9),
         'ocluida': (.5, .9, .8, .9, .9), 'mala calibración': (.5, .9, .9, .1, .2)}
for k, v in casos.items():
    f, _ = ev.evaluar(*v); print(f'{k:20s} -> {f:5.1f} ({ev.etiqueta(f)})')"""),
    md("## 4.5 Experimento: fiabilidad en imágenes claras, ajustadas, borrosas u ocluidas\nResultados del "
       "sistema completo sobre imágenes del conjunto de prueba, originales y degradadas artificialmente "
       "(`scripts/evaluar_sistema.py`)."),
    code("""sp = json.load(open(RES / 'sistema_prueba.json', encoding='utf-8'))
rob = sp['robustez']
print(f"{'condición':26s} {'n':>5s} {'calidad':>8s} {'fiabilidad':>10s} {'% dudoso':>9s} {'acc decididas':>14s}")
for k, v in rob.items():
    acc = '—' if v['accuracy_decididas'] is None else f"{v['accuracy_decididas']:.3f}"
    print(f"{k:26s} {v['n']:5d} {v['calidad_media']:8.2f} {v['fiabilidad_media']:10.1f} {v['porcentaje_dudoso']:9.1f} {acc:>14s}")
k = list(rob); plt.figure(figsize=(10, 4)); plt.bar(k, [rob[x]['fiabilidad_media'] for x in k]); plt.xticks(rotation=25); plt.ylabel('fiabilidad media'); plt.tight_layout()
print('\\nPor margen real:')
for k2, v in sp['por_margen'].items(): print(f'  {k2:8s}', v)"""),
])

# ------------------------------------------------------------------ 05
guardar("05_sistema_integrado.ipynb", [
    md("# 5. Sistema integrado\n\nCadena completa sobre imágenes de **partidos de prueba** no vistos en el "
       "entrenamiento: percepción → características → clasificador → reglas + lógica borrosa → imagen anotada."),
    code(CABECERA + """
from ojodehalcon.sistema import OjoDeHalcon
from ojodehalcon import percepcion as P
from ojodehalcon.dataset import entrada_semiautomatica
sis = OjoDeHalcon()
part = json.load(open(RES / 'particion.json', encoding='utf-8'))
anots = [json.load(open(f, encoding='utf-8')) for f in sorted(glob.glob(str(DS / 'anotaciones' / '*.json')))]
prueba = [a for a in anots if str(a['partido']) in part['prueba']]
print(len(prueba), 'imágenes de prueba')"""),
    md("## 5.1 Ejemplos analizados\nSe elige un caso de cada etiqueta de referencia."),
    code("""def analizar(an, ev):
    att = {j['track_id']: j for j in an['jugadores']}[ev['atacante_track_id']]
    img = P.cargar_imagen(DS / an['imagen']); H = np.array(an['homografia'])
    r0 = P.percibir(img, H=H)
    entrada, _ = entrada_semiautomatica(H, an['error_calibracion_m'], att['bbox'], ev['direccion_ataque'],
                                        an['balon']['imagen'] if an.get('balon') else None, r0['balon'])
    return sis.analizar(img, entrada)
vistos = set()
for an in prueba:
    for ev in an['evaluaciones']:
        if ev['etiqueta'] in vistos or (ev['etiqueta'] == 'legal' and ev['s_atacante'] < 0): continue
        vistos.add(ev['etiqueta']); r = analizar(an, ev)
        plt.figure(figsize=(16, 9)); mostrar(r['imagen_anotada'], f"{an['imagen']} | referencia: {ev['etiqueta']} | sistema: {r['decision']}"); plt.show()
        for t in r['explicacion']: print('  -', t)
        print(f"  tiempo: {r['tiempo_s']['total']:.2f}s")
    if len(vistos) == 3: break"""),
    md("## 5.2 Métricas del sistema completo en prueba"),
    code("""sp = json.load(open(RES / 'sistema_prueba.json', encoding='utf-8'))
s = sp['sistema']
print(f"Ejemplos: {sp['n_ejemplos']} de {sp['n_imagenes']} imágenes. Distribución real: {sp['distribucion_real']}")
print(f"Accuracy global (dudoso cuenta como fallo): {s['accuracy_global']:.3f}")
print(f"Accuracy en los casos decididos:           {s['accuracy_decididas']:.3f}")
print(f"% dudoso: {s['porcentaje_dudoso']:.1f}   % no evaluable: {s['porcentaje_no_evaluable']:.1f}")
md_ = s['metricas_decididas']
for c, v in md_['por_clase'].items(): print(f"  {c:15s} precision={v['precision']:.3f} recall={v['recall']:.3f} F1={v['f1']:.3f} (n={v['soporte']})")
print(f"Solo reglas: acc={sp['solo_reglas']['accuracy']:.3f} F1={sp['solo_reglas']['f1_macro']:.3f}")
if sp['solo_clasificador']: print(f"Solo clasificador: acc={sp['solo_clasificador']['accuracy']:.3f} F1={sp['solo_clasificador']['f1_macro']:.3f}")
print(f"Tiempo de percepción por imagen: media {sp['tiempo_percepcion_s']['media']:.2f}s, máx {sp['tiempo_percepcion_s']['max']:.2f}s")
print('\\nPor origen del ejemplo (muestreo regular = distribución natural; minería = fueras de juego y jugadas ajustadas):')
for o, v in sp['por_origen'].items():
    acc_d = '—' if v['accuracy_decididas'] is None else f"{v['accuracy_decididas']:.3f}"
    print(f"  {o:9s} n={v['n']:5d} acc global={v['accuracy_global']:.3f} acc decididas={acc_d} dudoso={v['porcentaje_dudoso']:.1f}%  real={v['distribucion_real']}")
mc = s['matriz_confusion_4']; cm = np.array(mc['valores'])
fig, ax = plt.subplots(figsize=(6, 4)); ax.imshow(cm, cmap='Blues')
ax.set_xticks(range(4), mc['columnas_decision'], rotation=30); ax.set_yticks(range(3), mc['filas_real'])
for i in range(3):
    for j in range(4): ax.text(j, i, cm[i, j], ha='center', va='center')
ax.set_xlabel('decisión del sistema'); ax.set_ylabel('referencia'); plt.tight_layout()"""),
])
