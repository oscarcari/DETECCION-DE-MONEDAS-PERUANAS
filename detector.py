"""
detector.py - Deteccion y clasificacion de monedas peruanas
Metodo: HoughCircles multi-configuracion + votacion + analisis HSV
Sin redes neuronales.

Calibracion experimental (imagenes 4096x3072 redimensionadas a 1400px):
  10c  : r~71px  centro H=18 S=132  anillo H=17 S=138  (dorado puro)
  20c  : r~74px  centro H=18 S=117  anillo H=18 S=118  (dorado puro)
  50c  : r~70px  centro H=14 S=27   anillo H=13 S=30   (plateado puro)
  1sol : r~83px  centro H=25 S=25   anillo H=38 S=24   (plateado puro)
  2sol : r~72px  centro H=15 S=102  anillo H=89 S=70   (bimetalico)
  5sol : r~75px  centro H=17 S=101  anillo H=94 S=55   (bimetalico)
"""

import cv2
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional

# ---------------------------------------------------------------------------
# Definicion de monedas peruanas
# ---------------------------------------------------------------------------
MONEDAS = {
    '10c':    {'label': '10 cen',  'valor': 0.10, 'bgr': (0,   200, 255), 'mm': 20.5},
    '20c':    {'label': '20 cen',  'valor': 0.20, 'bgr': (0,   215, 255), 'mm': 23.0},
    '50c':    {'label': '50 cen',  'valor': 0.50, 'bgr': (200, 200, 200), 'mm': 22.0},
    '1sol':   {'label': '1 Sol',   'valor': 1.00, 'bgr': (230, 230, 230), 'mm': 25.5},
    '2soles': {'label': '2 Soles', 'valor': 2.00, 'bgr': (50,  165, 255), 'mm': 26.5},
    '5soles': {'label': '5 Soles', 'valor': 5.00, 'bgr': (0,   220, 160), 'mm': 30.0},
}

MAX_DIM = 1400   # redimensionar imagenes mayores a este tamano

# ---------------------------------------------------------------------------
# Estructuras de datos
# ---------------------------------------------------------------------------

@dataclass
class Moneda:
    x: int
    y: int
    radio: int
    tipo: str
    valor: float

    @property
    def label(self):
        return MONEDAS[self.tipo]['label']


@dataclass
class Resultado:
    monedas: List[Moneda]
    total: float
    conteo: Dict[str, int]
    img_resultado: np.ndarray


# ---------------------------------------------------------------------------
# 1. PREPROCESAMIENTO
# ---------------------------------------------------------------------------

def _preprocesar(img: np.ndarray):
    """CLAHE + multiples variantes de blur para robustez."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    b9  = cv2.GaussianBlur(gray, (9,  9),  2)
    b15 = cv2.GaussianBlur(gray, (15, 15), 3)
    bil = cv2.bilateralFilter(gray, 9, 75, 75)
    return gray, b9, b15, bil


# ---------------------------------------------------------------------------
# 2. DETECCION ROBUSTA POR VOTACION
# ---------------------------------------------------------------------------
# Justificacion de parametros:
#   rmin = 5% dim_min  (moneda mas pequena ~5% del lado corto)
#   rmax = 9.5% dim_min (moneda mas grande ~9.5%; filtra artefactos >100px)
#   Cada parametro p2 diferente: captura monedas de distintas reflectividades
#   min_votes = 3: un circulo debe aparecer en >=3 configs para ser valido
#   overlap = 0.65: dos circulos se "fusionan" si sus centros estan < 65% de
#             la suma de sus radios (elimina detecciones duplicadas)


def detectar_circulos(img: np.ndarray,
                      min_votes: int = 3) -> List[Tuple[int, int, int]]:
    """
    Detecta monedas combinando multiples llamadas a HoughCircles y
    contornos circulares.  Solo conserva posiciones con >= min_votes
    detecciones concordantes (votacion por cluster).

    Retorna lista de (cx, cy, radio).
    """
    h, w = img.shape[:2]
    dim_min = min(h, w)

    rmin       = max(int(dim_min * 0.050), 20)
    rmax       = int(dim_min * 0.095)
    mdist_std  = int(dim_min * 0.085)   # distancia minima entre centros (estandar)
    mdist_tght = int(dim_min * 0.060)   # distancia minima reducida (monedas juntas)

    gray, b9, b15, bil = _preprocesar(img)

    # 10 configuraciones: 7 estandar + 3 con minDist reducido
    configs = [
        (b9,  mdist_std,  60, 28),
        (b9,  mdist_std,  70, 23),
        (b9,  mdist_std,  50, 20),
        (b15, mdist_std,  60, 26),
        (b15, mdist_std,  50, 22),
        (bil, mdist_std,  60, 25),
        (bil, mdist_std,  70, 20),
        (b9,  mdist_tght, 60, 30),  # monedas muy proximas
        (b15, mdist_tght, 60, 28),
        (bil, mdist_tght, 60, 27),
    ]

    all_raw: List[Tuple[int, int, int]] = []

    for blur, mdist, p1, p2 in configs:
        c = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=1,
                             minDist=mdist, param1=p1, param2=p2,
                             minRadius=rmin, maxRadius=rmax)
        if c is not None:
            for ci in c[0]:
                all_raw.append((int(ci[0]), int(ci[1]), int(ci[2])))

    # Fallback: contornos circulares (oclusiones parciales)
    for block, offset in [(51, 10), (31, 12)]:
        thresh = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, block, offset)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, k)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN,  k)
        cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        for cnt in cnts:
            area  = cv2.contourArea(cnt)
            perim = cv2.arcLength(cnt, True)
            if area < np.pi * rmin**2 * 0.5 or perim == 0:
                continue
            if 4 * np.pi * area / perim**2 < 0.65:  # circularidad minima
                continue
            (cx, cy), r = cv2.minEnclosingCircle(cnt)
            r = int(r)
            if rmin <= r <= rmax:
                all_raw.append((int(cx), int(cy), r))

    if not all_raw:
        return []

    return _votar_nms(all_raw, min_votes)


def _votar_nms(raw: List[Tuple[int, int, int]],
               min_votes: int) -> List[Tuple[int, int, int]]:
    """
    Agrupa detecciones solapadas en clusters (votacion).
    Conserva solo clusters con >= min_votes detecciones.
    Retorna el centroide mediano de cada cluster aprobado.
    """
    arr  = np.array(raw, dtype=float)
    used = np.zeros(len(arr), dtype=bool)
    clusters = []

    for i in range(len(arr)):
        if used[i]:
            continue
        x1, y1, r1 = arr[i]
        cl = [i]
        used[i] = True
        for j in range(i + 1, len(arr)):
            if used[j]:
                continue
            x2, y2, r2 = arr[j]
            dist = np.sqrt((x1 - x2)**2 + (y1 - y2)**2)
            if dist < (r1 + r2) * 0.65:
                cl.append(j)
                used[j] = True
        clusters.append(cl)

    result = []
    for cl in clusters:
        if len(cl) < min_votes:
            continue
        pts = arr[cl]
        result.append((
            int(np.median(pts[:, 0])),
            int(np.median(pts[:, 1])),
            int(np.median(pts[:, 2])),
        ))
    return result


# ---------------------------------------------------------------------------
# 3. ANALISIS DE COLOR HSV
# ---------------------------------------------------------------------------
# Umbrales derivados de calibracion experimental:
#   Dorado puro (10c,20c): cG~0.95, rG~0.96  (ambas zonas muy doradas)
#   Plateado puro (50c,1sol): cS<30, rS<30    (baja saturacion)
#   Bimetalico (2sol,5sol): cG~0.90, rG~0.08-0.19
#     -> el anillo NO es dorado (solo el centro lo es)
#
# Discriminador principal para bimetalico vs dorado:
#   rG (fraccion de pixels dorados en anillo):
#     10c/20c: rG~0.96   |   2sol/5sol: rG~0.08-0.19
#   Umbral rG > 0.50 -> dorado puro; rG < 0.40 -> bimetalico

_H_LO, _H_HI   = 8, 45      # rango hue dorado (OpenCV 0-180)
_S_GOLD         = 80         # saturacion minima para "dorado"
_S_SILVER       = 55         # saturacion maxima para "plateado"
_RG_GOLD        = 0.50       # fraccion minima de pixels dorados en anillo -> moneda dorada pura
_RG_BIMET       = 0.40       # fraccion maxima de pixels dorados en anillo -> bimetalico


def _region_stats(img_hsv: np.ndarray,
                  cx: int, cy: int, r: int,
                  r_in: float, r_out: float):
    """Media de H, S, V en la region anular [r_in*r, r_out*r]."""
    h, w = img_hsv.shape[:2]
    yg, xg = np.ogrid[:h, :w]
    dist  = np.sqrt((xg - cx)**2 + (yg - cy)**2)
    mask  = (dist >= r * r_in) & (dist < r * r_out)
    px    = img_hsv[mask]
    if len(px) == 0:
        return 0.0, 0.0, 0.0
    return (float(np.mean(px[:, 0])),
            float(np.mean(px[:, 1])),
            float(np.mean(px[:, 2])))


def _gold_frac(img_hsv: np.ndarray,
               cx: int, cy: int, r: int,
               r_in: float, r_out: float) -> float:
    """Fraccion de pixeles 'dorados' en la region (0-1)."""
    h, w = img_hsv.shape[:2]
    yg, xg = np.ogrid[:h, :w]
    dist = np.sqrt((xg - cx)**2 + (yg - cy)**2)
    mask = (dist >= r * r_in) & (dist < r * r_out)
    px   = img_hsv[mask]
    if len(px) < 5:
        return 0.0
    hv, sv = px[:, 0].astype(float), px[:, 1].astype(float)
    return float(np.sum((_H_LO <= hv) & (hv <= _H_HI) & (sv >= _S_GOLD))) / len(px)


def clasificar_color(img_hsv: np.ndarray,
                     cx: int, cy: int, r: int) -> str:
    """
    Clasifica la moneda segun color HSV.
    Retorna: 'gold' | 'silver' | 'bimetalico'
    """
    _, cS, _ = _region_stats(img_hsv, cx, cy, r, 0.00, 0.50)  # centro
    _, rS, _ = _region_stats(img_hsv, cx, cy, r, 0.62, 0.90)  # anillo
    cG = _gold_frac(img_hsv, cx, cy, r, 0.00, 0.50)

    rG = _gold_frac(img_hsv, cx, cy, r, 0.62, 0.90)

    # Dorado puro: AMBAS zonas (centro y anillo) tienen alta fraccion dorada
    # 10c/20c tienen rG~0.96; bimetalicos tienen rG~0.08-0.19
    if cG > 0.50 and rG > _RG_GOLD:
        return 'gold'

    # Plateado puro: baja saturacion en ambas zonas
    if cS < _S_SILVER and rS < _S_SILVER:
        return 'silver'

    # Bimetalico: centro dorado pero anillo con baja fraccion dorada
    if cG > 0.40 and rG < _RG_BIMET:
        return 'bimetalico'

    # Fallback por saturacion media
    return 'gold' if (cS + rS) / 2 > 68 else 'silver'



# ---------------------------------------------------------------------------
# 4. CLASIFICACION POR TAMANO DENTRO DEL GRUPO
# ---------------------------------------------------------------------------
# Ratios fisicos diametro:  20c/10c=1.122  1sol/50c=1.159  5sol/2sol=1.132
# K-means detecta estos 2 grupos cuando hay multiples tipos.
# Umbrales r/dim_min calibrados (imagenes ~1400x1050, dim_min=1050):
#   10c: 0.0676  20c: 0.0705  -> umbral 0.069
#   50c: 0.0667  1sol:0.0790  -> umbral 0.073
#   2sol:0.066-0.069  5sol:0.074-0.076  -> umbral 0.071

_UMBRAL_ORO   = 0.069   # r/dim_min >= umbral -> 20c
_UMBRAL_PLATA = 0.073   # r/dim_min >= umbral -> 1sol
_UMBRAL_BIMET = 0.071   # r/dim_min >= umbral -> 5sol (verificado empiricamente)


def _clasificar_grupo(grupo: List[dict],
                      tipo_chico: str, tipo_grande: str,
                      dim_min: int, umbral_img: float) -> List[str]:
    """
    Clasifica monedas de un mismo grupo de color en 2 tipos por tamano.
    - Multiples monedas: k-means con k=2
    - Moneda unica: umbral r/dim_min calibrado
    """
    if not grupo:
        return []

    radios = [m['r'] for m in grupo]

    # --- Caso moneda unica ---
    if len(radios) == 1:
        tipo = tipo_grande if radios[0] / dim_min >= umbral_img else tipo_chico
        return [tipo]

    # --- K-means k=2 ---
    arr  = np.array(radios, dtype=np.float32).reshape(-1, 1)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.1)
    try:
        _, labels, centers = cv2.kmeans(
            arr, 2, None, crit, 10, cv2.KMEANS_RANDOM_CENTERS)
    except Exception:
        return [tipo_chico] * len(grupo)

    c0, c1   = float(centers[0][0]), float(centers[1][0])
    ratio    = max(c0, c1) / (min(c0, c1) + 1e-6)

    if ratio < 1.07:
        # Sin diferencia significativa -> usar umbral de imagen
        r_med = float(np.median(radios))
        tipo  = tipo_grande if r_med / dim_min >= umbral_img else tipo_chico
        return [tipo] * len(grupo)

    lbl_grande = 0 if c0 > c1 else 1
    return [tipo_grande if lbl == lbl_grande else tipo_chico
            for lbl in labels.flatten()]


def _clasificar_bimetalico(grupo: List[dict],
                           img_hsv: np.ndarray,
                           dim_min: int) -> List[str]:
    """
    Clasifica monedas bimetalicas en 2sol vs 5sol.
    Metodo: umbral absoluto r/dim_min > 0.071 -> 5sol (calibrado empiricamente).
    5sol (30mm) es fisicamente 1.13x mayor que 2sol (26.5mm), lo que se
    refleja en pixeles: 2sol r~69-72, 5sol r~76-80 en imagenes de 1400px.
    Umbral r/dim_min = 0.071 separa ambos grupos de forma robusta.
    """
    return [
        '5soles' if m['r'] / dim_min >= _UMBRAL_BIMET else '2soles'
        for m in grupo
    ]


# ---------------------------------------------------------------------------
# 5. PIPELINE PRINCIPAL
# ---------------------------------------------------------------------------

def procesar_imagen(img_bgr: np.ndarray) -> Resultado:
    """
    Pipeline completo de deteccion y clasificacion.
    1. HoughCircles multi-config + votacion -> circulos robustos
    2. Analisis HSV -> gold / silver / bimetalico
    3. K-means por tamano dentro de cada grupo -> tipo de moneda
    4. Dibujar resultado con contornos, tipo y total
    """
    h, w = img_bgr.shape[:2]
    dim_min  = min(h, w)
    img_hsv  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    circulos = detectar_circulos(img_bgr)

    # Agrupar por color
    grupos: Dict[str, List[dict]] = {
        'gold': [], 'silver': [], 'bimetalico': []
    }
    for cx, cy, r in circulos:
        color = clasificar_color(img_hsv, cx, cy, r)
        grupos[color].append({'cx': cx, 'cy': cy, 'r': r})

    monedas: List[Moneda] = []

    # Doradas: 10c vs 20c
    tipos = _clasificar_grupo(grupos['gold'], '10c', '20c',
                               dim_min, _UMBRAL_ORO)
    for m, t in zip(grupos['gold'], tipos):
        monedas.append(Moneda(m['cx'], m['cy'], m['r'],
                               t, MONEDAS[t]['valor']))

    # Plateadas: 50c vs 1sol
    tipos = _clasificar_grupo(grupos['silver'], '50c', '1sol',
                               dim_min, _UMBRAL_PLATA)
    for m, t in zip(grupos['silver'], tipos):
        monedas.append(Moneda(m['cx'], m['cy'], m['r'],
                               t, MONEDAS[t]['valor']))

    # Bimetalicas: 2soles vs 5soles
    tipos = _clasificar_bimetalico(grupos['bimetalico'], img_hsv, dim_min)
    for m, t in zip(grupos['bimetalico'], tipos):
        monedas.append(Moneda(m['cx'], m['cy'], m['r'],
                               t, MONEDAS[t]['valor']))

    total  = round(sum(m.valor for m in monedas), 2)
    conteo = {k: 0 for k in MONEDAS}
    for m in monedas:
        conteo[m.tipo] += 1

    img_out = _dibujar(img_bgr.copy(), monedas, total)

    return Resultado(monedas=monedas, total=total,
                     conteo=conteo, img_resultado=img_out)


# ---------------------------------------------------------------------------
# 6. VISUALIZACION
# ---------------------------------------------------------------------------

def _dibujar(img: np.ndarray,
             monedas: List[Moneda],
             total: float) -> np.ndarray:
    """Dibuja contornos, centroides, etiquetas y total."""
    h, w = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    for m in monedas:
        color = MONEDAS[m.tipo]['bgr']
        cx, cy, r = m.x, m.y, m.radio

        # Contorno circular
        grosor = max(2, r // 25)
        cv2.circle(img, (cx, cy), r, color, grosor)
        # Centroide
        cv2.circle(img, (cx, cy), max(4, r // 15), color, -1)

        # Etiqueta: tipo + valor
        sc = max(0.38, min(0.88, r / 75.0))
        th = max(1, int(r / 48))
        lineas = [MONEDAS[m.tipo]['label'],
                  f"S/{MONEDAS[m.tipo]['valor']:.2f}"]

        alto_total = sum(cv2.getTextSize(l, font, sc, th)[0][1] + 4
                         for l in lineas)
        y_cur = cy - alto_total // 2

        for linea in lineas:
            (tw, t_h), _ = cv2.getTextSize(linea, font, sc, th)
            xo = cx - tw // 2
            yo = y_cur + t_h
            pad = 3
            # Fondo semitransparente
            y1c = max(0, yo - t_h - pad)
            y2c = min(h, yo + pad)
            x1c = max(0, xo - pad)
            x2c = min(w, xo + tw + pad)
            sub = img[y1c:y2c, x1c:x2c]
            if sub.size > 0:
                overlay = sub.copy()
                overlay[:] = (0, 0, 0)
                cv2.addWeighted(overlay, 0.55, sub, 0.45, 0, sub)
                img[y1c:y2c, x1c:x2c] = sub
            cv2.putText(img, linea, (xo, yo), font, sc,
                        color, th, cv2.LINE_AA)
            y_cur = yo + 4

    # Barra de total en la parte inferior
    bar = max(45, int(h * 0.065))
    overlay = img[h - bar:h, :].copy()
    overlay[:] = (15, 15, 15)
    cv2.addWeighted(overlay, 0.82, img[h - bar:h, :], 0.18, 0,
                    img[h - bar:h, :])

    txt = f"Monedas: {len(monedas)}   |   TOTAL: S/ {total:.2f}"
    fs = min(1.1, w / 900.0)
    (tw, _), _ = cv2.getTextSize(txt, font, fs, 2)
    cv2.putText(img, txt, ((w - tw) // 2, h - bar // 5),
                font, fs, (0, 245, 130), 2, cv2.LINE_AA)

    return img


# ---------------------------------------------------------------------------
# 7. ENTRADA DESDE ARCHIVO
# ---------------------------------------------------------------------------

def procesar_archivo(ruta: str) -> Optional[Resultado]:
    """Carga, redimensiona si es necesario y procesa la imagen."""
    img = cv2.imread(ruta)
    if img is None:
        return None

    h, w = img.shape[:2]
    if max(h, w) > MAX_DIM:
        scale = MAX_DIM / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)),
                         interpolation=cv2.INTER_AREA)

    return procesar_imagen(img)
