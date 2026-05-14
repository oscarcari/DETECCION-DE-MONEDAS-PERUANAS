"""
app.py - Flask: deteccion de monedas peruanas + evaluacion del dataset
Rutas:
  GET  /           -> pagina de deteccion individual
  POST /api/detect -> sube imagen, retorna JSON con resultado
  GET  /api/evaluar -> procesa todas las imagenes del dataset
  GET  /dataset    -> herramienta de construccion del dataset
  POST /upload     -> guarda imagen en el dataset (herramienta original)
"""

import os
import base64
import math
import pandas as pd
import cv2
import numpy as np
from pathlib import Path
from flask import Flask, request, jsonify, render_template, send_from_directory

import detector as det

# ---------------------------------------------------------------------------
# Configuracion
# ---------------------------------------------------------------------------
BASE_DIR   = Path(__file__).parent
RAW_DIR    = BASE_DIR / 'dataset' / 'raw'
CSV_PATH   = BASE_DIR / 'dataset' / 'evaluacion.csv'
UPLOAD_DIR = BASE_DIR / 'dataset' / 'raw'
ALLOWED    = {'.jpg', '.jpeg', '.png'}

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 20 * 1024 * 1024   # 20 MB


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------

def img_to_b64(img_bgr: np.ndarray) -> str:
    """Convierte imagen BGR a cadena base64 (JPEG)."""
    _, buf = cv2.imencode('.jpg', img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return base64.b64encode(buf).decode('utf-8')


def siguiente_nombre() -> str:
    """Genera el siguiente nombre imagen_XX.jpg para el dataset."""
    existentes = list(RAW_DIR.glob('imagen_*.jpg'))
    nums = []
    for p in existentes:
        try:
            nums.append(int(p.stem.split('_')[1]))
        except (IndexError, ValueError):
            pass
    siguiente = (max(nums) + 1) if nums else 1
    return f'imagen_{siguiente:02d}.jpg'


# ---------------------------------------------------------------------------
# Rutas principales
# ---------------------------------------------------------------------------

@app.route('/')
def index():
    return render_template('detector.html')


@app.route('/dataset')
def dataset_builder():
    return render_template('index.html')


# ---------------------------------------------------------------------------
# API: deteccion de una imagen
# ---------------------------------------------------------------------------

@app.route('/api/detect', methods=['POST'])
def api_detect():
    if 'image' not in request.files:
        return jsonify({'ok': False, 'error': 'Sin imagen'}), 400

    archivo = request.files['image']
    if not archivo.filename:
        return jsonify({'ok': False, 'error': 'Nombre vacio'}), 400

    ext = Path(archivo.filename).suffix.lower()
    if ext not in ALLOWED:
        return jsonify({'ok': False, 'error': 'Formato no soportado'}), 400

    # Leer imagen directamente desde memoria
    data = np.frombuffer(archivo.read(), dtype=np.uint8)
    img  = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        return jsonify({'ok': False, 'error': 'No se pudo decodificar la imagen'}), 400

    # Redimensionar si es muy grande
    h, w = img.shape[:2]
    if max(h, w) > det.MAX_DIM:
        scale = det.MAX_DIM / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)),
                         interpolation=cv2.INTER_AREA)

    resultado = det.procesar_imagen(img)

    # Serializar conteo para JSON
    conteo_list = [
        {'tipo': k, 'label': det.MONEDAS[k]['label'],
         'valor': det.MONEDAS[k]['valor'], 'cantidad': v}
        for k, v in resultado.conteo.items() if v > 0
    ]

    return jsonify({
        'ok':      True,
        'total':   resultado.total,
        'n_monedas': len(resultado.monedas),
        'conteo':  conteo_list,
        'imagen':  img_to_b64(resultado.img_resultado),
    })


# ---------------------------------------------------------------------------
# API: evaluacion del dataset completo
# ---------------------------------------------------------------------------

@app.route('/api/evaluar')
def api_evaluar():
    if not CSV_PATH.exists():
        return jsonify({'ok': False, 'error': 'CSV no encontrado'}), 404

    df_real = pd.read_csv(CSV_PATH)
    filas = []
    totales_reales     = []
    totales_detectados = []

    for _, row in df_real.iterrows():
        fname = str(row['Imagen'])
        ruta  = RAW_DIR / fname

        total_real = float(row['Total_Real'])

        if not ruta.exists():
            filas.append({
                'imagen': fname, 'total_real': total_real,
                'total_detectado': None, 'error_abs': None,
                'error_pct': None, 'n_monedas': None, 'status': 'no_encontrada',
            })
            continue

        res = det.procesar_archivo(str(ruta))
        if res is None:
            filas.append({
                'imagen': fname, 'total_real': total_real,
                'total_detectado': None, 'error_abs': None,
                'error_pct': None, 'n_monedas': None, 'status': 'error_lectura',
            })
            continue

        td  = res.total
        err = abs(total_real - td)
        pct = (err / total_real * 100) if total_real > 0 else 0.0

        filas.append({
            'imagen': fname,
            'total_real': round(total_real, 2),
            'total_detectado': round(td, 2),
            'error_abs': round(err, 2),
            'error_pct': round(pct, 1),
            'n_monedas': len(res.monedas),
            'status': 'ok',
        })
        totales_reales.append(total_real)
        totales_detectados.append(td)

    # Metricas globales
    errores = [abs(r - d)
               for r, d in zip(totales_reales, totales_detectados)]
    mae  = round(float(np.mean(errores)), 3) if errores else None
    rmse = round(float(np.sqrt(np.mean([e**2 for e in errores]))), 3) if errores else None
    pcts = [(abs(r - d) / r * 100) if r > 0 else 0
            for r, d in zip(totales_reales, totales_detectados)]
    mape = round(float(np.mean(pcts)), 2) if pcts else None

    procesadas = sum(1 for f in filas if f['status'] == 'ok')
    exactas    = sum(1 for f in filas
                     if f['status'] == 'ok' and f['error_abs'] == 0.0)

    return jsonify({
        'ok': True,
        'filas': filas,
        'resumen': {
            'total_imagenes': len(filas),
            'procesadas': procesadas,
            'exactas': exactas,
            'pct_exactas': round(exactas / procesadas * 100, 1) if procesadas else 0,
            'mae':  mae,
            'rmse': rmse,
            'mape': mape,
        }
    })


# ---------------------------------------------------------------------------
# API: imagen anotada de una imagen del dataset
# ---------------------------------------------------------------------------

@app.route('/api/imagen_resultado/<nombre>')
def imagen_resultado(nombre):
    ruta = RAW_DIR / nombre
    if not ruta.exists():
        return jsonify({'ok': False, 'error': 'No encontrada'}), 404

    res = det.procesar_archivo(str(ruta))
    if res is None:
        return jsonify({'ok': False, 'error': 'Error procesando imagen'}), 500

    return jsonify({
        'ok': True,
        'imagen': img_to_b64(res.img_resultado),
        'total': res.total,
        'n_monedas': len(res.monedas),
        'conteo': [
            {'tipo': k, 'label': det.MONEDAS[k]['label'],
             'valor': det.MONEDAS[k]['valor'], 'cantidad': v}
            for k, v in res.conteo.items() if v > 0
        ]
    })


# ---------------------------------------------------------------------------
# Ruta original: guardar imagen en el dataset
# ---------------------------------------------------------------------------

@app.route('/upload', methods=['POST'])
def upload():
    if 'image' not in request.files:
        return jsonify({'success': False, 'message': 'Sin imagen'}), 400

    archivo = request.files['image']
    ext = Path(archivo.filename).suffix.lower()
    if ext not in ALLOWED:
        return jsonify({'success': False, 'message': 'Formato no soportado'}), 400

    nombre = siguiente_nombre()
    ruta   = UPLOAD_DIR / nombre
    archivo.save(str(ruta))

    # Actualizar CSV con los conteos reales ingresados
    try:
        c10 = int(request.form.get('c10', 0))
        c20 = int(request.form.get('c20', 0))
        c50 = int(request.form.get('c50', 0))
        s1  = int(request.form.get('s1',  0))
        s2  = int(request.form.get('s2',  0))
        s5  = int(request.form.get('s5',  0))
        total = round(c10*0.10 + c20*0.20 + c50*0.50 +
                      s1*1.00  + s2*2.00  + s5*5.00, 2)

        fila = {
            'Imagen': nombre,
            '10c_Real': c10, '20c_Real': c20, '50c_Real': c50,
            '1sol_Real': s1, '2soles_Real': s2, '5soles_Real': s5,
            'Total_Real': total,
            'Total_Detectado': '', 'Error': ''
        }

        if CSV_PATH.exists():
            df = pd.read_csv(CSV_PATH)
            nueva = pd.DataFrame([fila])
            df = pd.concat([df, nueva], ignore_index=True)
        else:
            df = pd.DataFrame([fila])
        df.to_csv(CSV_PATH, index=False)

    except Exception as e:
        print(f'Error actualizando CSV: {e}')

    return jsonify({'success': True, 'filename': nombre})


# ---------------------------------------------------------------------------
# Servir archivos del dataset (para previsualizacion)
# ---------------------------------------------------------------------------

@app.route('/raw/<nombre>')
def raw_image(nombre):
    return send_from_directory(str(RAW_DIR), nombre)


# ---------------------------------------------------------------------------

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
