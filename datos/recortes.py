"""Preparación de datos (parte 2): nuScenes + objetos.csv -> recortes.npy

Por cada objeto de objetos.csv busca la cámara donde mejor se ve, proyecta su caja 3D
sobre la foto, recorta un cuadrado alrededor y lo reduce a TAMAÑO x TAMAÑO píxeles.

Se corre UNA sola vez, después de preparar.py. Requiere numpy y Pillow
(datos/requirements.txt).

Salidas (en --salida):
    recortes.npy        arreglo uint8 de forma (N, TAMAÑO, TAMAÑO, 3), RGB
    recortes_meta.csv   una fila por recorte, en el mismo orden: etiqueta, partición, etc.
    muestra_recortes.png  mosaico de ejemplo para revisar a ojo
    manifiesto.json     se le agregan el hash y los conteos de los recortes

Uso:
    python datos/recortes.py --nuscenes RUTA/v1.0-mini --salida datos/salida
"""

import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter

import numpy as np
from PIL import Image

CAMARAS = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
           "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"]

# Número de clase de cada grupo (el grupo viene de objetos.csv).
ETIQUETAS = {"vehiculo": 0, "peaton": 1, "otros": 2}


# ---------------------------------------------------------------- geometría

def matriz_rotacion(q):
    """Cuaternión [w, x, y, z] de nuScenes -> matriz de rotación 3x3."""
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def esquinas_globales(ann):
    """Las 8 esquinas de la caja 3D del objeto, en coordenadas del mundo (3 x 8).

    nuScenes da el centro, el tamaño [ancho, largo, alto] y la orientación. El largo va
    sobre el eje x del objeto y el ancho sobre el eje y (igual que nuscenes-devkit).
    """
    ancho, largo, alto = ann["size"]
    x = largo / 2 * np.array([1, 1, 1, 1, -1, -1, -1, -1])
    y = ancho / 2 * np.array([1, -1, -1, 1, 1, -1, -1, 1])
    z = alto / 2 * np.array([1, 1, -1, -1, 1, 1, -1, -1])
    return matriz_rotacion(ann["rotation"]) @ np.vstack([x, y, z]) + np.array(ann["translation"])[:, None]


def caja_en_imagen(puntos_mundo, camara):
    """Proyecta puntos del mundo sobre la foto de una cámara.

    Cadena de transformaciones: mundo -> vehículo (ego_pose) -> cámara (calibración)
    -> píxeles (matriz intrínseca K). Devuelve el rectángulo 2D (x0, y0, x1, y1) que
    encierra la caja, o None si parte de la caja queda detrás de la cámara.
    """
    p = matriz_rotacion(camara["ego_rot"]).T @ (puntos_mundo - camara["ego_pos"][:, None])
    p = matriz_rotacion(camara["cal_rot"]).T @ (p - camara["cal_pos"][:, None])
    if np.any(p[2] < 0.1):  # profundidad: alguna esquina está detrás de la cámara
        return None
    uv = camara["K"] @ p
    uv = uv[:2] / uv[2]
    return uv[0].min(), uv[1].min(), uv[0].max(), uv[1].max()


def mejor_camara(esquinas, camaras, fraccion_min):
    """Elige la cámara donde la caja se ve más grande (área dentro de la foto).

    Descarta las cámaras donde menos de `fraccion_min` del rectángulo cae dentro de la foto.
    Devuelve (nombre_camara, rectangulo_recortado_a_la_foto) o (None, None).
    """
    mejor, mejor_area = (None, None), 0.0
    for nombre, cam in camaras.items():
        caja = caja_en_imagen(esquinas, cam)
        if caja is None:
            continue
        x0, y0, x1, y1 = caja
        area_total = (x1 - x0) * (y1 - y0)
        cx0, cy0 = max(x0, 0), max(y0, 0)
        cx1, cy1 = min(x1, cam["ancho"]), min(y1, cam["alto"])
        if cx1 <= cx0 or cy1 <= cy0 or area_total <= 0:
            continue
        area_dentro = (cx1 - cx0) * (cy1 - cy0)
        if area_dentro / area_total >= fraccion_min and area_dentro > mejor_area:
            mejor, mejor_area = (nombre, (cx0, cy0, cx1, cy1)), area_dentro
    return mejor


def recortar(imagen, caja, tamano):
    """Recorte cuadrado centrado en la caja, reducido a tamano x tamano.

    Es cuadrado para no deformar el objeto. Si el cuadrado se sale de la foto, Pillow
    rellena con negro.
    """
    x0, y0, x1, y1 = caja
    lado = max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    cuadro = tuple(int(round(v)) for v in (cx - lado / 2, cy - lado / 2, cx + lado / 2, cy + lado / 2))
    return np.asarray(imagen.crop(cuadro).resize((tamano, tamano), Image.BILINEAR), dtype=np.uint8)


# ---------------------------------------------------------------- utilidades

def cargar(dir_meta, nombre):
    with open(os.path.join(dir_meta, nombre + ".json"), encoding="utf-8") as f:
        return json.load(f)


def sha256(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def reemplazar_atomico(ruta, escribir, modo="w"):
    """Escribe en un temporal y lo renombra: nadie ve un archivo a medias."""
    tmp = ruta + ".tmp"
    kwargs = {"encoding": "utf-8", "newline": ""} if modo == "w" else {}
    with open(tmp, modo, **kwargs) as f:
        escribir(f)
    os.replace(tmp, ruta)


def guardar_mosaico(recortes, meta, ruta, por_grupo=12):
    """Una fila de ejemplos por grupo, para revisar a ojo que los recortes tienen sentido."""
    filas = []
    for grupo in ETIQUETAS:
        idx = [i for i, m in enumerate(meta) if m["grupo"] == grupo]
        idx = idx[:: max(1, len(idx) // por_grupo)][:por_grupo]  # repartidos por todo el conjunto
        fila = [recortes[i] for i in idx] + [np.zeros_like(recortes[0])] * (por_grupo - len(idx))
        filas.append(np.concatenate(fila, axis=1))
    Image.fromarray(np.concatenate(filas, axis=0)).resize(
        (filas[0].shape[1] * 2, len(filas) * recortes.shape[1] * 2), Image.NEAREST).save(ruta)


# ---------------------------------------------------------------- principal

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nuscenes", required=True, help="carpeta raíz de nuScenes (contiene samples/ y v1.0-mini/)")
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--salida", default=os.path.join(os.path.dirname(__file__), "salida"))
    ap.add_argument("--tamano", type=int, default=64, help="lado del recorte en píxeles")
    ap.add_argument("--min-lado", type=int, default=16,
                    help="descarta objetos que en la foto miden menos de esto (px): no se distingue nada")
    ap.add_argument("--fraccion-min", type=float, default=0.5,
                    help="fracción mínima de la caja que debe caer dentro de la foto")
    args = ap.parse_args()

    ruta_objetos = os.path.join(args.salida, "objetos.csv")
    if not os.path.exists(ruta_objetos):
        sys.exit("ERROR: primero corre datos/preparar.py (falta objetos.csv)")
    with open(ruta_objetos, encoding="utf-8") as f:
        objetos = list(csv.DictReader(f))  # ya viene en orden fijo

    dir_meta = os.path.join(args.nuscenes, args.version)
    print(f"Leyendo tablas de {dir_meta} ...")
    anotaciones = {a["token"]: a for a in cargar(dir_meta, "sample_annotation")}
    ego = {e["token"]: e for e in cargar(dir_meta, "ego_pose")}
    calib = {c["token"]: c for c in cargar(dir_meta, "calibrated_sensor")}

    # Para cada sample, los datos de sus 6 cámaras (foto, posición del vehículo y calibración).
    camaras_de = {}
    for sd in cargar(dir_meta, "sample_data"):
        if not sd["is_key_frame"]:
            continue
        canal = sd["filename"].split("/")[1]
        if canal not in CAMARAS:
            continue
        e, c = ego[sd["ego_pose_token"]], calib[sd["calibrated_sensor_token"]]
        camaras_de.setdefault(sd["sample_token"], {})[canal] = {
            "archivo": os.path.join(args.nuscenes, sd["filename"]),
            "ancho": sd["width"], "alto": sd["height"],
            "ego_pos": np.array(e["translation"]), "ego_rot": e["rotation"],
            "cal_pos": np.array(c["translation"]), "cal_rot": c["rotation"],
            "K": np.array(c["camera_intrinsic"]),
        }

    recortes, meta, descartes = [], [], Counter()
    sample_actual, fotos = None, {}
    for i, obj in enumerate(objetos):
        if obj["sample_token"] != sample_actual:  # objetos.csv viene agrupado por sample
            sample_actual, fotos = obj["sample_token"], {}
        camaras = camaras_de[obj["sample_token"]]
        nombre, caja = mejor_camara(esquinas_globales(anotaciones[obj["anotacion_token"]]),
                                    camaras, args.fraccion_min)
        if nombre is None:
            descartes["no_se_ve_en_ninguna_camara"] += 1
            continue
        lado_px = max(caja[2] - caja[0], caja[3] - caja[1])
        if lado_px < args.min_lado:
            descartes["muy_pequeno"] += 1
            continue
        if nombre not in fotos:
            fotos[nombre] = Image.open(camaras[nombre]["archivo"]).convert("RGB")
        recortes.append(recortar(fotos[nombre], caja, args.tamano))
        meta.append({
            "indice": len(meta),
            "anotacion_token": obj["anotacion_token"],
            "escena": obj["escena"],
            "particion": obj["particion"],
            "grupo": obj["grupo"],
            "etiqueta": ETIQUETAS[obj["grupo"]],
            "camara": nombre,
            "visibilidad": obj["visibilidad"],
            "lado_px": round(lado_px, 1),
        })
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{len(objetos)} objetos procesados, {len(recortes)} recortes")

    recortes = np.stack(recortes)

    ruta_npy = os.path.join(args.salida, "recortes.npy")
    reemplazar_atomico(ruta_npy, lambda f: np.save(f, recortes), modo="wb")

    def escribir_meta(f):
        w = csv.DictWriter(f, fieldnames=list(meta[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(meta)

    ruta_meta = os.path.join(args.salida, "recortes_meta.csv")
    reemplazar_atomico(ruta_meta, escribir_meta)
    guardar_mosaico(recortes, meta, os.path.join(args.salida, "muestra_recortes.png"))

    # Se agrega al manifiesto de preparar.py: la "versión de los datos" incluye ambos archivos.
    ruta_manifiesto = os.path.join(args.salida, "manifiesto.json")
    with open(ruta_manifiesto, encoding="utf-8") as f:
        manifiesto = json.load(f)
    manifiesto["recortes"] = {
        "recortes_npy_sha256": sha256(ruta_npy),
        "recortes_meta_sha256": sha256(ruta_meta),
        "forma": list(recortes.shape),
        "etiquetas": ETIQUETAS,
        "parametros": {"tamano": args.tamano, "min_lado": args.min_lado, "fraccion_min": args.fraccion_min},
        "por_particion": dict(Counter(m["particion"] for m in meta)),
        "por_grupo": dict(Counter(m["grupo"] for m in meta)),
        "descartados": dict(descartes),
    }
    reemplazar_atomico(ruta_manifiesto, lambda f: json.dump(manifiesto, f, indent=2, ensure_ascii=False))

    print(f"OK: {ruta_npy} {recortes.shape} ({recortes.nbytes / 1e6:.0f} MB)")
    print(json.dumps(manifiesto["recortes"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
