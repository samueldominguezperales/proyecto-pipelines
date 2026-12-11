"""Preparación de datos: nuScenes -> objetos.csv

Se corre UNA sola vez, antes de medir. Los nodos nunca leen nuScenes directamente:
solo reciben objetos.csv (y más adelante recortes.npy). Así ningún trabajo pierde
tiempo cargando los 13 JSON ni depende de la biblioteca de nuScenes.

Usa solo la biblioteca estándar de Python.

Uso:
    python datos/preparar.py --nuscenes RUTA/v1.0-mini --salida datos/salida
"""

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from collections import Counter

# Agrupación de categorías para la CNN. Se decide por prefijo del nombre de nuScenes;
# lo que no coincide (barreras, conos, etc.) va a "otros".
GRUPOS = [
    ("vehicle.", "vehiculo"),
    ("human.pedestrian.", "peaton"),
]

# Igual que en nuscenes-devkit: si las anotaciones vecinas están separadas por más de
# esto (en segundos), no se confía en la velocidad calculada.
MAX_DT_VELOCIDAD = 1.5

COLUMNAS = [
    "anotacion_token", "sample_token", "instancia_token",
    "escena", "particion", "categoria", "grupo",
    "ancho", "largo", "alto", "distancia", "visibilidad",
    "puntos_lidar", "puntos_radar", "velocidad",
]


def grupo_de(categoria):
    for prefijo, grupo in GRUPOS:
        if categoria.startswith(prefijo):
            return grupo
    return "otros"


def cargar(dir_meta, nombre):
    with open(os.path.join(dir_meta, nombre + ".json"), encoding="utf-8") as f:
        return json.load(f)


def por_token(filas):
    return {fila["token"]: fila for fila in filas}


def leer_particion(ruta, escenas_existentes):
    """Devuelve {nombre_escena: particion} y verifica que la partición sea válida."""
    with open(ruta, encoding="utf-8") as f:
        p = json.load(f)
    escena_a_particion = {}
    for particion in ("entrenamiento", "validacion", "prueba"):
        for escena in p[particion]:
            if escena in escena_a_particion:
                sys.exit(f"ERROR: {escena} aparece en dos particiones")
            escena_a_particion[escena] = particion
    faltan = set(escenas_existentes) - set(escena_a_particion)
    sobran = set(escena_a_particion) - set(escenas_existentes)
    if faltan or sobran:
        sys.exit(f"ERROR: la partición no coincide con las escenas. Faltan {sorted(faltan)}, sobran {sorted(sobran)}")
    return escena_a_particion


def velocidad(ann, anotaciones, samples):
    """Rapidez del objeto en m/s (plano x-y), o None si no se puede calcular.

    nuScenes no guarda la velocidad: se estima con la posición del mismo objeto en el
    cuadro anterior y en el siguiente (mismo método que nuscenes-devkit, box_velocity).
    """
    tiene_prev, tiene_next = ann["prev"] != "", ann["next"] != ""
    if not tiene_prev and not tiene_next:
        return None  # el objeto aparece en un solo cuadro
    primera = anotaciones[ann["prev"]] if tiene_prev else ann
    ultima = anotaciones[ann["next"]] if tiene_next else ann
    dt = (samples[ultima["sample_token"]]["timestamp"] - samples[primera["sample_token"]]["timestamp"]) / 1e6
    max_dt = MAX_DT_VELOCIDAD * 2 if (tiene_prev and tiene_next) else MAX_DT_VELOCIDAD
    if dt <= 0 or dt > max_dt:
        return None
    dx = ultima["translation"][0] - primera["translation"][0]
    dy = ultima["translation"][1] - primera["translation"][1]
    return math.hypot(dx, dy) / dt


def escribir_atomico(ruta, escribir):
    """Escribe en un archivo temporal y lo renombra al final: nadie ve un archivo a medias."""
    tmp = ruta + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        escribir(f)
    os.replace(tmp, ruta)


def sha256(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nuscenes", required=True, help="carpeta raíz de nuScenes (la que contiene samples/ y v1.0-mini/)")
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--particion", default=os.path.join(os.path.dirname(__file__), "particion.json"))
    ap.add_argument("--salida", default=os.path.join(os.path.dirname(__file__), "salida"))
    args = ap.parse_args()

    dir_meta = os.path.join(args.nuscenes, args.version)
    print(f"Leyendo tablas de {dir_meta} ...")
    anotaciones = por_token(cargar(dir_meta, "sample_annotation"))
    samples = por_token(cargar(dir_meta, "sample"))
    escenas = por_token(cargar(dir_meta, "scene"))
    instancias = por_token(cargar(dir_meta, "instance"))
    categorias = por_token(cargar(dir_meta, "category"))
    ego_poses = por_token(cargar(dir_meta, "ego_pose"))
    sample_data = cargar(dir_meta, "sample_data")

    escena_a_particion = leer_particion(args.particion, [e["name"] for e in escenas.values()])

    # Posición del vehículo en cada sample: se toma la del lidar del cuadro clave,
    # que es el sensor de referencia de nuScenes.
    pos_vehiculo = {}
    for sd in sample_data:
        if sd["is_key_frame"] and sd["filename"].startswith("samples/LIDAR_TOP/"):
            pos_vehiculo[sd["sample_token"]] = ego_poses[sd["ego_pose_token"]]["translation"]

    filas = []
    for ann in anotaciones.values():
        sample = samples[ann["sample_token"]]
        escena = escenas[sample["scene_token"]]["name"]
        categoria = categorias[instancias[ann["instance_token"]]["category_token"]]["name"]
        ancho, largo, alto = ann["size"]  # nuScenes guarda [ancho, largo, alto] en metros
        ox, oy, _ = ann["translation"]
        vx, vy, _ = pos_vehiculo[ann["sample_token"]]
        vel = velocidad(ann, anotaciones, samples)
        filas.append({
            "anotacion_token": ann["token"],
            "sample_token": ann["sample_token"],
            "instancia_token": ann["instance_token"],
            "escena": escena,
            "particion": escena_a_particion[escena],
            "categoria": categoria,
            "grupo": grupo_de(categoria),
            "ancho": f"{ancho:.4f}",
            "largo": f"{largo:.4f}",
            "alto": f"{alto:.4f}",
            # distancia horizontal (x-y) del vehículo al centro del objeto, en metros
            "distancia": f"{math.hypot(ox - vx, oy - vy):.4f}",
            # 1: 0-40 %, 2: 40-60 %, 3: 60-80 %, 4: 80-100 % del objeto visible
            "visibilidad": int(ann["visibility_token"]),
            "puntos_lidar": ann["num_lidar_pts"],
            "puntos_radar": ann["num_radar_pts"],
            "velocidad": "" if vel is None else f"{vel:.4f}",
            "_orden": (escena, sample["timestamp"], ann["token"]),
        })

    # Orden fijo: correr el script dos veces produce exactamente el mismo archivo (y el mismo hash).
    filas.sort(key=lambda f: f["_orden"])
    for f in filas:
        del f["_orden"]

    os.makedirs(args.salida, exist_ok=True)
    ruta_csv = os.path.join(args.salida, "objetos.csv")

    def escribir_csv(f):
        w = csv.DictWriter(f, fieldnames=COLUMNAS, lineterminator="\n")
        w.writeheader()
        w.writerows(filas)

    escribir_atomico(ruta_csv, escribir_csv)

    manifiesto = {
        "version_nuscenes": args.version,
        "objetos_csv_sha256": sha256(ruta_csv),
        "filas": len(filas),
        "por_particion": dict(Counter(f["particion"] for f in filas)),
        "por_grupo": dict(Counter(f["grupo"] for f in filas)),
        "sin_velocidad": sum(f["velocidad"] == "" for f in filas),
        "sin_puntos_lidar": sum(f["puntos_lidar"] == 0 for f in filas),
        "particion": {p: sorted(e for e, q in escena_a_particion.items() if q == p)
                      for p in ("entrenamiento", "validacion", "prueba")},
    }
    escribir_atomico(os.path.join(args.salida, "manifiesto.json"),
                     lambda f: json.dump(manifiesto, f, indent=2, ensure_ascii=False))

    print(f"OK: {ruta_csv} ({len(filas)} filas)")
    print(json.dumps(manifiesto, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
