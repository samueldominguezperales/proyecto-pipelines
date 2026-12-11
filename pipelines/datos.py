"""Carga de datos ya preparados (objetos.csv y recortes.npy), separados por partición."""

import csv
import os

import numpy as np

PARTICIONES = ("entrenamiento", "validacion", "prueba")
NUMERICAS = ["distancia", "ancho", "largo", "alto", "visibilidad"]


def cargar_tabular(dir_datos, config):
    """Variables de entrada X y objetivo y para regresión lineal y MLP.

    Entradas: distancia, tamaño (ancho, largo, alto), visibilidad y la categoría en one-hot.
    Devuelve {particion: (X, y)} y la lista de nombres de columnas.
    """
    with open(os.path.join(dir_datos, "objetos.csv"), encoding="utf-8") as f:
        filas = list(csv.DictReader(f))

    objetivo = config["objetivo"]
    if objetivo == "velocidad":
        filas = [r for r in filas if r["velocidad"] != ""]  # 30 objetos sin velocidad calculable
    if config["excluir_sin_lidar"]:
        filas = [r for r in filas if int(r["puntos_lidar"]) > 0]

    # Lista de categorías fija (ordenada) y tomada de TODOS los datos: así las columnas
    # one-hot son las mismas en cualquier nodo y para cualquier configuración.
    categorias = sorted({r["categoria"] for r in filas})
    columnas = NUMERICAS + ["cat=" + c for c in categorias]

    def vector(r):
        uno = [1.0 if r["categoria"] == c else 0.0 for c in categorias]
        return [float(r[n]) for n in NUMERICAS] + uno

    datos = {}
    for p in PARTICIONES:
        sub = [r for r in filas if r["particion"] == p]
        X = np.array([vector(r) for r in sub], dtype=np.float64)
        y = np.array([float(r[objetivo]) for r in sub], dtype=np.float64)
        if config["log_objetivo"]:
            # puntos_lidar va de 0 a 10,000 con mediana 4: en escala log el error de los objetos
            # grandes no aplasta al de los pequeños.
            y = np.log1p(y)
        datos[p] = (X, y)
    return datos, columnas


def reducir(X, factor):
    """Reduce imágenes uint8 promediando bloques de factor x factor píxeles.

    Suma los factor² píxeles de cada bloque tomando rebanadas (X[:, dy::f, dx::f]) en enteros
    uint16 y redondea: determinista, rápido y sin pasar todo el arreglo a float.
    """
    suma = np.zeros((X.shape[0], X.shape[1] // factor, X.shape[2] // factor, X.shape[3]), dtype=np.uint16)
    for dy in range(factor):
        for dx in range(factor):
            suma += X[:, dy::factor, dx::factor]
    area = factor * factor
    return ((suma + area // 2) // area).astype(np.uint8)


def cargar_imagenes(dir_datos, config):
    """Recortes (uint8, N x 3 x T x T) y etiquetas por partición, para la CNN."""
    recortes = np.load(os.path.join(dir_datos, "recortes.npy"), mmap_mode="r")
    with open(os.path.join(dir_datos, "recortes_meta.csv"), encoding="utf-8") as f:
        meta = list(csv.DictReader(f))

    tamano = config["tamano_imagen"]
    factor = recortes.shape[1] // tamano
    datos = {}
    for p in PARTICIONES:
        idx = [int(m["indice"]) for m in meta
               if m["particion"] == p and int(m["visibilidad"]) >= config["min_visibilidad"]]
        X = np.asarray(recortes[idx])  # (N, 64, 64, 3)
        if factor > 1:
            X = reducir(X, factor)
        X = np.ascontiguousarray(X.transpose(0, 3, 1, 2))  # PyTorch usa canales primero
        y = np.array([int(meta[i]["etiqueta"]) for i in idx], dtype=np.int64)
        datos[p] = (X, y)
    return datos
