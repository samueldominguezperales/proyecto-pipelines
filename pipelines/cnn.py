"""Pipeline 3: CNN (red convolucional) en PyTorch, solo CPU. Clasifica el recorte de un objeto
en vehículo / peatón / otros. Carga pesada: minutos."""

import os

import torch
from torch import nn

from pipelines import metricas
from pipelines.datos import cargar_imagenes
from pipelines.entrenamiento_torch import entrenar_red, guardar_modelo, predecir, preparar_torch

N_CLASES = 3


def construir_red(filtros, tamano):
    """Dos bloques convolución -> ReLU -> max-pool (cada uno reduce la imagen a la mitad),
    y luego dos capas totalmente conectadas."""
    lado = tamano // 4
    return nn.Sequential(
        nn.Conv2d(3, filtros, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(filtros, filtros * 2, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(filtros * 2 * lado * lado, 64), nn.ReLU(),
        nn.Linear(64, N_CLASES),
    )


def a_tensor(X):
    # Las imágenes se guardan como uint8 (0-255) para ocupar 4 veces menos memoria;
    # se pasan a float en [0, 1] lote por lote.
    return torch.from_numpy(X).float().div_(255.0)


def entrenar(config, dir_datos, dir_trabajo, reportar):
    preparar_torch(config["semilla"])
    datos = cargar_imagenes(dir_datos, config)
    X_tr, y_tr = datos["entrenamiento"]

    red = construir_red(config["filtros"], config["tamano_imagen"])
    reanudado = entrenar_red(red, X_tr, y_tr, nn.functional.cross_entropy, config, dir_trabajo, reportar, a_tensor)

    resultado = {p: metricas.clasificacion(y, predecir(red, X, a_tensor).argmax(dim=1).numpy(), N_CLASES)
                 for p, (X, y) in datos.items() if p != "entrenamiento"}

    guardar_modelo(os.path.join(dir_trabajo, "modelo.pt"),
                   {"red": red.state_dict(), "filtros": config["filtros"], "tamano_imagen": config["tamano_imagen"]})
    return {"metricas": resultado, "modelo_archivo": "modelo.pt", "reanudado_desde_epoca": reanudado}
