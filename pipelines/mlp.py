"""Pipeline 2: MLP (perceptrón multicapa) en PyTorch. Misma tarea que la regresión lineal,
pero captura relaciones no lineales. Carga media: de segundos a minutos."""

import os

import numpy as np
import torch
from torch import nn

from pipelines import metricas
from pipelines.datos import cargar_tabular
from pipelines.entrenamiento_torch import entrenar_red, guardar_modelo, predecir, preparar_torch


def construir_red(n_entradas, capas):
    bloques, anterior = [], n_entradas
    for n in capas:
        bloques += [nn.Linear(anterior, n), nn.ReLU()]
        anterior = n
    bloques.append(nn.Linear(anterior, 1))
    return nn.Sequential(*bloques)


def entrenar(config, dir_datos, dir_trabajo, reportar):
    preparar_torch(config["semilla"])
    datos, columnas = cargar_tabular(dir_datos, config)
    X_tr, y_tr = datos["entrenamiento"]

    # Una red neuronal siempre necesita entradas en escalas parecidas: se normaliza con la
    # media y desviación de entrenamiento.
    media, desv = X_tr.mean(axis=0), X_tr.std(axis=0)
    desv[desv == 0] = 1.0

    def a_tensor(X):
        return torch.from_numpy(((X - media) / desv).astype(np.float32))

    red = construir_red(X_tr.shape[1], config["capas"])
    reanudado = entrenar_red(red, X_tr, y_tr.astype(np.float32), lambda pred, y: nn.functional.mse_loss(pred.squeeze(1), y),
                             config, dir_trabajo, reportar, a_tensor)

    resultado = {p: metricas.regresion(y, predecir(red, X, a_tensor).squeeze(1).numpy())
                 for p, (X, y) in datos.items() if p != "entrenamiento"}

    guardar_modelo(os.path.join(dir_trabajo, "modelo.pt"),
                   {"red": red.state_dict(), "capas": config["capas"], "media": media, "desv": desv, "columnas": columnas})
    return {"metricas": resultado, "modelo_archivo": "modelo.pt", "reanudado_desde_epoca": reanudado}
