"""Métricas que pide el proyecto: RMSE y R² (regresión), exactitud y matriz de confusión (CNN)."""

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, mean_squared_error, r2_score


def regresion(y_real, y_pred):
    return {
        "rmse": round(float(np.sqrt(mean_squared_error(y_real, y_pred))), 6),
        "r2": round(float(r2_score(y_real, y_pred)), 6),
        "n": int(len(y_real)),
    }


def clasificacion(y_real, y_pred, n_clases=3):
    return {
        "exactitud": round(float(accuracy_score(y_real, y_pred)), 6),
        # filas = clase real, columnas = clase predicha (0 vehículo, 1 peatón, 2 otros)
        "matriz_confusion": confusion_matrix(y_real, y_pred, labels=list(range(n_clases))).tolist(),
        "n": int(len(y_real)),
    }
