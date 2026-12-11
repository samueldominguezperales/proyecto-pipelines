"""Pipeline 1: regresión lineal (línea base). Carga ligera: segundos."""

import os
import pickle

from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler

from pipelines import metricas
from pipelines.comun import ruta_temporal
from pipelines.datos import cargar_tabular


def entrenar(config, dir_datos, dir_trabajo, reportar):
    datos, columnas = cargar_tabular(dir_datos, config)
    X_tr, y_tr = datos["entrenamiento"]

    escalador = None
    if config["normalizar"]:
        # Se ajusta SOLO con entrenamiento; validación y prueba usan la misma transformación.
        escalador = StandardScaler().fit(X_tr)

    def preparar(X):
        return escalador.transform(X) if escalador else X

    if config["tipo"] == "ridge":
        modelo = Ridge(alpha=config["alpha"], random_state=config["semilla"])
    elif config["tipo"] == "lasso":
        modelo = Lasso(alpha=config["alpha"], random_state=config["semilla"], max_iter=20000)
    else:
        modelo = LinearRegression()
    modelo.fit(preparar(X_tr), y_tr)
    reportar(1, 1, float(((modelo.predict(preparar(X_tr)) - y_tr) ** 2).mean()))

    resultado = {p: metricas.regresion(y, modelo.predict(preparar(X)))
                 for p, (X, y) in datos.items() if p != "entrenamiento"}

    ruta = os.path.join(dir_trabajo, "modelo.pkl")
    tmp = ruta_temporal(ruta)
    with open(tmp, "wb") as f:
        pickle.dump({"modelo": modelo, "escalador": escalador, "columnas": columnas}, f)
    os.replace(tmp, ruta)
    return {"metricas": resultado, "modelo_archivo": "modelo.pkl"}
