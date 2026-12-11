"""Búsqueda en malla (grid search): de una lista de valores por hiperparámetro a una lista
de configuraciones, una por combinación. La usarán el coordinador y la ejecución local."""

import itertools

# Conjunto de referencia del proyecto (el mismo para todos los equipos): 8 + 18 + 8 = 34 trabajos.
CONJUNTO_REFERENCIA = {
    "lineal": {"tipo": ["ridge", "lasso"], "alpha": [0.01, 0.1, 1, 10]},
    "mlp": {"capas": [[32], [64, 32], [128, 64]], "tasa_aprendizaje": [0.001, 0.003, 0.01], "epocas": [20, 40]},
    "cnn": {"filtros": [8, 16], "tasa_aprendizaje": [0.001, 0.003], "tamano_imagen": [32, 64]},
}

# Valores fijos dentro del conjunto de referencia. El PDF pide que un trabajo de CNN dure al menos
# un minuto (si no, el arranque de contenedores domina la medición). Con 12 épocas las CNN duraban
# 6-43 s en Docker; con 20, las más pesadas (16 filtros, 64 px) pasan del minuto.
FIJOS_REFERENCIA = {
    "lineal": {},
    "mlp": {},
    "cnn": {"epocas": 20},
}


def expandir(modelo, malla, fijos=None):
    """{"alpha": [0.1, 1], "tipo": ["ridge"]} -> [{"modelo":..., "alpha":0.1, "tipo":"ridge"}, {... alpha 1 ...}]

    El orden de salida es fijo (llaves ordenadas), así el coordinador genera siempre la misma lista.
    """
    llaves = sorted(malla)
    return [{"modelo": modelo, **(fijos or {}), **dict(zip(llaves, valores))}
            for valores in itertools.product(*(malla[k] for k in llaves))]


def conjunto_referencia(modelos=None):
    return [cfg for m in (modelos or CONJUNTO_REFERENCIA)
            for cfg in expandir(m, CONJUNTO_REFERENCIA[m], FIJOS_REFERENCIA[m])]
