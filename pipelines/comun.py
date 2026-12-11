"""Interfaz común de los tres pipelines y utilidades compartidas.

Todos los pipelines se ejecutan igual:

    resultado = ejecutar(config, dir_datos, dir_trabajo, reportar)

- config:      dict con "modelo" ("lineal", "mlp" o "cnn"), sus hiperparámetros y "semilla".
- dir_datos:   carpeta con objetos.csv, recortes.npy, recortes_meta.csv y manifiesto.json.
- dir_trabajo: carpeta propia del trabajo (una por job_id). Ahí quedan el checkpoint,
               el modelo y resultado.json.
- reportar:    función opcional reportar(epoca, total_epocas, perdida) para informar avance
               (la usará el nodo para mandar el progreso al coordinador / dashboard).

El trabajo está terminado si y solo si existe dir_trabajo/resultado.json (se escribe al final
y de forma atómica).
"""

import hashlib
import json
import os
import time
import uuid

MODELOS = ("lineal", "mlp", "cnn")


class ConfigInvalida(ValueError):
    """Petición mal formada: el servidor la rechazará con INVALID_ARGUMENT."""


# ---------------------------------------------------------------- identidad del trabajo

def version_datos(dir_datos):
    """Identificador de los datos: hash de los hashes de objetos.csv y recortes.npy."""
    with open(os.path.join(dir_datos, "manifiesto.json"), encoding="utf-8") as f:
        m = json.load(f)
    base = m["objetos_csv_sha256"] + m["recortes"]["recortes_npy_sha256"] + m["recortes"]["recortes_meta_sha256"]
    return hashlib.sha256(base.encode()).hexdigest()[:16]


def job_id(config, version):
    """job_id determinista: el mismo trabajo (modelo + config + datos + semilla) da siempre el mismo id.

    Se serializa la config con llaves ordenadas para que {"a":1,"b":2} y {"b":2,"a":1} den lo mismo.
    """
    texto = json.dumps({"config": config, "datos": version}, sort_keys=True, separators=(",", ":"))
    return config["modelo"] + "-" + hashlib.sha256(texto.encode()).hexdigest()[:16]


# ---------------------------------------------------------------- escritura atómica

def ruta_temporal(ruta):
    """Nombre temporal ÚNICO para escribir y luego renombrar.

    Si un nodo lento y su reemplazo escriben en la misma carpeta del trabajo (volumen compartido),
    cada uno usa su propio temporal: nunca se mezclan bytes de dos escritores. El renombrado final
    es atómico, y como ambos calculan exactamente lo mismo (determinismo), da igual cuál gane.
    """
    return f"{ruta}.{uuid.uuid4().hex[:12]}.tmp"


def guardar_json_atomico(ruta, datos):
    tmp = ruta_temporal(ruta)
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(datos, f, indent=2, ensure_ascii=False)
    os.replace(tmp, ruta)


# ---------------------------------------------------------------- configuración

# Valores por omisión de cada modelo. Se rellenan ANTES de calcular el job_id: así una petición
# que omite "semilla" y otra que manda "semilla": 42 son el mismo trabajo y tienen el mismo id.
_TABULAR = {"objetivo": "puntos_lidar", "log_objetivo": True, "excluir_sin_lidar": False, "semilla": 42}
DEFAULTS = {
    "lineal": {**_TABULAR, "tipo": "ridge", "alpha": 1.0, "normalizar": True},
    "mlp": {**_TABULAR, "capas": [64, 32], "tasa_aprendizaje": 0.001, "epocas": 30, "lote": 128},
    "cnn": {"semilla": 42, "filtros": 16, "tasa_aprendizaje": 0.001, "epocas": 10,
            "tamano_imagen": 64, "lote": 64, "min_visibilidad": 1},
}


def _exigir(condicion, mensaje):
    if not condicion:
        raise ConfigInvalida(mensaje)


def completar_config(config):
    """Valida la petición y devuelve la configuración completa (con valores por omisión).

    Lanza ConfigInvalida si algo no cuadra: el servidor responderá INVALID_ARGUMENT.
    """
    _exigir(isinstance(config, dict), "la configuración debe ser un objeto JSON")
    modelo = config.get("modelo")
    _exigir(modelo in MODELOS, f"modelo debe ser uno de {MODELOS}, llegó {modelo!r}")
    desconocidas = set(config) - set(DEFAULTS[modelo]) - {"modelo"}
    _exigir(not desconocidas, f"parámetros desconocidos para {modelo}: {sorted(desconocidas)}")
    c = {"modelo": modelo, **DEFAULTS[modelo], **config}

    _exigir(isinstance(c["semilla"], int), "semilla debe ser entero")
    if modelo in ("lineal", "mlp"):
        _exigir(c["objetivo"] in ("puntos_lidar", "velocidad"), "objetivo debe ser puntos_lidar o velocidad")
    if modelo == "lineal":
        _exigir(c["tipo"] in ("ordinaria", "ridge", "lasso"), "tipo debe ser ordinaria, ridge o lasso")
        _exigir(isinstance(c["alpha"], (int, float)) and c["alpha"] > 0, "alpha debe ser > 0")
    if modelo in ("mlp", "cnn"):
        _exigir(isinstance(c["epocas"], int) and c["epocas"] > 0, "epocas debe ser entero > 0")
        _exigir(isinstance(c["tasa_aprendizaje"], (int, float)) and c["tasa_aprendizaje"] > 0,
                "tasa_aprendizaje debe ser > 0")
    if modelo == "mlp":
        _exigir(isinstance(c["capas"], list) and c["capas"] and all(isinstance(n, int) and n > 0 for n in c["capas"]),
                "capas debe ser una lista de enteros > 0, p. ej. [64, 32]")
    if modelo == "cnn":
        _exigir(c["tamano_imagen"] in (16, 32, 64), "tamano_imagen debe ser 16, 32 o 64")
        _exigir(c["min_visibilidad"] in (1, 2, 3, 4), "min_visibilidad debe ser 1, 2, 3 o 4")
    return c


# ---------------------------------------------------------------- ejecución

def ejecutar(config, dir_datos, dir_trabajo, reportar=None):
    config = completar_config(config)
    # Importación diferida: un nodo que solo corre regresiones no necesita cargar PyTorch.
    if config["modelo"] == "lineal":
        from pipelines import lineal as modulo
    elif config["modelo"] == "mlp":
        from pipelines import mlp as modulo
    else:
        from pipelines import cnn as modulo

    os.makedirs(dir_trabajo, exist_ok=True)
    ruta_resultado = os.path.join(dir_trabajo, "resultado.json")
    if os.path.exists(ruta_resultado):  # idempotencia: ya se hizo, no se repite
        with open(ruta_resultado, encoding="utf-8") as f:
            return json.load(f)

    reportar = reportar or (lambda epoca, total, perdida: None)
    inicio = time.perf_counter()
    salida = modulo.entrenar(config, dir_datos, dir_trabajo, reportar)
    resultado = {
        "job_id": job_id(config, version_datos(dir_datos)),
        "config": config,
        "metricas": salida["metricas"],
        "modelo_archivo": salida["modelo_archivo"],
        "reanudado_desde_epoca": salida.get("reanudado_desde_epoca", 0),
        "segundos": round(time.perf_counter() - inicio, 3),
    }
    guardar_json_atomico(ruta_resultado, resultado)
    return resultado
