"""Pruebas de las garantías que el sistema distribuido necesita de los pipelines.

1. Mismo resultado al repetir: el mismo trabajo, corrido dos veces, da las mismas métricas.
2. Reanudación exacta: si el trabajo se interrumpe (nodo caído) y se vuelve a lanzar en la misma
   carpeta, sigue desde el checkpoint y termina con las MISMAS métricas que sin interrupción.
3. Idempotencia local: si resultado.json ya existe, no se vuelve a entrenar.
4. Validación: un modelo desconocido o un parámetro mal escrito se rechazan.

Uso:  python -m pruebas.prueba_pipelines
"""

import os
import shutil
import tempfile

from pipelines.comun import ConfigInvalida, completar_config, ejecutar, job_id, version_datos

DATOS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "datos", "salida")


class NodoCaido(Exception):
    pass


def caer_en_epoca(n):
    def reportar(epoca, total, perdida):
        if epoca == n:
            raise NodoCaido(f"simulación: el nodo cae al terminar la época {n}")
    return reportar


def probar_repeticion_y_reanudacion(config, epoca_caida):
    tmp = tempfile.mkdtemp()
    try:
        a = ejecutar(config, DATOS, os.path.join(tmp, "a"))
        b = ejecutar(config, DATOS, os.path.join(tmp, "b"))
        assert a["metricas"] == b["metricas"], f"repetir dio otras métricas:\n{a['metricas']}\n{b['metricas']}"
        print(f"  OK  repetir da las mismas métricas ({config['modelo']})")

        dir_c = os.path.join(tmp, "c")
        try:
            ejecutar(config, DATOS, dir_c, caer_en_epoca(epoca_caida))
            raise AssertionError("debió caerse")
        except NodoCaido:
            pass
        assert not os.path.exists(os.path.join(dir_c, "resultado.json")), "un trabajo caído no debe dejar resultado"
        c = ejecutar(config, DATOS, dir_c)  # "otro nodo" lo retoma en la misma carpeta
        assert c["reanudado_desde_epoca"] == epoca_caida, c["reanudado_desde_epoca"]
        assert c["metricas"] == a["metricas"], f"reanudar dio otras métricas:\n{a['metricas']}\n{c['metricas']}"
        print(f"  OK  caída en época {epoca_caida} y reanudación -> mismas métricas ({config['modelo']})")

        mtime = os.path.getmtime(os.path.join(dir_c, "resultado.json"))
        d = ejecutar(config, DATOS, dir_c)
        assert d == c and os.path.getmtime(os.path.join(dir_c, "resultado.json")) == mtime
        print(f"  OK  con resultado.json existente no se reentrena ({config['modelo']})")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def probar_validacion():
    for malo in [{"modelo": "svm"}, {"modelo": "cnn", "filtro": 8}, {"modelo": "mlp", "capas": []},
                 {"modelo": "lineal", "alpha": -1}]:
        try:
            completar_config(malo)
            raise AssertionError(f"debió rechazarse: {malo}")
        except ConfigInvalida as e:
            print(f"  OK  rechazado {malo}: {e}")

    v = version_datos(DATOS)
    corta = completar_config({"modelo": "mlp"})
    explicita = completar_config({"semilla": 42, "epocas": 30, "modelo": "mlp"})
    assert job_id(corta, v) == job_id(explicita, v)
    assert job_id(corta, v) != job_id(completar_config({"modelo": "mlp", "semilla": 7}), v)
    print("  OK  job_id: igual con valores por omisión explícitos u omitidos; distinto si cambia la semilla")


if __name__ == "__main__":
    print("Validación y job_id")
    probar_validacion()
    print("MLP")
    probar_repeticion_y_reanudacion(completar_config({"modelo": "mlp", "epocas": 6}), epoca_caida=3)
    print("CNN")
    probar_repeticion_y_reanudacion(completar_config({"modelo": "cnn", "filtros": 8, "tamano_imagen": 32, "epocas": 4}),
                                    epoca_caida=2)
    print("Lineal")
    tmp = tempfile.mkdtemp()
    cfg = completar_config({"modelo": "lineal", "tipo": "lasso", "alpha": 0.1})
    assert ejecutar(cfg, DATOS, tmp + "/a")["metricas"] == ejecutar(cfg, DATOS, tmp + "/b")["metricas"]
    shutil.rmtree(tmp, ignore_errors=True)
    print("  OK  repetir da las mismas métricas (lineal)")
    print("\nTodas las pruebas pasaron.")
