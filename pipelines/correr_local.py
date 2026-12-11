"""Ejecución NO distribuida: corre trabajos uno tras otro en esta máquina, sin el sistema.

Sirve para dos cosas que pide el proyecto:
  - T_base: tiempo del conjunto de referencia en un solo nodo, para calcular la reducción (%).
  - Métricas de referencia: las que el sistema distribuido debe reproducir dentro de la tolerancia.

Uso:
    python -m pipelines.correr_local                          # conjunto de referencia completo
    python -m pipelines.correr_local --solo cnn               # solo un modelo
    python -m pipelines.correr_local --config '{"modelo": "cnn", "epocas": 2}'   # un trabajo
"""

import argparse
import json
import os
import shutil
import time

from pipelines.comun import completar_config, ejecutar, guardar_json_atomico, job_id, version_datos
from pipelines.entrenamiento_torch import HILOS
from pipelines.grid import conjunto_referencia

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datos", default=os.path.join(RAIZ, "datos", "salida"))
    ap.add_argument("--trabajos", default=os.path.join(RAIZ, "resultados", "local", "trabajos"))
    ap.add_argument("--salida", default=None, help="JSON con tiempos y métricas (por omisión resultados/local/...)")
    ap.add_argument("--solo", nargs="*", choices=["lineal", "mlp", "cnn"])
    ap.add_argument("--config", help="correr un solo trabajo con esta configuración JSON")
    ap.add_argument("--conservar", action="store_true",
                    help="no borrar trabajos previos (por omisión se borran para medir el tiempo real)")
    args = ap.parse_args()

    version = version_datos(args.datos)
    configs = [json.loads(args.config)] if args.config else conjunto_referencia(args.solo)
    configs = [completar_config(c) for c in configs]
    print(f"{len(configs)} trabajos | datos {version} | {HILOS} hilos por trabajo\n")

    trabajos = []
    inicio_total = time.perf_counter()
    for i, cfg in enumerate(configs, 1):
        jid = job_id(cfg, version)
        dir_trabajo = os.path.join(args.trabajos, jid)
        if not args.conservar and os.path.exists(dir_trabajo):
            shutil.rmtree(dir_trabajo)

        def reportar(epoca, total, perdida):
            if total > 1:
                print(f"      época {epoca}/{total}  pérdida {perdida:.4f}", end="\r")

        r = ejecutar(cfg, args.datos, dir_trabajo, reportar)
        val = {k: v for k, v in r["metricas"]["validacion"].items() if k != "matriz_confusion"}
        print(f"[{i:2d}/{len(configs)}] {jid}  {r['segundos']:7.1f} s  validación {val}" + " " * 20)
        trabajos.append({"job_id": jid, "config": cfg, "segundos": r["segundos"], "metricas": r["metricas"]})
    t_total = time.perf_counter() - inicio_total

    por_modelo = {}
    for t in trabajos:
        por_modelo.setdefault(t["config"]["modelo"], 0.0)
        por_modelo[t["config"]["modelo"]] += t["segundos"]
    informe = {
        "version_datos": version,
        "hilos_por_trabajo": HILOS,
        "t_total_segundos": round(t_total, 2),
        "segundos_por_modelo": {m: round(s, 2) for m, s in por_modelo.items()},
        "trabajos": trabajos,
    }
    salida = args.salida or os.path.join(RAIZ, "resultados", "local",
                                         "un_trabajo.json" if args.config else "referencia_local.json")
    os.makedirs(os.path.dirname(salida), exist_ok=True)
    guardar_json_atomico(salida, informe)
    print(f"\nTiempo total: {t_total:.1f} s  {informe['segundos_por_modelo']}\nInforme: {salida}")


if __name__ == "__main__":
    main()
