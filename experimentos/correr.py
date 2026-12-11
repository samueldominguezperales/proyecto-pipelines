"""Corre los experimentos de la bitácora A TRAVÉS DEL SISTEMA DISTRIBUIDO.

Envía los grids de cada experimento al coordinador, espera a que terminen y guarda, por cada
trabajo: job_id, configuración, nodo que lo corrió, tiempo, pérdida final de entrenamiento y
métricas de validación y prueba.

Requiere el sistema levantado (p. ej. `docker compose up -d --scale nodo=4`).

Uso:
    python -m experimentos.correr                 # todos
    python -m experimentos.correr EXP-01 EXP-03   # algunos
Salida: resultados/experimentos/<ID>.json
"""

import argparse
import json
import os
import time

from experimentos.definiciones import EXPERIMENTOS
from rpc import entrenamiento_pb2 as pb
from sistema.cliente import NOMBRE_ESTADO, conectar, llamar

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR_SALIDA = os.path.join(RAIZ, "resultados", "experimentos")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="*", help="experimentos a correr (por omisión, todos)")
    args = ap.parse_args()
    elegidos = [e for e in EXPERIMENTOS if not args.ids or e["id"] in args.ids]
    stub = conectar()

    # 1. Enviar todo de una vez: el sistema reparte los trabajos de todos los experimentos.
    enviados = {}
    for exp in elegidos:
        enviados[exp["id"]] = []
        for g in exp["grids"]:
            r = llamar(stub.EnviarGrid, pb.PeticionGrid(modelo=g["modelo"], malla_json=json.dumps(g["malla"]),
                                                        fijos_json=json.dumps(g["fijos"])))
            enviados[exp["id"]].append(r.grid_id)
            print(f"{exp['id']}: {r.grid_id} ({len(r.job_ids)} trabajos, {sum(r.ya_existia)} ya existían)")

    # 2. Esperar a que terminen.
    inicio = time.time()
    while True:
        estados = {gid: llamar(stub.ConsultarGrid, pb.ConsultaGrid(grid_id=gid)) for gids in enviados.values() for gid in gids}
        hechos = sum(sum(t.estado in (pb.TERMINADO, pb.FALLIDO) for t in g.trabajos) for g in estados.values())
        total = sum(g.total for g in estados.values())
        print(f"\r{hechos}/{total} trabajos terminados ({time.time() - inicio:.0f} s)", end="", flush=True)
        if hechos == total:
            break
        time.sleep(2)
    print()

    # 3. Guardar los resultados de cada experimento.
    os.makedirs(DIR_SALIDA, exist_ok=True)
    for exp in elegidos:
        grids = []
        for gid in enviados[exp["id"]]:
            g = estados[gid]
            grids.append({
                "grid_id": gid, "modelo": g.modelo, "criterio": g.criterio, "mejor_job_id": g.mejor_job_id,
                "trabajos": [{"job_id": t.job_id, "config": json.loads(t.config_json), "estado": NOMBRE_ESTADO[t.estado],
                              "nodo": t.nodo_id, "segundos": round(t.segundos, 2), "perdida_final": round(t.perdida, 5),
                              "reasignaciones": t.reasignaciones,
                              "metricas": json.loads(t.metricas_json) if t.metricas_json else None}
                             for t in g.trabajos],
            })
        ruta = os.path.join(DIR_SALIDA, f"{exp['id']}.json")
        with open(ruta, "w", encoding="utf-8") as f:
            json.dump({"id": exp["id"], "fecha": time.strftime("%Y-%m-%d %H:%M"), "grids": grids}, f, indent=2, ensure_ascii=False)
        print(f"{exp['id']}: resultados en {ruta}")


if __name__ == "__main__":
    main()
