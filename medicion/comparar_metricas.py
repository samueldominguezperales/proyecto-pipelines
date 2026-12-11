"""Compara las métricas de una corrida distribuida contra la ejecución de referencia (no distribuida).

Requisito del proyecto: "las métricas de entrenamiento deben coincidir con las de una ejecución de
referencia, dentro de la tolerancia que se fije". Se emparejan los trabajos por job_id (mismo
modelo, configuración, datos y semilla).

Uso:
    python -m medicion.comparar_metricas resultados/distribuido/2nodos.json
    python -m medicion.comparar_metricas OTRO.json --referencia resultados/local/referencia_local.json --tolerancia 1e-4
"""

import argparse
import json
import os
import sys
from collections import Counter

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def comparar(referencia, corrida, tolerancia):
    ref = {t["job_id"]: t["metricas"] for t in referencia["trabajos"]}
    filas, faltan = [], []
    for t in corrida["trabajos"]:
        if t["job_id"] not in ref:
            faltan.append(t["job_id"])
            continue
        if t["metricas"] is None:
            filas.append((t["job_id"], "sin resultado", None, False))
            continue
        peor = 0.0
        iguales = True
        for particion in ("validacion", "prueba"):
            for k, v in ref[t["job_id"]][particion].items():
                otro = t["metricas"][particion][k]
                if isinstance(v, (int, float)) and k != "n":
                    peor = max(peor, abs(v - otro))
                elif v != otro:  # n y matriz de confusión: deben ser idénticos
                    iguales = False
        filas.append((t["job_id"], "", peor, iguales and peor <= tolerancia))
    return filas, faltan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("corrida")
    # La referencia oficial es la medida DENTRO de Docker: PyTorch en Linux y en Windows da
    # métricas un poco distintas (otro código de bajo nivel para las mismas operaciones).
    ap.add_argument("--referencia", default=os.path.join(RAIZ, "resultados", "local", "referencia_docker.json"))
    ap.add_argument("--tolerancia", type=float, default=1e-4)
    args = ap.parse_args()
    with open(args.referencia, encoding="utf-8") as f:
        referencia = json.load(f)
    with open(args.corrida, encoding="utf-8") as f:
        corrida = json.load(f)

    filas, faltan = comparar(referencia, corrida, args.tolerancia)
    for jid, nota, peor, ok in filas:
        if not ok:
            print(f"  DISTINTO  {jid}  {nota or f'diferencia máxima {peor:.2e}'}")
    ok = sum(f[3] for f in filas)
    peor = max((f[2] for f in filas if f[2] is not None), default=0.0)
    print(f"{ok}/{len(filas)} trabajos coinciden con la referencia (tolerancia {args.tolerancia:g}; "
          f"diferencia máxima {peor:.2e})")
    if faltan:
        print(f"{len(faltan)} trabajos no están en la referencia: {faltan[:3]}...")
    if "trabajos" in corrida and corrida["trabajos"] and "nodo" in corrida["trabajos"][0]:
        print("trabajos por nodo:", dict(Counter(t["nodo"] for t in corrida["trabajos"])),
              "| reasignaciones:", sum(t.get("reasignaciones", 0) for t in corrida["trabajos"]))
    sys.exit(0 if ok == len(filas) and not faltan else 1)


if __name__ == "__main__":
    main()
