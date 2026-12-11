"""Análisis de las mediciones: ¿de dónde sale la diferencia entre la reducción ideal y la real?

Para cada número de nodos compara:
  - Ideal sin competencia: simula el reparto de los 34 trabajos (mismo orden de la cola que usa el
    coordinador: CNN, luego MLP, luego lineal) con los tiempos de T_base, es decir, como si cada
    nodo fuera una máquina independiente.
  - Real: el tiempo de procesamiento medido.
  - Alargamiento: cuánto más tarda cada trabajo cuando varios nodos comparten la misma máquina.

Uso:  python -m medicion.analizar
"""

import heapq
import json
import os
import statistics

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRIORIDAD = {"cnn": 0, "mlp": 1, "lineal": 2}


def leer(ruta):
    with open(os.path.join(RAIZ, "resultados", ruta), encoding="utf-8") as f:
        return json.load(f)


def simular(duraciones, n_nodos):
    """Cada nodo libre toma el siguiente trabajo de la cola. Devuelve el tiempo total (makespan)."""
    libres = [0.0] * n_nodos
    for d in duraciones:
        inicio = heapq.heappop(libres)
        heapq.heappush(libres, inicio + d)
    return max(libres)


def calcular(ruta_mediciones="medicion/mediciones.json"):
    """Devuelve (trabajo_total, cnn_mas_larga, filas) con una fila por número de nodos:
    {"nodos", "ideal_s", "real_s", "alargamiento": {modelo: factor}}."""
    mediciones = leer(ruta_mediciones)["mediciones"]
    base = [m for m in mediciones if m["tipo"] == "base"]
    t_base = {}
    for m in base:
        for t in leer(m["informe"])["trabajos"]:
            t_base.setdefault(t["job_id"], []).append(t["segundos"])
    t_base = {j: statistics.mean(v) for j, v in t_base.items()}
    modelo_de = {t["job_id"]: t["config"]["modelo"] for t in leer(base[0]["informe"])["trabajos"]}
    orden = sorted(t_base, key=lambda j: (PRIORIDAD[modelo_de[j]], list(t_base).index(j)))

    filas = []
    for n in sorted({m["nodos"] for m in mediciones if m["tipo"] == "distribuido"}):
        ms = [m for m in mediciones if m["tipo"] == "distribuido" and m["nodos"] == n]
        factor = {}
        for m in ms:
            for t in leer(m["informe"])["trabajos"]:
                factor.setdefault(t["config"]["modelo"], []).append(t["segundos"] / t_base[t["job_id"]])
        filas.append({"nodos": n, "ideal_s": simular([t_base[j] for j in orden], n),
                      "real_s": statistics.mean(m["segundos_procesamiento"] for m in ms),
                      "alargamiento": {mod: statistics.mean(f) for mod, f in sorted(factor.items())}})
    return sum(t_base.values()), max(t_base.values()), filas


def main():
    total, mas_larga, filas = calcular()
    print(f"Trabajo total sin competencia: {total:.0f} s; CNN más larga: {mas_larga:.0f} s\n")
    print(f"{'nodos':>5} | {'ideal':>6} {'real':>6} | alargamiento por trabajo (real / base)")
    for f in filas:
        txt = "  ".join(f"{mod} {x:.2f}x" for mod, x in f["alargamiento"].items())
        print(f"{f['nodos']:>5} | {f['ideal_s']:>5.0f}s {f['real_s']:>5.0f}s | {txt}")


if __name__ == "__main__":
    main()
