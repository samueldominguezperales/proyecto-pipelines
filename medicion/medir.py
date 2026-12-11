"""Medición de la reducción de tiempo (lo que pide el proyecto).

    reducción (%) = (T_base − T_distribuido) / T_base × 100

- T_base: el conjunto de referencia sin distribuir, en UN contenedor con los mismos límites que un
  nodo (servicio `referencia` de docker-compose).
- T_distribuido: el mismo conjunto en el sistema con N nodos, CONTANDO el arranque de los
  contenedores y la copia de los datos: el reloj empieza antes de `docker compose up`.

Cada medición parte de cero (`docker compose down -v`: sin estado, sin checkpoints, sin datos
copiados) y se repite R veces, intercalando base, 1, 2 y 4 nodos dentro de cada repetición para que
cualquier cambio de la máquina (temperatura, otros programas) afecte a todas por igual.

Uso:
    python -m medicion.medir --repeticiones 3 --nodos 1 2 4
Salida: resultados/medicion/mediciones.json y resultados/medicion/reporte_tiempos.md
"""

import argparse
import json
import os
import statistics
import subprocess
import time

from medicion.comparar_metricas import comparar

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR_SALIDA = os.path.join(RAIZ, "resultados", "medicion")
REFERENCIA = os.path.join(RAIZ, "resultados", "local", "referencia_docker.json")


def compose(*args, capturar=False):
    # La salida se captura siempre: si algo falla, el error muestra qué dijo Docker.
    r = subprocess.run(["docker", "compose", *args], cwd=RAIZ, text=True, encoding="utf-8", errors="replace",
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError(f"docker compose {' '.join(args)} falló (código {r.returncode}):\n{r.stdout[-3000:]}")
    return r.stdout if capturar else None


def esperar_sanos(n_nodos, timeout=180):
    """Espera a que el coordinador y los N nodos estén healthy (registrados y listos)."""
    limite = time.time() + timeout
    while time.time() < limite:
        salida = compose("ps", "--format", "{{.Service}} {{.Health}}", capturar=True)
        sanos = [l.split()[0] for l in salida.splitlines() if l.strip().endswith("healthy") and "unhealthy" not in l]
        if sanos.count("coordinador") == 1 and sanos.count("nodo") == n_nodos:
            return
        time.sleep(0.5)
    raise RuntimeError(f"los contenedores no quedaron healthy en {timeout} s")


def leer(ruta):
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def medir_base(rep):
    compose("down", "-v")
    ruta_rel = f"medicion/base_r{rep}.json"
    inicio = time.perf_counter()
    compose("--profile", "referencia", "run", "--rm", "referencia", "python", "-m", "pipelines.correr_local",
            "--datos", "/datos", "--trabajos", "/tmp/trabajos", "--salida", f"/app/resultados/{ruta_rel}")
    total = time.perf_counter() - inicio
    informe = leer(os.path.join(RAIZ, "resultados", ruta_rel))
    return {"tipo": "base", "nodos": 1, "repeticion": rep, "segundos": round(total, 2),
            "segundos_procesamiento": informe["t_total_segundos"], "informe": ruta_rel}


def medir_distribuido(n, rep):
    compose("down", "-v")
    etiqueta = f"medicion/nodos{n}_r{rep}"
    inicio = time.perf_counter()  # el reloj incluye arranque de contenedores y copia de datos
    compose("up", "-d", "--scale", f"nodo={n}")
    esperar_sanos(n)
    listo = time.perf_counter()
    compose("--profile", "cliente", "run", "--rm", "cliente", "referencia", "--etiqueta", etiqueta)
    total = time.perf_counter() - inicio
    informe = leer(os.path.join(RAIZ, "resultados", "distribuido", f"{etiqueta}.json"))
    filas, faltan = comparar(leer(REFERENCIA), informe, tolerancia=1e-4)
    reasignaciones = sum(t.get("reasignaciones", 0) for t in informe["trabajos"])
    compose("down", "-v")
    return {"tipo": "distribuido", "nodos": n, "repeticion": rep, "segundos": round(total, 2),
            "segundos_arranque": round(listo - inicio, 2),
            "segundos_procesamiento": informe["t_distribuido_segundos"],
            "metricas_iguales": sum(f[3] for f in filas), "trabajos": len(filas) + len(faltan),
            "reasignaciones": reasignaciones, "informe": f"distribuido/{etiqueta}.json"}


def resumir(mediciones):
    grupos = {}
    for m in mediciones:
        grupos.setdefault(("base" if m["tipo"] == "base" else f"{m['nodos']} nodo(s)"), []).append(m)
    base = statistics.mean(m["segundos"] for m in grupos["base"])
    filas = []
    for nombre, ms in grupos.items():
        t = [m["segundos"] for m in ms]
        media = statistics.mean(t)
        desv = statistics.stdev(t) if len(t) > 1 else 0.0
        reduccion = (base - media) / base * 100
        filas.append({"configuracion": nombre, "n": len(t), "media_s": round(media, 1), "desv_s": round(desv, 1),
                      "min_s": round(min(t), 1), "max_s": round(max(t), 1),
                      "procesamiento_media_s": round(statistics.mean(m["segundos_procesamiento"] for m in ms), 1),
                      "reduccion_pct": round(reduccion, 1),
                      "metricas_ok": None if nombre == "base" else f"{sum(m['metricas_iguales'] for m in ms)}/{sum(m['trabajos'] for m in ms)}",
                      "reasignaciones": None if nombre == "base" else sum(m["reasignaciones"] for m in ms)})
    return filas


def escribir_reporte(filas, mediciones, ruta):
    lineas = [
        "# Reporte de tiempos",
        "",
        "reducción (%) = (T_base − T_distribuido) / T_base × 100, con la **media** de T_base.",
        "Tiempos de pared (incluyen arranque de contenedores y copia de datos). Cada medición parte de cero.",
        "",
        "| Configuración | Repeticiones | Media (s) | Desv. est. (s) | Mín–máx (s) | Solo procesamiento (s) | Reducción | Métricas = referencia | Reasignaciones |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for f in filas:
        lineas.append(f"| {f['configuracion']} | {f['n']} | {f['media_s']} | {f['desv_s']} | {f['min_s']}–{f['max_s']} | "
                      f"{f['procesamiento_media_s']} | {'—' if f['configuracion'] == 'base' else str(f['reduccion_pct']) + ' %'} | "
                      f"{f['metricas_ok'] or '—'} | {'—' if f['reasignaciones'] is None else f['reasignaciones']} |")
    lineas += ["", "## Mediciones individuales", "", "| Tipo | Nodos | Rep. | Total (s) | Arranque (s) | Procesamiento (s) |",
               "|---|---|---|---|---|---|"]
    for m in mediciones:
        lineas.append(f"| {m['tipo']} | {m['nodos']} | {m['repeticion']} | {m['segundos']} | {m.get('segundos_arranque', '—')} | "
                      f"{m['segundos_procesamiento']} |")
    with open(ruta, "w", encoding="utf-8") as f:
        f.write("\n".join(lineas) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repeticiones", type=int, default=3)
    ap.add_argument("--nodos", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--continuar", action="store_true",
                    help="reutilizar las mediciones ya guardadas en mediciones.json y hacer solo las que faltan")
    args = ap.parse_args()
    os.makedirs(DIR_SALIDA, exist_ok=True)

    mediciones = []
    ruta_previa = os.path.join(DIR_SALIDA, "mediciones.json")
    if args.continuar and os.path.exists(ruta_previa):
        previas = leer(ruta_previa)
        mediciones = previas["mediciones"] if isinstance(previas, dict) else previas
        print(f"continuando: {len(mediciones)} mediciones ya hechas")
    hechas = {(m["tipo"], m["nodos"], m["repeticion"]) for m in mediciones}

    for rep in range(1, args.repeticiones + 1):
        for paso in ["base"] + args.nodos:
            if (("base", 1) if paso == "base" else ("distribuido", paso)) + (rep,) in hechas:
                continue
            nombre = "T_base" if paso == "base" else f"{paso} nodo(s)"
            print(f"[rep {rep}/{args.repeticiones}] {nombre} ...", flush=True)
            m = medir_base(rep) if paso == "base" else medir_distribuido(paso, rep)
            mediciones.append(m)
            extra = "" if paso == "base" else f", métricas {m['metricas_iguales']}/{m['trabajos']}, reasignaciones {m['reasignaciones']}"
            print(f"    {m['segundos']:.1f} s (procesamiento {m['segundos_procesamiento']} s{extra})", flush=True)
            with open(os.path.join(DIR_SALIDA, "mediciones.json"), "w", encoding="utf-8") as f:
                json.dump(mediciones, f, indent=2)

    filas = resumir(mediciones)
    with open(os.path.join(DIR_SALIDA, "mediciones.json"), "w", encoding="utf-8") as f:
        json.dump({"resumen": filas, "mediciones": mediciones}, f, indent=2)
    escribir_reporte(filas, mediciones, os.path.join(DIR_SALIDA, "reporte_tiempos.md"))
    print("\nResumen:")
    for f in filas:
        print(f"  {f['configuracion']:10s} {f['media_s']:7.1f} ± {f['desv_s']:5.1f} s   reducción {f['reduccion_pct']:5.1f} %")


if __name__ == "__main__":
    main()
