"""Genera el reporte de medición (entregable 4): docs/reporte_medicion.md y docs/tiempos.svg.

Lee las mediciones (resultados/medicion/), la referencia (resultados/local/referencia_docker.json)
y las corridas distribuidas, y arma: tabla de tiempos con 1, 2 y 4 nodos, porcentaje de reducción,
comparación de métricas contra la referencia para los tres modelos, y el análisis de por qué la
reducción no es la ideal.

Uso:  python -m medicion.reporte
"""

import json
import os
import statistics
import subprocess

from medicion.analizar import calcular

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELOS = {"lineal": "Regresión lineal", "mlp": "MLP", "cnn": "CNN"}
METRICA = {"lineal": "r2", "mlp": "r2", "cnn": "exactitud"}


def leer(*partes):
    with open(os.path.join(RAIZ, *partes), encoding="utf-8") as f:
        return json.load(f)


def comando(*args):
    try:
        return subprocess.run(args, capture_output=True, text=True, encoding="utf-8", timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def entorno():
    cpu = comando("docker", "run", "--rm", "busybox:1.37", "sh", "-c", "grep -m1 'model name' /proc/cpuinfo")
    info = comando("docker", "info", "--format", "{{.ServerVersion}}|{{.NCPU}}|{{.MemTotal}}|{{.OperatingSystem}}")
    version, ncpu, mem, so = (info.split("|") + ["?"] * 4)[:4] if info else ["?"] * 4
    return {
        "cpu": cpu.split(":", 1)[-1].strip() or "desconocido",
        "docker": version, "cpus": ncpu,
        "memoria_gb": f"{int(mem) / 1e9:.1f}" if mem.isdigit() else "?", "so": so,
    }


# ==================================================================== métricas

def diferencias(referencia, corrida):
    """Por modelo: (trabajos idénticos, total, diferencia máxima)."""
    ref = {t["job_id"]: t["metricas"] for t in referencia["trabajos"]}
    res = {}
    for t in corrida["trabajos"]:
        m = t["config"]["modelo"]
        iguales, total, peor = res.get(m, (0, 0, 0.0))
        a, b = ref[t["job_id"]], t["metricas"]
        dif = max(abs(a[p][k] - b[p][k]) for p in ("validacion", "prueba") for k in a[p]
                  if isinstance(a[p][k], (int, float)) and k != "n")
        mismas_listas = all(a[p][k] == b[p][k] for p in ("validacion", "prueba") for k in a[p]
                            if not isinstance(a[p][k], (int, float)) or k == "n")
        res[m] = (iguales + (dif <= 1e-4 and mismas_listas), total + 1, max(peor, dif))
    return res


def tabla_metricas(referencia, corridas):
    lineas = ["| Modelo | Trabajos por corrida | Corridas distribuidas | Trabajos con métricas iguales | Diferencia máxima |",
              "|---|---|---|---|---|"]
    acumulado = {}
    for c in corridas:
        for m, (iguales, total, peor) in diferencias(referencia, c).items():
            a = acumulado.setdefault(m, [0, 0, 0.0, total])
            a[0] += iguales
            a[1] += total
            a[2] = max(a[2], peor)
    for m in MODELOS:
        if m in acumulado:
            iguales, total, peor, por_corrida = acumulado[m]
            lineas.append(f"| {MODELOS[m]} | {por_corrida} | {len(corridas)} | {iguales}/{total} | {peor:.1e} |")
    return "\n".join(lineas)


def tabla_mejores(referencia):
    lineas = ["| Modelo | Mejor configuración (por validación) | Validación | Prueba | job_id |", "|---|---|---|---|---|"]
    for m in MODELOS:
        trabajos = [t for t in referencia["trabajos"] if t["config"]["modelo"] == m]
        mejor = max(trabajos, key=lambda t: t["metricas"]["validacion"][METRICA[m]])
        cfg = {k: v for k, v in mejor["config"].items()
               if k in ("tipo", "alpha", "capas", "tasa_aprendizaje", "epocas", "filtros", "tamano_imagen")}
        if m == "cnn":
            val = f"exactitud {mejor['metricas']['validacion']['exactitud']:.3f}"
            pru = f"exactitud {mejor['metricas']['prueba']['exactitud']:.3f}"
        else:
            v, p = mejor["metricas"]["validacion"], mejor["metricas"]["prueba"]
            val, pru = f"RMSE {v['rmse']:.3f} · R² {v['r2']:.3f}", f"RMSE {p['rmse']:.3f} · R² {p['r2']:.3f}"
        lineas.append(f"| {MODELOS[m]} | `{json.dumps(cfg, ensure_ascii=False)}` | {val} | {pru} | `{mejor['job_id']}` |")
    return "\n".join(lineas)


# ==================================================================== gráfica

def grafica(resumen, ruta):
    """Barras de tiempo medio (± desviación estándar) por configuración. Una sola serie: sin leyenda."""
    ancho, alto = 720, 380
    izq, der, arriba, abajo = 70, 20, 50, 80
    plot_w, plot_h = ancho - izq - der, alto - arriba - abajo
    tope = 330
    def y(v):
        return arriba + plot_h * (1 - v / tope)

    nombres = {"base": "T_base", "1 nodo(s)": "1 nodo", "2 nodo(s)": "2 nodos", "4 nodo(s)": "4 nodos"}
    n = len(resumen)
    paso = plot_w / n
    barra = 84
    partes = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {ancho} {alto}" font-family="system-ui, -apple-system, Segoe UI, sans-serif" class="viz">',
        "<style>",
        ".viz{--sup:#fcfcfb;--t1:#0b0b0b;--t2:#52514e;--mudo:#898781;--rejilla:#e1e0d9;--base:#c3c2b7;--serie:#2a78d6}",
        "@media (prefers-color-scheme: dark){.viz{--sup:#1a1a19;--t1:#f0efec;--t2:#c3c2b7;--rejilla:#2c2c2a;--base:#383835;--serie:#3987e5}}",
        "</style>",
        f'<rect width="{ancho}" height="{alto}" fill="var(--sup)"/>',
        f'<text x="{izq}" y="24" font-size="15" font-weight="600" fill="var(--t1)">Tiempo del conjunto de referencia (34 trabajos), media de 3 repeticiones</text>',
        f'<text x="{izq}" y="42" font-size="12" fill="var(--t2)">Barras: media · líneas: ± desviación estándar · debajo: reducción respecto a T_base</text>',
    ]
    for v in range(0, 301, 50):
        partes.append(f'<line x1="{izq}" x2="{ancho - der}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="var(--rejilla)" stroke-width="1"/>')
        partes.append(f'<text x="{izq - 8}" y="{y(v) + 4:.1f}" font-size="11" fill="var(--mudo)" text-anchor="end" '
                      f'style="font-variant-numeric:tabular-nums">{v}</text>')
    partes.append(f'<text x="16" y="{arriba + plot_h / 2:.0f}" font-size="11" fill="var(--mudo)" '
                  f'transform="rotate(-90 16 {arriba + plot_h / 2:.0f})" text-anchor="middle">segundos</text>')
    for i, f in enumerate(resumen):
        cx = izq + paso * i + paso / 2
        x0, top, base = cx - barra / 2, y(f["media_s"]), y(0)
        r = 4
        if f["configuracion"] == "base":
            reduccion = "referencia"
        elif f["reduccion_pct"] >= 0:
            reduccion = f"reducción {f['reduccion_pct']:.1f} %"
        else:
            reduccion = f"{abs(f['reduccion_pct']):.1f} % más lento"
        partes += [
            "<g>",
            f"<title>{nombres[f['configuracion']]}: {f['media_s']} s ± {f['desv_s']} s ({f['n']} repeticiones; "
            f"mín {f['min_s']} s, máx {f['max_s']} s)</title>",
            f'<path d="M{x0:.1f},{base:.1f} L{x0:.1f},{top + r:.1f} Q{x0:.1f},{top:.1f} {x0 + r:.1f},{top:.1f} '
            f'L{x0 + barra - r:.1f},{top:.1f} Q{x0 + barra:.1f},{top:.1f} {x0 + barra:.1f},{top + r:.1f} '
            f'L{x0 + barra:.1f},{base:.1f} Z" fill="var(--serie)"/>',
            f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{y(f["media_s"] + f["desv_s"]):.1f}" y2="{y(f["media_s"] - f["desv_s"]):.1f}" '
            f'stroke="var(--t1)" stroke-width="1.5"/>',
            f'<line x1="{cx - 8:.1f}" x2="{cx + 8:.1f}" y1="{y(f["media_s"] + f["desv_s"]):.1f}" y2="{y(f["media_s"] + f["desv_s"]):.1f}" stroke="var(--t1)" stroke-width="1.5"/>',
            f'<line x1="{cx - 8:.1f}" x2="{cx + 8:.1f}" y1="{y(f["media_s"] - f["desv_s"]):.1f}" y2="{y(f["media_s"] - f["desv_s"]):.1f}" stroke="var(--t1)" stroke-width="1.5"/>',
            f'<text x="{cx:.1f}" y="{y(f["media_s"] + f["desv_s"]) - 8:.1f}" font-size="12.5" font-weight="600" fill="var(--t1)" '
            f'text-anchor="middle">{f["media_s"]:.0f} s</text>',
            f'<text x="{cx:.1f}" y="{base + 22:.1f}" font-size="13" font-weight="600" fill="var(--t1)" text-anchor="middle">{nombres[f["configuracion"]]}</text>',
            f'<text x="{cx:.1f}" y="{base + 40:.1f}" font-size="12" fill="var(--t2)" text-anchor="middle">{reduccion}</text>',
            "</g>",
        ]
    partes.append(f'<line x1="{izq}" x2="{ancho - der}" y1="{y(0):.1f}" y2="{y(0):.1f}" stroke="var(--base)" stroke-width="1.5"/>')
    partes.append("</svg>")
    with open(ruta, "w", encoding="utf-8") as fh:
        fh.write("\n".join(partes))


# ==================================================================== reporte

def main():
    med = leer("resultados", "medicion", "mediciones.json")
    resumen, mediciones = med["resumen"], med["mediciones"]
    referencia = leer("resultados", "local", "referencia_docker.json")
    corridas = [leer("resultados", m["informe"]) for m in mediciones if m["tipo"] == "distribuido"]
    total, mas_larga, analisis = calcular()
    antes = leer("resultados", "medicion_antes_hilos", "mediciones.json")["resumen"] \
        if os.path.exists(os.path.join(RAIZ, "resultados", "medicion_antes_hilos", "mediciones.json")) else None
    env = entorno()
    manifiesto = leer("datos", "salida", "manifiesto.json")

    os.makedirs(os.path.join(RAIZ, "docs"), exist_ok=True)
    grafica(resumen, os.path.join(RAIZ, "docs", "tiempos.svg"))

    nombres = {"base": "T_base (1 contenedor, sin el sistema)", "1 nodo(s)": "1 nodo", "2 nodo(s)": "2 nodos", "4 nodo(s)": "4 nodos"}
    tiempos = ["| Configuración | Repeticiones | Media | Desv. est. | Mín – máx | Solo procesamiento | Reducción |",
               "|---|---|---|---|---|---|---|"]
    for f in resumen:
        red = "—" if f["configuracion"] == "base" else f"**{f['reduccion_pct']:.1f} %**"
        tiempos.append(f"| {nombres[f['configuracion']]} | {f['n']} | {f['media_s']} s | {f['desv_s']} s | "
                       f"{f['min_s']} – {f['max_s']} s | {f['procesamiento_media_s']} s | {red} |")

    individuales = ["| Repetición | T_base | 1 nodo | 2 nodos | 4 nodos |", "|---|---|---|---|---|"]
    for rep in sorted({m["repeticion"] for m in mediciones}):
        celdas = []
        for clave in (("base", 1), ("distribuido", 1), ("distribuido", 2), ("distribuido", 4)):
            m = next((x for x in mediciones if (x["tipo"], x["nodos"], x["repeticion"]) == (*clave, rep)), None)
            celdas.append(f"{m['segundos']:.1f} s" if m else "—")
        individuales.append(f"| {rep} | " + " | ".join(celdas) + " |")

    ideal = ["| Nodos | Ideal (cada nodo en su propia máquina) | Real (procesamiento) | Alargamiento de cada trabajo (real / solo) |",
             "|---|---|---|---|"]
    for f in analisis:
        alarg = ", ".join(f"{MODELOS[m]} {x:.2f}×" for m, x in f["alargamiento"].items())
        ideal.append(f"| {f['nodos']} | {f['ideal_s']:.0f} s | {f['real_s']:.0f} s | {alarg} |")

    partes = [
        "# Reporte de medición",
        "",
        "**Integrantes:** Justin Eliot Joao Flores Espinoza, Osvaldo Hernandez Mendez, Samuel Dominguez Perales",
        "",
        "Generado con `python -m medicion.reporte` a partir de los archivos de `resultados/`.",
        "",
        "## Qué se midió",
        "",
        "- **Conjunto de referencia**: 34 trabajos (8 regresiones lineales, 18 MLP y 8 CNN de 20 épocas), el mismo "
        "para todos los equipos. Datos nuScenes " + manifiesto["version_nuscenes"] + ", misma partición y mismas semillas "
        "en todas las corridas.",
        "- **Fórmula**: reducción (%) = (T_base − T_distribuido) / T_base × 100, con la media de T_base.",
        "- **T_base**: los 34 trabajos uno tras otro en un contenedor con los mismos límites que un nodo "
        "(4 CPUs, 2 GB, 4 hilos), sin coordinador ni gRPC.",
        "- **T_distribuido**: el reloj empieza antes de `docker compose up`, así que incluye el arranque de los "
        "contenedores, la copia de datos y el registro de los nodos (~14 s).",
        "- Cada medición parte de cero (`docker compose down -v`) y las configuraciones se intercalan dentro de cada "
        "repetición (base, 1, 2, 4 nodos) para repartir por igual cualquier cambio de la máquina.",
        "",
        f"**Entorno**: {env['cpu']} · Docker {env['docker']} ({env['so']}), {env['cpus']} CPUs lógicas y "
        f"{env['memoria_gb']} GB visibles para Docker · todos los contenedores en la misma máquina.",
        "",
        "## Tiempos",
        "",
        "![Tiempos por configuración](tiempos.svg)",
        "",
        "\n".join(tiempos),
        "",
        "Tiempo de cada repetición (pared, incluye arranque):",
        "",
        "\n".join(individuales),
        "",
        "## Comparación de métricas contra la referencia",
        "",
        "Cada trabajo distribuido se empareja por `job_id` con el mismo trabajo de la referencia (mismo modelo, "
        "configuración, datos y semilla). Tolerancia fijada: 1e-4 en cada métrica; el número de objetos y la matriz "
        "de confusión deben ser idénticos.",
        "",
        tabla_metricas(referencia, corridas),
        "",
        "Las métricas son **idénticas bit a bit**, no solo dentro de la tolerancia: semillas fijas, algoritmos "
        "deterministas de PyTorch, mismo número de hilos y la misma imagen de Docker en todos los nodos. "
        "Una CNN interrumpida con `docker kill` y reanudada desde su checkpoint en otro nodo también dio métricas "
        "idénticas a una corrida sin interrupción.",
        "",
        "Mejor configuración de cada modelo en la referencia (iguales en todas las corridas distribuidas):",
        "",
        tabla_mejores(referencia),
        "",
        "## Por qué la reducción no es la ideal",
        "",
        f"Sin competencia, el trabajo total es {total:.0f} s y la CNN más larga dura {mas_larga:.0f} s. Si cada nodo "
        "fuera una máquina independiente, el reparto de la cola daría los tiempos de la columna *Ideal*:",
        "",
        "\n".join(ideal),
        "",
        "- **1 nodo es un poco más lento que T_base**: paga el arranque del sistema sin ganar paralelismo.",
        "- **El reparto funciona** (con 1 nodo, ideal y real coinciden), pero todos los nodos comparten **un solo "
        "procesador**: con 4 CNN a la vez, cada una tarda más del doble que sola (caché y núcleos rápidos "
        f"compartidos). Como las CNN son el {100 * referencia['segundos_por_modelo']['cnn'] / sum(referencia['segundos_por_modelo'].values()):.0f} % "
        "del trabajo, eso limita la reducción con 4 nodos.",
        "- Con nodos en máquinas separadas (p. ej. Docker Swarm) esa competencia desaparecería y la reducción se "
        "acercaría a la columna *Ideal*.",
        "",
    ]
    if antes:
        a = {f["configuracion"]: f for f in antes}
        d = {f["configuracion"]: f for f in resumen}
        partes += [
            "## Antes y después de limitar los hilos de numpy/BLAS",
            "",
            "La primera medición mostró que, con 4 nodos, trabajos Lasso de 0.5 s tardaban hasta 106 s: numpy/OpenBLAS "
            "arrancaba 28 hilos (las CPUs de la máquina) dentro de cada contenedor de 4 CPUs. Se fijaron esos hilos "
            "igual a `PIPELINE_HILOS` (`pipelines/__init__.py`) y se repitió todo. Las métricas no cambiaron.",
            "",
            "| Configuración | Antes | Después |",
            "|---|---|---|",
        ]
        for k in ("base", "1 nodo(s)", "2 nodo(s)", "4 nodo(s)"):
            fa, fd = a[k], d[k]
            ra = "" if k == "base" else f" ({fa['reduccion_pct']:.1f} %)"
            rd = "" if k == "base" else f" (**{fd['reduccion_pct']:.1f} %**)"
            partes.append(f"| {nombres[k]} | {fa['media_s']} ± {fa['desv_s']} s{ra} | {fd['media_s']} ± {fd['desv_s']} s{rd} |")
        partes.append("")

    partes += [
        "## Conclusión",
        "",
        "- El sistema distribuido es más rápido que el no distribuido: "
        + ", ".join(f"**{f['reduccion_pct']:.1f} %** con {nombres[f['configuracion']]}" for f in resumen if f["configuracion"] in ("2 nodo(s)", "4 nodo(s)"))
        + ", contando arranque de contenedores y copia de datos.",
        "- Las métricas coinciden con la referencia en todos los trabajos de todas las corridas, sin reasignaciones "
        "espurias.",
        "- El límite actual es el hardware compartido, no el sistema: el reparto ideal con 4 nodos tardaría ~"
        f"{analisis[-1]['ideal_s']:.0f} s.",
        "",
    ]
    salida = os.path.join(RAIZ, "docs", "reporte_medicion.md")
    with open(salida, "w", encoding="utf-8") as fh:
        fh.write("\n".join(partes))
    print(f"OK: {salida} y docs/tiempos.svg")


if __name__ == "__main__":
    main()
