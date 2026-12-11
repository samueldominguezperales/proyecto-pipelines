"""Genera docs/bitacora.md a partir de las definiciones (hipótesis, conclusiones) y de los
resultados guardados por experimentos/correr.py y por la medición (conjunto de referencia).

Uso:  python -m experimentos.bitacora
"""

import json
import os

from experimentos.definiciones import EXPERIMENTOS, REFERENCIA
from pipelines.comun import DEFAULTS
from pipelines.datos import NUMERICAS

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLASES = ["vehículo", "peatón", "otros"]


def leer(*partes):
    with open(os.path.join(RAIZ, *partes), encoding="utf-8") as f:
        return json.load(f)


def nodo_corto(n):
    return n[:6] if n else "—"


def describir_datos(trabajos, manifiesto):
    config = trabajos[0]["config"]
    modelo = config["modelo"]
    p = manifiesto["particion"]
    particion = (f"por escena: entrenamiento {len(p['entrenamiento'])} escenas, validación {', '.join(p['validacion'])}, "
                 f"prueba {', '.join(p['prueba'])}")
    if modelo == "cnn":
        # un grid puede probar varios tamaños de imagen: se nombran todos, no solo el del primer trabajo
        tamanos = " y ".join(str(x) for x in sorted({t["config"]["tamano_imagen"] for t in trabajos}))
        return (f"CNN sobre `recortes.npy` (recortes de cámara reducidos a {tamanos} px), 3 clases "
                f"(vehículo, peatón, otros), visibilidad mínima {config['min_visibilidad']}. nuScenes "
                f"{manifiesto['version_nuscenes']}; partición {particion}.")
    objetivo = config["objetivo"] + (" (en escala log(1 + y))" if config["log_objetivo"] else "")
    return (f"{'Regresión lineal' if modelo == 'lineal' else 'MLP'} sobre `objetos.csv`. Variable a predecir: "
            f"{objetivo}. Variables de entrada: {', '.join(NUMERICAS)} y la categoría en one-hot. nuScenes "
            f"{manifiesto['version_nuscenes']}; partición {particion}.")


def fmt(v):
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, list):
        return "[" + ", ".join(str(x) for x in v) + "]"
    return str(v)


def tabla(trabajos, variables, mejor):
    modelo = trabajos[0]["config"]["modelo"]
    if modelo == "cnn":
        cols = ["exactitud val.", "exactitud prueba"]
    else:
        cols = ["RMSE val.", "R² val.", "RMSE prueba", "R² prueba"]
    cab = variables + cols + ["pérdida final", "segundos", "nodo", "job_id"]
    filas = ["| " + " | ".join(cab) + " |", "|" + "---|" * len(cab)]
    for t in trabajos:
        m = t["metricas"]
        if m is None:
            valores = ["—"] * len(cols)
        elif modelo == "cnn":
            valores = [f"{m['validacion']['exactitud']:.3f}", f"{m['prueba']['exactitud']:.3f}"]
        else:
            valores = [f"{m['validacion']['rmse']:.3f}", f"{m['validacion']['r2']:.3f}",
                       f"{m['prueba']['rmse']:.3f}", f"{m['prueba']['r2']:.3f}"]
        marca = " **(mejor)**" if t["job_id"] == mejor else ""
        perdida = f"{t['perdida_final']:.4f}" if t.get("perdida_final") else "—"
        filas.append("| " + " | ".join([fmt(t["config"][v]) for v in variables] + valores +
                                        [perdida, f"{t['segundos']:.1f}", nodo_corto(t["nodo"]), f"`{t['job_id']}`{marca}"]) + " |")
    return "\n".join(filas)


def matriz(m):
    filas = ["| real \\ predicha | " + " | ".join(CLASES) + " |", "|---|---|---|---|"]
    for c, fila in zip(CLASES, m):
        filas.append(f"| {c} | " + " | ".join(str(x) for x in fila) + " |")
    return "\n".join(filas)


def seccion(exp, grids, manifiesto):
    out = [f"## {exp['id']} — {exp['titulo']}", ""]
    ids = [t["job_id"] for g in grids for t in g["trabajos"]]
    nodos = sorted({nodo_corto(t["nodo"]) for g in grids for t in g["trabajos"]})
    out += [f"**ID:** {exp['id']} · {len(ids)} trabajos · grids {', '.join('`' + g['grid_id'] + '`' for g in grids)} · "
            f"nodos que los corrieron: {', '.join(nodos)} (job_id de cada trabajo en la tabla)", ""]
    out += ["**Hipótesis** (escrita antes de correr):", "", exp["hipotesis"], ""]
    for g in grids:
        trabajos = g["trabajos"]
        config = trabajos[0]["config"]
        modelo = config["modelo"]
        variables = sorted({k for t in trabajos for k in t["config"] if len({json.dumps(x['config'].get(k)) for x in trabajos}) > 1})
        fijos = {k: v for k, v in config.items() if k not in variables and k != "modelo" and v != DEFAULTS[modelo].get(k, object())}
        out += [f"### Grid `{g['grid_id']}` — {modelo}", ""]
        out += ["**Modelo y datos:** " + describir_datos(trabajos, manifiesto), ""]
        out += [f"**Configuración:** varía {', '.join(variables) or '—'}; fijos distintos del valor por omisión: "
                f"{json.dumps(fijos, ensure_ascii=False) if fijos else 'ninguno'}; semilla {config['semilla']}. "
                f"Valores por omisión de {modelo}: `{json.dumps({k: v for k, v in DEFAULTS[modelo].items()}, ensure_ascii=False)}`.", ""]
        out += [f"**Resultados** ({g['criterio']}):", "", tabla(trabajos, variables, g["mejor_job_id"]), ""]
        mejor = next((t for t in trabajos if t["job_id"] == g["mejor_job_id"]), None)
        if modelo == "cnn" and mejor:
            out += [f"Matriz de confusión en prueba del mejor (`{mejor['job_id']}`):", "", matriz(mejor["metricas"]["prueba"]["matriz_confusion"]), ""]
    out += ["**Conclusión:**", "", exp["conclusion"] or "_(pendiente)_", ""]
    return "\n".join(out)


def grids_de_referencia(informe):
    por_modelo = {}
    for t in informe["trabajos"]:
        por_modelo.setdefault(t["config"]["modelo"], []).append({**t, "perdida_final": None})
    criterio = {"lineal": ("r2", "max validacion.r2"), "mlp": ("r2", "max validacion.r2"), "cnn": ("exactitud", "max validacion.exactitud")}
    grids = []
    for modelo, trabajos in por_modelo.items():
        metrica, texto = criterio[modelo]
        mejor = max(trabajos, key=lambda t: t["metricas"]["validacion"][metrica])["job_id"]
        grids.append({"grid_id": informe["grids"][modelo], "criterio": texto, "mejor_job_id": mejor, "trabajos": trabajos})
    return grids


def main():
    manifiesto = leer("datos", "salida", "manifiesto.json")
    partes = [
        "# Bitácora de experimentos",
        "",
        "Todos los trabajos se enviaron **a través del sistema distribuido** (coordinador + nodos en Docker), "
        "no a mano. El nodo que corrió cada trabajo es el id de su contenedor. Cada experimento registra: ID y "
        "job_id, hipótesis, modelo y datos, configuración (hiperparámetros y semilla), resultados (métricas en "
        "validación y prueba, tiempo de entrenamiento y nodo) y conclusión.",
        "",
        "> Las hipótesis se escribieron antes de correr cada experimento. Hipótesis y conclusiones son "
        "**borradores**: el equipo debe revisarlos y reescribirlos con sus propias palabras.",
        "",
        f"Datos: nuScenes {manifiesto['version_nuscenes']}, {manifiesto['filas']} objetos, "
        f"{manifiesto['recortes']['forma'][0]} recortes; versión de los datos (hash) en `datos/salida/manifiesto.json`.",
        "",
    ]
    partes.append(seccion(REFERENCIA, grids_de_referencia(leer("resultados", *REFERENCIA["fuente"].split("/"))), manifiesto))
    for exp in EXPERIMENTOS:
        ruta = os.path.join(RAIZ, "resultados", "experimentos", f"{exp['id']}.json")
        if not os.path.exists(ruta):
            partes.append(f"## {exp['id']} — {exp['titulo']}\n\n_(aún no se ha corrido)_\n")
            continue
        partes.append(seccion(exp, leer(ruta)["grids"], manifiesto))

    os.makedirs(os.path.join(RAIZ, "docs"), exist_ok=True)
    salida = os.path.join(RAIZ, "docs", "bitacora.md")
    with open(salida, "w", encoding="utf-8") as f:
        f.write("\n".join(partes))
    print(f"OK: {salida}")


if __name__ == "__main__":
    main()
