"""Cliente de línea de comandos: el "usuario" del sistema.

Ejemplos:
    python -m sistema.cliente enviar '{"modelo": "cnn", "filtros": 8, "epocas": 3}'
    python -m sistema.cliente grid lineal '{"alpha": [0.01, 0.1, 1], "tipo": ["ridge", "lasso"]}'
    python -m sistema.cliente estado <job_id>
    python -m sistema.cliente grid-estado <grid_id>
    python -m sistema.cliente resultado <job_id> --salida modelos/
    python -m sistema.cliente resumen
    python -m sistema.cliente eventos                  # ver lo que pasa en tiempo real
    python -m sistema.cliente referencia --etiqueta 2nodos   # conjunto de referencia, mide T_distribuido

Variable de entorno COORDINADOR (por omisión localhost:50051).
"""

import argparse
import json
import os
import sys
import time

import grpc

from pipelines.grid import CONJUNTO_REFERENCIA, FIJOS_REFERENCIA
from rpc import entrenamiento_pb2 as pb
from rpc import entrenamiento_pb2_grpc as rpc
from sistema.canal import crear_canal
from sistema.reintentos import con_reintentos

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOMBRE_ESTADO = {v: k for k, v in pb.EstadoJob.items()}
NOMBRE_NODO = {v: k for k, v in pb.EstadoNodo.items()}


def conectar():
    return rpc.CoordinadorStub(crear_canal(os.environ.get("COORDINADOR", "localhost:50051")))


def llamar(metodo, peticion, **kw):
    """Llamada con timeout y reintentos; los errores definitivos se muestran claros y se sale."""
    try:
        return con_reintentos(metodo, peticion, **kw)
    except grpc.RpcError as e:
        sys.exit(f"ERROR {e.code().name}: {e.details()}")


def resumen_metricas(metricas_json):
    if not metricas_json:
        return ""
    m = json.loads(metricas_json)["validacion"]
    return ", ".join(f"{k}={v}" for k, v in m.items() if k in ("rmse", "r2", "exactitud"))


def imprimir_trabajo(t):
    avance = f"época {t.epoca}/{t.epocas_totales}" if t.estado == pb.CORRIENDO else ""
    print(f"  {t.job_id}  {NOMBRE_ESTADO[t.estado]:10s} {t.nodo_id:12s} intentos={t.intentos} "
          f"reasig={t.reasignaciones} {avance} {resumen_metricas(t.metricas_json)}")


# ==================================================================== comandos

def cmd_enviar(stub, args):
    r = llamar(stub.EnviarTrabajo, pb.PeticionTrabajo(config_json=args.config))
    print(f"{r.job_ids[0]}  ({'ya existía' if r.ya_existia[0] else 'encolado'})")


def cmd_grid(stub, args):
    r = llamar(stub.EnviarGrid, pb.PeticionGrid(modelo=args.modelo, malla_json=args.malla, fijos_json=args.fijos))
    print(f"{r.grid_id}: {len(r.job_ids)} trabajos ({sum(r.ya_existia)} ya existían)")


def cmd_estado(stub, args):
    t = llamar(stub.ConsultarTrabajo, pb.ConsultaTrabajo(job_id=args.job_id))
    imprimir_trabajo(t)
    if t.error:
        print("  último error:", t.error.strip().splitlines()[-1])


def cmd_grid_estado(stub, args):
    g = llamar(stub.ConsultarGrid, pb.ConsultaGrid(grid_id=args.grid_id))
    print(f"{g.grid_id} ({g.modelo}): {g.terminados}/{g.total} terminados")
    for t in g.trabajos:
        imprimir_trabajo(t)
    if g.mejor_job_id:
        print(f"MEJOR ({g.criterio}): {g.mejor_job_id}")


def cmd_resultado(stub, args):
    r = llamar(stub.ObtenerResultado, pb.ConsultaTrabajo(job_id=args.job_id), timeout=60)
    carpeta = os.path.join(args.salida, r.job_id)
    os.makedirs(carpeta, exist_ok=True)
    with open(os.path.join(carpeta, r.modelo_nombre), "wb") as f:
        f.write(r.modelo)
    with open(os.path.join(carpeta, "resultado.json"), "w", encoding="utf-8") as f:
        json.dump({"job_id": r.job_id, "config": json.loads(r.config_json), "metricas": json.loads(r.metricas_json),
                   "nodo": r.nodo_id, "segundos": r.segundos}, f, indent=2)
    print(f"modelo y métricas guardados en {carpeta} (entrenado por {r.nodo_id} en {r.segundos:.1f} s)")


def cmd_resumen(stub, args):
    r = llamar(stub.ObtenerResumen, pb.Vacio())
    print(f"pendientes={r.pendientes} corriendo={r.corriendo} terminados={r.terminados} "
          f"fallidos={r.fallidos} reasignaciones={r.reasignados}")
    for n in r.nodos:
        print(f"  {n.nodo_id:14s} {NOMBRE_NODO[n.estado]:8s} último latido hace {n.segundos_desde_latido:4.1f} s  {list(n.job_ids)}")


def cmd_eventos(stub, args):
    nombres = {v: k for k, v in pb.TipoEvento.items()}
    try:
        for ev in stub.SeguirEventos(pb.Vacio()):
            hora = time.strftime("%H:%M:%S", time.localtime(ev.instante))
            extra = f"época {ev.epoca}/{ev.epocas_totales} pérdida {ev.perdida:.4f}" if ev.tipo == pb.TRABAJO_AVANCE else ev.detalle[:100]
            print(f"{hora} {nombres[ev.tipo]:20s} {ev.nodo_id:12s} {ev.job_id:24s} {extra}")
    except KeyboardInterrupt:
        pass
    except grpc.RpcError as e:
        sys.exit(f"ERROR {e.code().name}: {e.details()}")


def cmd_referencia(stub, args):
    """Envía el conjunto de referencia (3 grids, 34 trabajos), espera a que termine y mide el tiempo."""
    inicio = time.time()
    grids = {}
    for modelo, malla in CONJUNTO_REFERENCIA.items():
        r = llamar(stub.EnviarGrid, pb.PeticionGrid(modelo=modelo, malla_json=json.dumps(malla),
                                                   fijos_json=json.dumps(FIJOS_REFERENCIA[modelo])))
        grids[modelo] = r.grid_id
        print(f"{modelo}: {r.grid_id} ({len(r.job_ids)} trabajos, {sum(r.ya_existia)} ya existían)")
        if any(r.ya_existia):
            print("  AVISO: hay trabajos ya hechos; para medir tiempos hay que partir de un coordinador limpio")

    while True:
        estados = {m: llamar(stub.ConsultarGrid, pb.ConsultaGrid(grid_id=g)) for m, g in grids.items()}
        hechos = sum(sum(t.estado in (pb.TERMINADO, pb.FALLIDO) for t in g.trabajos) for g in estados.values())
        total = sum(g.total for g in estados.values())
        print(f"\r{hechos}/{total} trabajos terminados  ({time.time() - inicio:.0f} s)", end="", flush=True)
        if hechos == total:
            break
        time.sleep(1.0)
    t_distribuido = time.time() - inicio
    print(f"\n\nT_distribuido = {t_distribuido:.1f} s")

    trabajos = []
    for modelo, g in estados.items():
        print(f"{modelo}: mejor {g.mejor_job_id} ({g.criterio})")
        for t in g.trabajos:
            trabajos.append({"job_id": t.job_id, "config": json.loads(t.config_json), "estado": NOMBRE_ESTADO[t.estado],
                             "nodo": t.nodo_id, "segundos": t.segundos, "reasignaciones": t.reasignaciones,
                             "metricas": json.loads(t.metricas_json) if t.metricas_json else None})
    resumen = llamar(stub.ObtenerResumen, pb.Vacio())
    informe = {"etiqueta": args.etiqueta, "t_distribuido_segundos": round(t_distribuido, 2),
               "nodos": [n.nodo_id for n in resumen.nodos], "grids": grids, "trabajos": trabajos}
    ruta = os.path.join(RAIZ, "resultados", "distribuido", f"{args.etiqueta}.json")
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(informe, f, indent=2, ensure_ascii=False)
    print(f"Informe: {ruta}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="comando", required=True)
    s = sub.add_parser("enviar"); s.add_argument("config"); s.set_defaults(f=cmd_enviar)
    s = sub.add_parser("grid"); s.add_argument("modelo"); s.add_argument("malla"); s.add_argument("--fijos", default="{}")
    s.set_defaults(f=cmd_grid)
    s = sub.add_parser("estado"); s.add_argument("job_id"); s.set_defaults(f=cmd_estado)
    s = sub.add_parser("grid-estado"); s.add_argument("grid_id"); s.set_defaults(f=cmd_grid_estado)
    s = sub.add_parser("resultado"); s.add_argument("job_id"); s.add_argument("--salida", default="modelos")
    s.set_defaults(f=cmd_resultado)
    s = sub.add_parser("resumen"); s.set_defaults(f=cmd_resumen)
    s = sub.add_parser("eventos"); s.set_defaults(f=cmd_eventos)
    s = sub.add_parser("referencia"); s.add_argument("--etiqueta", default="prueba"); s.set_defaults(f=cmd_referencia)
    args = ap.parse_args()
    args.f(conectar(), args)


if __name__ == "__main__":
    main()
