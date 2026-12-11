"""Dashboard en tiempo real (punto extra).

    Coordinador ──gRPC──> este servidor ──Server-Sent Events──> navegadores

- Mantiene UN flujo gRPC (`SeguirEventos`) con el coordinador y pide una foto completa cada segundo
  (`ObtenerResumen` + `ListarTrabajos`). Lo que recibe lo reparte a todos los navegadores
  conectados. Así, aunque haya 50 visitas, el coordinador ve un solo cliente (bulkhead).
- Corre en su propio contenedor: si el dashboard se cae o se satura, el sistema sigue entrenando.
- El navegador recibe los datos con Server-Sent Events (`/api/flujo`): se actualiza solo, sin
  recargar la página, con menos de un segundo de retraso.
- Gráficas del entrenamiento (dibujadas en el navegador con SVG): pérdida por época de cada trabajo
  CNN y MLP (con las curvas guardadas aquí a partir de los eventos de avance), trabajos terminados
  por nodo y trabajos terminados en el tiempo (historia muestreada cada 2 s).
- Solo usa la biblioteca estándar de Python (y gRPC).

Uso:
    python -m dashboard.servidor          (COORDINADOR=host:puerto, PUERTO_WEB=8080)
"""

import json
import logging
import os
import queue
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import grpc

from rpc import entrenamiento_pb2 as pb
from rpc import entrenamiento_pb2_grpc as rpc
from sistema.canal import crear_canal

log = logging.getLogger("dashboard")

ESTADOS = {v: k for k, v in pb.EstadoJob.items()}
NODOS = {v: k for k, v in pb.EstadoNodo.items()}
TIPOS = {v: k for k, v in pb.TipoEvento.items()}
MAX_NAVEGADORES = int(os.environ.get("MAX_NAVEGADORES", 50))  # bulkhead del propio dashboard
PAGINA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "index.html")


class Estado:
    """Lo que el dashboard sabe del sistema, y la lista de navegadores a los que se lo reparte."""

    def __init__(self, direccion):
        self.direccion = direccion
        self.candado = threading.Lock()
        self.foto = {"conectado": False, "actualizado": 0, "resumen": None, "nodos": [], "trabajos": []}
        self.eventos = deque(maxlen=80)
        self.curvas = {}           # job_id -> [[época, pérdida, nodo], ...] para las gráficas de pérdida
        self.historia = deque(maxlen=1800)  # [instante, terminados, corriendo] cada 2 s (última hora)
        self.navegadores = set()   # una cola por navegador conectado

    # ------------------------------------------------------------ reparto a navegadores

    def publicar(self, tipo, datos):
        mensaje = f"event: {tipo}\ndata: {json.dumps(datos, ensure_ascii=False)}\n\n".encode("utf-8")
        for cola in list(self.navegadores):
            try:
                cola.put_nowait(mensaje)
            except queue.Full:
                pass  # navegador lento: se salta mensajes, nunca frena a los demás

    def foto_completa(self, inicial=True):
        """Foto para los navegadores. La inicial lleva todo el historial (curvas de todos los trabajos,
        eventos e historia); la de cada segundo solo lo que cambia, para no reenviar lo mismo siempre."""
        with self.candado:
            if inicial:
                ids = {t["job_id"] for t in self.foto["trabajos"]}
                extra = {"eventos": list(self.eventos), "historia": list(self.historia)}
            else:
                ids = {t["job_id"] for t in self.foto["trabajos"] if t["estado"] == "CORRIENDO"}
                extra = {"eventos": None, "historia": None, "punto": self.historia[-1] if self.historia else None}
            curvas = {j: list(c) for j, c in self.curvas.items() if j in ids}
            return {**self.foto, "curvas": curvas, **extra}

    # ------------------------------------------------------------ foto periódica

    def bucle_foto(self):
        canal, stub, fallos, vuelta = None, None, 0, 0
        while True:
            vuelta += 1
            if canal is None:
                canal = crear_canal(self.direccion)
                stub = rpc.CoordinadorStub(canal)
            try:
                resumen = stub.ObtenerResumen(pb.Vacio(), timeout=2)
                lista = stub.ListarTrabajos(pb.Vacio(), timeout=2)
                fallos = 0
                with self.candado:
                    self.foto = {
                        "conectado": True,
                        "actualizado": time.time(),
                        "resumen": {"pendientes": resumen.pendientes, "corriendo": resumen.corriendo,
                                    "terminados": resumen.terminados, "fallidos": resumen.fallidos,
                                    "reasignados": resumen.reasignados},
                        "nodos": [{"id": n.nodo_id, "estado": NODOS[n.estado], "trabajos": list(n.job_ids),
                                   "latido_hace": round(n.segundos_desde_latido, 1)} for n in resumen.nodos],
                        "trabajos": [self._trabajo(t) for t in lista.trabajos],
                    }
                    if vuelta % 2 == 0:  # historia para la gráfica "avance en el tiempo"
                        self.historia.append([round(time.time(), 1), resumen.terminados, resumen.corriendo])
            except grpc.RpcError as e:
                fallos += 1
                with self.candado:
                    self.foto = {**self.foto, "conectado": False, "error": e.code().name}
                if fallos % 3 == 0:  # misma lección que en los nodos: canal nuevo tras varios fallos
                    canal.close()
                    canal = None
            self.publicar("estado", self.foto_completa(inicial=False))
            time.sleep(1.0)

    @staticmethod
    def _trabajo(t):
        config = json.loads(t.config_json)
        metricas = json.loads(t.metricas_json) if t.metricas_json else None
        nombre = "exactitud" if config["modelo"] == "cnn" else "r2"
        return {
            "job_id": t.job_id, "modelo": config["modelo"], "estado": ESTADOS[t.estado], "nodo": t.nodo_id,
            "intentos": t.intentos, "reasignaciones": t.reasignaciones, "epoca": t.epoca,
            "epocas_totales": t.epocas_totales, "perdida": round(t.perdida, 4), "segundos": round(t.segundos, 1),
            "metrica": {"nombre": "R²" if nombre == "r2" else "exactitud",
                        "validacion": metricas["validacion"][nombre], "prueba": metricas["prueba"][nombre]} if metricas else None,
            "error": t.error.strip().splitlines()[-1] if t.error else "",
            "config": {k: v for k, v in config.items() if k not in ("modelo", "semilla", "lote", "objetivo",
                                                                   "log_objetivo", "excluir_sin_lidar", "min_visibilidad")},
        }

    # ------------------------------------------------------------ flujo de eventos

    def bucle_eventos(self):
        espera = 1.0
        while True:
            canal = crear_canal(self.direccion)
            try:
                for ev in rpc.CoordinadorStub(canal).SeguirEventos(pb.Vacio()):
                    espera = 1.0
                    self._evento(ev)
            except grpc.RpcError as e:
                log.warning("flujo de eventos cortado (%s); reconectando en %.0f s", e.code().name, espera)
            finally:
                canal.close()
            time.sleep(espera)
            espera = min(espera * 2, 8.0)  # backoff

    def _evento(self, ev):
        datos = {"tipo": TIPOS[ev.tipo], "instante": ev.instante, "nodo": ev.nodo_id, "job_id": ev.job_id,
                 "epoca": ev.epoca, "total": ev.epocas_totales, "perdida": round(ev.perdida, 4), "detalle": ev.detalle}
        with self.candado:
            if ev.tipo == pb.TRABAJO_AVANCE:
                if ev.epocas_totales > 1:  # la regresión lineal no tiene épocas: no hay curva
                    curva = self.curvas.setdefault(ev.job_id, [])
                    # Si el trabajo se reanudó desde un checkpoint (o empezó de cero), las épocas que
                    # se repiten reemplazan a las anteriores.
                    while curva and curva[-1][0] >= ev.epoca:
                        curva.pop()
                    curva.append([ev.epoca, round(ev.perdida, 4), ev.nodo_id])
                return self.publicar("avance", datos)  # el avance no se guarda en el registro: sería ruido
            self.eventos.appendleft(datos)
        self.publicar("evento", datos)


def crear_manejador(estado):
    class Manejador(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _enviar(self, codigo, tipo, cuerpo):
            self.send_response(codigo)
            self.send_header("Content-Type", tipo)
            self.send_header("Content-Length", str(len(cuerpo)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(cuerpo)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                with open(PAGINA, "rb") as f:
                    return self._enviar(200, "text/html; charset=utf-8", f.read())
            if self.path == "/api/estado":
                return self._enviar(200, "application/json; charset=utf-8",
                                    json.dumps(estado.foto_completa(), ensure_ascii=False).encode("utf-8"))
            if self.path == "/api/flujo":
                return self._flujo()
            self._enviar(404, "text/plain; charset=utf-8", b"no encontrado")

        def _flujo(self):
            if len(estado.navegadores) >= MAX_NAVEGADORES:
                return self._enviar(503, "text/plain; charset=utf-8", "demasiadas conexiones".encode("utf-8"))
            cola = queue.Queue(maxsize=200)
            estado.navegadores.add(cola)
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                inicial = json.dumps(estado.foto_completa(), ensure_ascii=False)
                self.wfile.write(f"event: estado\ndata: {inicial}\n\n".encode("utf-8"))
                self.wfile.flush()
                while True:
                    try:
                        mensaje = cola.get(timeout=15)
                    except queue.Empty:
                        mensaje = b": sigo aqui\n\n"  # mantiene viva la conexión
                    self.wfile.write(mensaje)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass  # el navegador se fue
            finally:
                estado.navegadores.discard(cola)

    return Manejador


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    estado = Estado(os.environ.get("COORDINADOR", "localhost:50051"))
    threading.Thread(target=estado.bucle_foto, name="foto", daemon=True).start()
    threading.Thread(target=estado.bucle_eventos, name="eventos", daemon=True).start()
    puerto = int(os.environ.get("PUERTO_WEB", 8080))
    servidor = ThreadingHTTPServer(("0.0.0.0", puerto), crear_manejador(estado))
    servidor.daemon_threads = True
    log.info("dashboard en http://localhost:%d (coordinador %s)", puerto, estado.direccion)
    servidor.serve_forever()


if __name__ == "__main__":
    main()
