"""Prueba de aislamiento del dashboard: muchos navegadores a la vez.

Abre N conexiones de streaming al dashboard (como N pestañas abiertas) y, mientras tanto, mide
cuánto tarda el coordinador en responder. El dashboard acepta hasta MAX_NAVEGADORES (50) y rechaza
el resto con 503; el coordinador no se entera, porque el dashboard le abre un solo flujo.

Uso (con el sistema levantado):  python -m pruebas.carga_dashboard 60
"""

import sys
import threading
import time
import urllib.error
import urllib.request

import grpc

from rpc import entrenamiento_pb2 as pb
from rpc import entrenamiento_pb2_grpc as rpc

N = int(sys.argv[1]) if len(sys.argv) > 1 else 60
resultados = []
conexiones = []
candado = threading.Lock()


def abrir():
    try:
        r = urllib.request.urlopen("http://localhost:8080/api/flujo", timeout=10)
        r.readline()  # primer renglón del flujo: la conexión quedó abierta
        with candado:
            resultados.append(200)
            conexiones.append(r)
    except urllib.error.HTTPError as e:
        with candado:
            resultados.append(e.code)
    except Exception as e:  # noqa: BLE001
        with candado:
            resultados.append(type(e).__name__)


def latencia_coordinador():
    with grpc.insecure_channel("localhost:50051") as canal:
        stub = rpc.CoordinadorStub(canal)
        t = time.perf_counter()
        stub.ObtenerResumen(pb.Vacio(), timeout=5)
        return (time.perf_counter() - t) * 1000


antes = latencia_coordinador()
hilos = [threading.Thread(target=abrir) for _ in range(N)]
for h in hilos:
    h.start()
for h in hilos:
    h.join()
durante = latencia_coordinador()
print(f"{N} navegadores: {resultados.count(200)} conectados, {resultados.count(503)} rechazados (503), "
      f"otros: {[r for r in resultados if r not in (200, 503)]}")
print(f"respuesta del coordinador: {antes:.1f} ms antes, {durante:.1f} ms con {resultados.count(200)} navegadores abiertos")
for r in conexiones:
    r.close()
