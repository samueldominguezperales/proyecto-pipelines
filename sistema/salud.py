"""Health check del coordinador (lo usa el HEALTHCHECK de Docker).

Sale con código 0 si el coordinador responde una llamada gRPC real en menos de 2 s, y 1 si no.
"""

import os
import sys

import grpc

from rpc import entrenamiento_pb2 as pb
from rpc import entrenamiento_pb2_grpc as rpc

if __name__ == "__main__":
    direccion = os.environ.get("SALUD_DIRECCION", f"localhost:{os.environ.get('PUERTO', 50051)}")
    try:
        with grpc.insecure_channel(direccion) as canal:
            rpc.CoordinadorStub(canal).ObtenerResumen(pb.Vacio(), timeout=2)
    except grpc.RpcError:
        sys.exit(1)
