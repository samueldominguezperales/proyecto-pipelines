"""Genera el código Python de gRPC a partir de rpc/entrenamiento.proto.

Uso (desde la raíz del repositorio):
    python -m rpc.generar

Produce rpc/entrenamiento_pb2.py (mensajes) y rpc/entrenamiento_pb2_grpc.py (servicio).
Se corre de nuevo cada vez que cambia el .proto.
"""

import os
import sys

from grpc_tools import protoc

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    # Con -I en la raíz y el .proto dentro de rpc/, el código generado importa
    # "from rpc import entrenamiento_pb2", que funciona como paquete de Python.
    codigo = protoc.main([
        "grpc_tools.protoc",
        f"-I{RAIZ}",
        f"--python_out={RAIZ}",
        f"--grpc_python_out={RAIZ}",
        os.path.join(RAIZ, "rpc", "entrenamiento.proto"),
    ])
    if codigo != 0:
        sys.exit(f"protoc falló con código {codigo}")
    print("OK: rpc/entrenamiento_pb2.py y rpc/entrenamiento_pb2_grpc.py generados")
