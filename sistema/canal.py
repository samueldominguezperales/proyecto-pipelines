"""Canal gRPC compartido por los nodos y el cliente.

Cuando la conexión se pierde (p. ej. el coordinador se reinicia), gRPC reintenta conectarse
esperando cada vez más: por omisión hasta 120 s. Mientras espera, TODAS las llamadas fallan al
instante con UNAVAILABLE, aunque el coordinador ya esté de vuelta. En el ensayo de la demo, un nodo
quedó así más de 30 s después de que el coordinador volvió, y su trabajo se reasignó sin necesidad.

Aquí se limita esa espera a 2 s: tras una caída del coordinador, los nodos se reconectan en
segundos. (Es el mismo patrón de backoff, pero con un tope adecuado a este sistema.)
"""

import grpc

MAX_MENSAJE = 64 * 1024 * 1024  # los modelos entrenados viajan como bytes

OPCIONES = [
    ("grpc.max_send_message_length", MAX_MENSAJE),
    ("grpc.max_receive_message_length", MAX_MENSAJE),
    ("grpc.initial_reconnect_backoff_ms", 500),
    ("grpc.min_reconnect_backoff_ms", 500),
    ("grpc.max_reconnect_backoff_ms", 2000),
]


def crear_canal(direccion, aparte=False):
    """aparte=True abre su PROPIA conexión TCP (gRPC normalmente comparte una entre canales al mismo
    destino). Se usa para que los latidos no esperen detrás de un mensaje grande (checkpoint o
    modelo) cuando la red entre computadoras es lenta."""
    opciones = OPCIONES + ([("grpc.use_local_subchannel_pool", 1)] if aparte else [])
    return grpc.insecure_channel(direccion, options=opciones)
