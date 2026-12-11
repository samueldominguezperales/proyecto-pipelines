"""Patrones Timeout y Retry con backoff exponencial + jitter, para llamadas gRPC.

Toda llamada lleva un plazo (timeout): nunca se espera indefinidamente a la otra parte.
Si falla por una causa pasajera (coordinador reiniciándose, red saturada, plazo vencido),
se reintenta esperando cada vez más (0.25 s, 0.5 s, 1 s, 2 s... hasta un tope) y con un
componente aleatorio (jitter) para que varios nodos no reintenten todos al mismo instante.

Reintentar es seguro porque las operaciones del coordinador son idempotentes: mandar dos veces
el mismo trabajo o el mismo resultado deja el sistema igual que mandarlo una vez.
"""

import random
import time

import grpc

# Errores pasajeros: vale la pena reintentar. Los demás (INVALID_ARGUMENT, NOT_FOUND...) no
# se arreglan reintentando, así que se propagan de inmediato.
REINTENTABLES = {
    grpc.StatusCode.UNAVAILABLE,
    grpc.StatusCode.DEADLINE_EXCEEDED,
    grpc.StatusCode.RESOURCE_EXHAUSTED,
}


def con_reintentos(llamada, peticion, intentos=6, timeout=5.0, base=0.25, tope=8.0, al_reintentar=None):
    """Hace llamada(peticion, timeout=timeout); si falla por algo pasajero, reintenta con backoff."""
    for intento in range(intentos):
        try:
            return llamada(peticion, timeout=timeout)
        except grpc.RpcError as error:
            if error.code() not in REINTENTABLES or intento == intentos - 1:
                raise
            # "Full jitter": espera aleatoria entre 0 y el backoff exponencial de este intento.
            espera = random.uniform(0, min(tope, base * 2 ** intento))
            if al_reintentar:
                al_reintentar(intento + 1, error, espera)
            time.sleep(espera)
