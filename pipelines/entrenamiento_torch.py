"""Bucle de entrenamiento compartido por MLP y CNN, con checkpoints por época.

Dos propiedades importan para el sistema distribuido:

1. Determinismo: con la misma semilla, el mismo trabajo da las mismas métricas en cualquier nodo
   (mismas versiones de bibliotecas y mismo número de hilos).
2. Reanudación exacta: si el nodo cae y el trabajo se reasigna, el nuevo nodo sigue desde el
   último checkpoint y llega EXACTAMENTE al mismo resultado que si no hubiera caído. Para eso el
   orden de los datos de cada época sale de (semilla, época) y no de un generador con estado.
"""

import io
import os

import torch

from pipelines.comun import ruta_temporal

# Hilos de PyTorch por trabajo. Debe ser igual en todos los nodos y en la ejecución de referencia:
# con otro número de hilos las sumas se hacen en otro orden y las métricas cambian en los últimos
# decimales.
HILOS = int(os.environ.get("PIPELINE_HILOS", "4"))


def preparar_torch(semilla):
    torch.set_num_threads(HILOS)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(semilla)  # antes de crear la red: los pesos iniciales dependen de esto


def _orden_epoca(n, semilla, epoca):
    g = torch.Generator().manual_seed(semilla * 100_003 + epoca)
    return torch.randperm(n, generator=g)


def entrenar_red(red, X, y, perdida_fn, config, dir_trabajo, reportar, a_tensor):
    """Entrena `red` con descenso por lotes (Adam). Devuelve la época desde la que se reanudó.

    a_tensor(lote_numpy) convierte un lote de X a tensor float (p. ej. imágenes uint8 -> [0, 1]).
    """
    opt = torch.optim.Adam(red.parameters(), lr=config["tasa_aprendizaje"])
    ruta_ckpt = os.path.join(dir_trabajo, "checkpoint.pt")

    inicio = 0
    if os.path.exists(ruta_ckpt):
        ckpt = torch.load(ruta_ckpt, weights_only=True)
        red.load_state_dict(ckpt["red"])
        opt.load_state_dict(ckpt["opt"])
        inicio = ckpt["epoca"]

    y_t = torch.from_numpy(y)
    n, lote = len(X), config["lote"]
    for epoca in range(inicio, config["epocas"]):
        red.train()
        orden = _orden_epoca(n, config["semilla"], epoca).numpy()
        suma, cuenta = 0.0, 0
        for i in range(0, n, lote):
            idx = orden[i:i + lote]
            opt.zero_grad()
            perdida = perdida_fn(red(a_tensor(X[idx])), y_t[idx])
            perdida.backward()
            opt.step()
            suma += perdida.item() * len(idx)
            cuenta += len(idx)

        # Checkpoint atómico al terminar cada época.
        guardar_modelo(ruta_ckpt, {"epoca": epoca + 1, "red": red.state_dict(), "opt": opt.state_dict()})
        reportar(epoca + 1, config["epocas"], suma / cuenta)
    return inicio


def instalar_checkpoint(dir_trabajo, contenido):
    """Pone en dir_trabajo un checkpoint recibido del coordinador si va más adelante que el local.

    Con nodos en computadoras distintas no hay disco compartido: el coordinador guarda la última
    copia y se la manda al nodo que recibe el trabajo. Devuelve la época desde la que se seguirá.
    """
    remoto = torch.load(io.BytesIO(contenido), weights_only=True)["epoca"]
    ruta = os.path.join(dir_trabajo, "checkpoint.pt")
    if os.path.exists(ruta):
        local = torch.load(ruta, weights_only=True)["epoca"]
        if local >= remoto:
            return local  # el de este disco ya va igual o más adelante
    os.makedirs(dir_trabajo, exist_ok=True)
    tmp = ruta_temporal(ruta)
    with open(tmp, "wb") as f:
        f.write(contenido)
    os.replace(tmp, ruta)
    return remoto


@torch.no_grad()
def predecir(red, X, a_tensor, lote=1024):
    red.eval()
    return torch.cat([red(a_tensor(X[i:i + lote])) for i in range(0, len(X), lote)])


def guardar_modelo(ruta, contenido):
    """Escritura atómica (temporal único + renombrar): nadie lee un archivo a medias."""
    tmp = ruta_temporal(ruta)
    torch.save(contenido, tmp)
    os.replace(tmp, ruta)
