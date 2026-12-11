"""Nodo (worker): pide trabajos al coordinador y los ejecuta.

Ciclo de vida:
  1. Revisa sus datos (health check local), arranca sus procesos trabajadores y se registra con
     su capacidad por modelo (bulkhead).
  2. Un hilo manda latidos cada pocos segundos con la lista de trabajos que está corriendo, y
     obedece las cancelaciones que le devuelve el coordinador.
  3. El hilo principal, cuando tiene un hueco libre, pide trabajo (consumidores competidores) y se
     lo pasa a un PROCESO TRABAJADOR libre. Un proceso aparte por hueco porque:
       - se puede cancelar de verdad (terminate) si el coordinador lo reasigna;
       - si el entrenamiento revienta (memoria, error de PyTorch), el nodo sigue vivo;
       - cada trabajo usa sus propios hilos de PyTorch sin pelear por el GIL.
     Los trabajadores son PERSISTENTES: importan PyTorch una sola vez al arrancar y luego reciben
     un trabajo tras otro. (Arrancar un proceso nuevo por trabajo costaba ~2 s por trabajo.)
  4. Reenvía el avance (época, pérdida) y al final el resultado con el modelo, con reintentos.

Los checkpoints viven en DIR_TRABAJOS/<job_id>/ (en una sola computadora, un volumen compartido por
todos los nodos) y además se suben al coordinador al terminar cada época. Si este nodo cae, el que
reciba el trabajo sigue desde la última época guardada, aunque esté en otra computadora.

Uso:
    python -m sistema.nodo
Variables de entorno: COORDINADOR (host:puerto), NODO_ID o MAQUINA, DIR_DATOS, DIR_TRABAJOS,
CAPACIDAD ("lineal=1,mlp=1,cnn=1"), MAX_TRABAJOS, PIPELINE_HILOS, ARCHIVO_SALUD.
"""

import json
import logging
import multiprocessing as mp
import multiprocessing.connection as mp_connection
import os
import signal
import socket
import threading
import time
import traceback

import grpc

from pipelines.comun import job_id as calcular_job_id, version_datos
from rpc import entrenamiento_pb2 as pb
from rpc import entrenamiento_pb2_grpc as rpc
from sistema.canal import crear_canal
from sistema.reintentos import con_reintentos

log = logging.getLogger("nodo")


# ==================================================================== proceso trabajador

def _bucle_trabajador(entrada, salida):
    """Proceso hijo persistente: recibe trabajos por `entrada` y avisa por `salida` (avance, ok o error)."""
    # Se importan aquí y una sola vez: PyTorch y scikit-learn solo se cargan en los trabajadores.
    from pipelines import cnn, lineal, mlp  # noqa: F401  (precarga)
    from pipelines.comun import ejecutar
    from pipelines.entrenamiento_torch import instalar_checkpoint

    while True:
        tarea = entrada.recv()
        if tarea is None:
            return
        job_id, config, dir_datos, dir_trabajo, checkpoint = tarea
        try:
            if checkpoint:  # copia del coordinador (de un intento en otra computadora)
                instalar_checkpoint(dir_trabajo, checkpoint)

            def reportar(epoca, total, perdida):
                # El checkpoint de esta época ya está en disco: se manda junto con el avance para
                # que el nodo suba al coordinador exactamente el de la época `epoca`.
                ruta = os.path.join(dir_trabajo, "checkpoint.pt")
                contenido = None
                if os.path.exists(ruta):
                    with open(ruta, "rb") as f:
                        contenido = f.read()
                salida.send(("avance", job_id, (epoca, total, perdida, contenido)))

            salida.send(("ok", job_id, ejecutar(config, dir_datos, dir_trabajo, reportar)))
        except Exception:
            salida.send(("error", job_id, traceback.format_exc()))


class Trabajador:
    """Un proceso hijo con sus PROPIOS canales (pipes). Si hay que matarlo a media escritura, solo
    se rompen sus canales, que se descartan; con una cola compartida se corrompería para todos."""

    def __init__(self, ctx):
        self.recibe_tarea, self.envia_tarea = ctx.Pipe(duplex=False)
        self.recibe_msj, self.envia_msj = ctx.Pipe(duplex=False)
        self.proceso = ctx.Process(target=_bucle_trabajador, args=(self.recibe_tarea, self.envia_msj), daemon=True)
        self.proceso.start()
        self.job_id = None

    def dar(self, tarea):
        self.envia_tarea.send(tarea)

    def matar(self):
        self.proceso.terminate()
        self.proceso.join(timeout=5)


class SubidorCheckpoints:
    """Hilo que sube al coordinador el último checkpoint de cada trabajo sin frenar el entrenamiento.

    Si mientras sube uno llegan varias épocas nuevas, solo se manda la más reciente. Si una subida
    falla no se reintenta: la siguiente época manda una copia más nueva.

    Con computadoras en casas distintas la subida de internet es lenta (un checkpoint de CNN pesa
    ~6 MB). En la primera prueba con 3 computadoras, subir uno por época llenaba la conexión y los
    latidos llegaban tarde: el coordinador daba al nodo por caído sin estarlo. Por eso:
      - va por su PROPIA conexión (no comparte la de los latidos);
      - sube como máximo uno cada CHECKPOINT_CADA_S segundos (30) y espera al menos 3 veces lo que
        tardó el anterior, así nunca ocupa más de ~1/4 de la conexión.
    """

    def __init__(self, nodo, cada_s=30.0):
        self.nodo = nodo
        self.cada_s = cada_s
        self.stub = rpc.CoordinadorStub(crear_canal(nodo.direccion, aparte=True))
        self.pendientes = {}           # job_id -> (época, bytes): solo el más reciente
        self.proxima = 0.0             # no subir antes de este instante
        self.cond = threading.Condition()
        threading.Thread(target=self._bucle, name="checkpoints", daemon=True).start()

    def avisar(self, job_id, epoca, contenido):
        with self.cond:
            self.pendientes[job_id] = (epoca, contenido)
            self.cond.notify()

    def _bucle(self):
        while True:
            with self.cond:
                while not self.pendientes or time.time() < self.proxima:
                    self.cond.wait(None if not self.pendientes else self.proxima - time.time())
                job_id, (epoca, contenido) = self.pendientes.popitem()
            with self.nodo.candado:
                if job_id not in self.nodo.corriendo:
                    continue  # terminó o se canceló mientras esperaba
            inicio = time.time()
            try:
                self.stub.SubirCheckpoint(pb.Checkpoint(nodo_id=self.nodo.nodo_id, job_id=job_id, epoca=epoca,
                                                        contenido=contenido), timeout=120.0)
            except grpc.RpcError as e:
                log.warning("no se pudo subir el checkpoint de %s (época %d): %s", job_id, epoca, e.code().name)
            tardo = time.time() - inicio
            self.proxima = time.time() + max(self.cada_s, 3 * tardo)


# ==================================================================== nodo

def leer_capacidad(texto):
    return {m: int(n) for m, n in (par.split("=") for par in texto.split(",") if par.strip())}


class Nodo:
    def __init__(self, direccion, nodo_id, dir_datos, dir_trabajos, capacidad, max_trabajos, archivo_salud=None):
        self.nodo_id = nodo_id
        self.dir_datos, self.dir_trabajos = dir_datos, dir_trabajos
        self.capacidad, self.max_trabajos = capacidad, max_trabajos
        self.archivo_salud = archivo_salud
        self.direccion = direccion
        self.canal = crear_canal(direccion)
        self.stub = rpc.CoordinadorStub(self.canal)
        # Los latidos van por su propia conexión: nunca esperan detrás de un modelo o checkpoint
        # que se está subiendo por una red lenta.
        self.canal_latido = crear_canal(direccion, aparte=True)
        self.stub_latido = rpc.CoordinadorStub(self.canal_latido)
        self.ctx = mp.get_context("spawn")
        self.trabajadores = []
        self.corriendo = {}                # job_id -> {"trabajador", "modelo", "inicio"}
        self.candado = threading.Lock()
        self.intervalo_latido = 2.0
        self.parar = threading.Event()
        self.version = None

    # ---------------------------------------------------------------- salud y registro

    def revisar_salud(self):
        """Health check local: ¿tengo los datos preparados? Sin datos, el nodo no está listo."""
        for archivo in ("objetos.csv", "recortes.npy", "recortes_meta.csv", "manifiesto.json"):
            if not os.path.exists(os.path.join(self.dir_datos, archivo)):
                raise RuntimeError(f"faltan los datos preparados: {archivo} en {self.dir_datos}")
        self.version = version_datos(self.dir_datos)
        os.makedirs(self.dir_trabajos, exist_ok=True)

    def registrar(self):
        r = con_reintentos(self.stub.Registrar, pb.InfoNodo(nodo_id=self.nodo_id, capacidad=self.capacidad,
                                                           cpus=os.cpu_count() or 1, max_trabajos=self.max_trabajos),
                           intentos=1000, tope=5.0,
                           al_reintentar=lambda i, e, s: log.warning("coordinador no disponible (%s), reintento en %.1f s", e.code().name, s))
        self.intervalo_latido = r.intervalo_latido_s or 2.0
        if self.archivo_salud:  # para el HEALTHCHECK de Docker
            with open(self.archivo_salud, "w") as f:
                f.write(self.nodo_id)
        log.info("registrado como %s, capacidad %s, máx. %d trabajos a la vez", self.nodo_id, self.capacidad, self.max_trabajos)

    # ---------------------------------------------------------------- latidos

    def _reconectar(self):
        """Descarta el canal gRPC y crea uno nuevo.

        En el ensayo de la demo, tras un `docker kill` del coordinador el canal viejo de los nodos se
        quedaba intentando conectarse sin lograrlo (minutos), aunque el coordinador ya había vuelto y
        un canal nuevo conectaba al instante. Reconectar desde cero lo resuelve.
        """
        viejos = (self.canal, self.canal_latido)
        self.canal = crear_canal(self.direccion)
        self.stub = rpc.CoordinadorStub(self.canal)
        self.canal_latido = crear_canal(self.direccion, aparte=True)
        self.stub_latido = rpc.CoordinadorStub(self.canal_latido)
        for viejo in viejos:
            viejo.close()

    def _bucle_latidos(self):
        fallos_seguidos = 0
        while not self.parar.wait(self.intervalo_latido):
            with self.candado:
                ids = sorted(self.corriendo)
            try:
                # Un latido no se reintenta: si falla, el siguiente llega en unos segundos.
                r = self.stub_latido.Latido(pb.PeticionLatido(nodo_id=self.nodo_id, job_ids=ids, listo=True), timeout=3.0)
                fallos_seguidos = 0
            except grpc.RpcError as e:
                fallos_seguidos += 1
                log.warning("latido fallido: %s", e.code().name)
                if fallos_seguidos % 3 == 0:
                    log.warning("%d latidos fallidos seguidos: se crea un canal gRPC nuevo", fallos_seguidos)
                    self._reconectar()
                continue
            if not r.registrado:
                log.warning("el coordinador no me conoce (¿se reinició?): me registro de nuevo")
                self.registrar()
            for jid in r.cancelar:
                self.cancelar(jid, "el coordinador lo reasignó a otro nodo")

    def cancelar(self, job_id, motivo):
        with self.candado:
            info = self.corriendo.pop(job_id, None)
            if info is None:
                return
            t = info["trabajador"]
            # Única forma segura de parar un entrenamiento a medias: matar su proceso y arrancar
            # un trabajador nuevo en su lugar.
            self._reemplazar(t)
        log.warning("trabajo %s cancelado: %s", job_id, motivo)

    def _reemplazar(self, t):
        """Mata un trabajador y pone uno nuevo en su lugar (llamar con el candado tomado)."""
        t.matar()
        self.trabajadores[self.trabajadores.index(t)] = Trabajador(self.ctx)

    # ---------------------------------------------------------------- trabajos

    def modelos_libres(self):
        with self.candado:
            if len(self.corriendo) >= self.max_trabajos or not any(t.job_id is None for t in self.trabajadores):
                return []
            en_uso = [i["modelo"] for i in self.corriendo.values()]
        return [m for m, c in self.capacidad.items() if en_uso.count(m) < c]

    def pedir_y_lanzar(self):
        libres = self.modelos_libres()
        if not libres:
            return False
        # La respuesta puede traer un checkpoint de ~6 MB: entre computadoras en casas distintas tarda
        # más de 5 s en llegar. Con un plazo corto la descarga se cortaba y el trabajo nunca arrancaba.
        a = con_reintentos(self.stub.PedirTrabajo, pb.PeticionTrabajoNodo(nodo_id=self.nodo_id, modelos_libres=libres),
                           timeout=120.0)
        if not a.hay_trabajo:
            return False
        config = json.loads(a.config_json)
        # Verificación de consistencia: el job_id que calculo con MIS datos debe coincidir con el
        # del coordinador. Si no, este nodo tiene otros datos y sus métricas no servirían.
        if calcular_job_id(config, self.version) != a.job_id:
            self.reportar_fallo(a.job_id, "los datos de este nodo no coinciden con los del coordinador (versión distinta)")
            return True
        with self.candado:
            t = next(t for t in self.trabajadores if t.job_id is None)
            t.job_id = a.job_id
            self.corriendo[a.job_id] = {"trabajador": t, "modelo": config["modelo"], "inicio": time.time()}
        t.dar((a.job_id, config, self.dir_datos, os.path.join(self.dir_trabajos, a.job_id), a.checkpoint))
        log.info("trabajo %s iniciado (intento %d, plazo %d s)%s", a.job_id, a.intento, a.plazo_s,
                 f", con el checkpoint del coordinador (época {a.epoca_checkpoint})" if a.checkpoint else "")
        return True

    def atender_mensajes(self, espera):
        """Procesa mensajes de los trabajadores hasta `espera` segundos, o hasta que se libere un hueco."""
        limite = time.time() + espera
        while True:
            with self.candado:
                canales = {t.recibe_msj: t for t in self.trabajadores if t.job_id is not None}
            listos = mp_connection.wait(list(canales), timeout=max(0.0, limite - time.time())) if canales else []
            if not listos:
                if not canales and time.time() < limite:
                    time.sleep(limite - time.time())
                break
            mensajes = []
            for canal in listos:
                try:
                    mensajes.append(canal.recv())
                except (EOFError, OSError):
                    pass  # trabajador muerto o reemplazado: se revisa abajo
            if not mensajes:
                break
            liberado = False
            for tipo, jid, dato in mensajes:
                liberado |= self._procesar(tipo, jid, dato)
            if liberado:
                return  # se liberó un hueco: volver de inmediato a pedir trabajo

        # Trabajadores que murieron a media tarea (p. ej. el sistema los mató por falta de memoria).
        with self.candado:
            muertos = [(j, i["trabajador"]) for j, i in self.corriendo.items() if not i["trabajador"].proceso.is_alive()]
        for jid, t in muertos:
            self.reportar_fallo(jid, f"el proceso trabajador murió (código {t.proceso.exitcode})")
            with self.candado:
                self.corriendo.pop(jid, None)
                self._reemplazar(t)

    def _procesar(self, tipo, jid, dato):
        """Atiende un mensaje de un trabajador. Devuelve True si el trabajo terminó (hueco libre)."""
        with self.candado:
            vigente = jid in self.corriendo
        if not vigente:
            return False  # trabajo cancelado: lo que diga ya no importa
        if tipo == "avance":
            epoca, total, perdida, checkpoint = dato
            try:
                self.stub.ReportarAvance(pb.Avance(nodo_id=self.nodo_id, job_id=jid, epoca=epoca,
                                                   epocas_totales=total, perdida=perdida), timeout=2.0)
            except grpc.RpcError:
                pass  # el avance es informativo: no vale la pena reintentarlo
            if checkpoint and epoca < total:  # el de la última época no hace falta: ya viene el resultado
                self.subidor.avisar(jid, epoca, checkpoint)
            return False
        # Primero se ENTREGA y después se libera: mientras se entrega, el trabajo sigue
        # apareciendo en los latidos. Si se liberara antes, un latido en ese hueco le diría al
        # coordinador "ya no lo tengo" y lo reasignaría sin motivo.
        if tipo == "ok":
            self.reportar_resultado(jid, dato)
        else:
            self.reportar_fallo(jid, dato)
        self.liberar(jid)
        return True

    def liberar(self, jid):
        with self.candado:
            info = self.corriendo.pop(jid, None)
            if info:
                info["trabajador"].job_id = None

    def reportar_resultado(self, jid, resultado):
        with open(os.path.join(self.dir_trabajos, jid, resultado["modelo_archivo"]), "rb") as f:
            modelo = f.read()
        peticion = pb.ResultadoNodo(nodo_id=self.nodo_id, job_id=jid, metricas_json=json.dumps(resultado["metricas"]),
                                    segundos=resultado["segundos"], reanudado_desde_epoca=resultado["reanudado_desde_epoca"],
                                    modelo_nombre=resultado["modelo_archivo"], modelo=modelo)
        try:
            # Reintentar es seguro: si el coordinador ya lo tenía, simplemente lo descarta.
            ack = con_reintentos(self.stub.ReportarResultado, peticion, intentos=10, timeout=30.0)
            log.info("trabajo %s terminado en %.1f s%s -> %s", jid, resultado["segundos"],
                     f" (reanudado desde la época {resultado['reanudado_desde_epoca']})" if resultado["reanudado_desde_epoca"] else "",
                     "aceptado" if ack.aceptado else ack.motivo)
        except grpc.RpcError as e:
            # resultado.json queda en el volumen compartido: si el trabajo se reasigna, el siguiente
            # nodo lo encuentra hecho y solo lo reporta.
            log.error("no se pudo entregar el resultado de %s (%s); queda guardado en disco", jid, e.code().name)

    def reportar_fallo(self, jid, error):
        log.error("trabajo %s falló: %s", jid, error.strip().splitlines()[-1])
        try:
            con_reintentos(self.stub.ReportarFallo, pb.FalloNodo(nodo_id=self.nodo_id, job_id=jid, error=error))
        except grpc.RpcError:
            pass  # si no llega, el coordinador lo detecta como asignación perdida y lo reasigna

    # ---------------------------------------------------------------- bucle principal

    def correr(self):
        self.revisar_salud()
        self.trabajadores = [Trabajador(self.ctx) for _ in range(self.max_trabajos)]
        self.registrar()
        self.subidor = SubidorCheckpoints(self, cada_s=float(os.environ.get("CHECKPOINT_CADA_S", 30)))
        threading.Thread(target=self._bucle_latidos, name="latidos", daemon=True).start()
        espera_vacia = 0.5
        try:
            while not self.parar.is_set():
                try:
                    lanzado = self.pedir_y_lanzar()
                except grpc.RpcError as e:
                    log.warning("no se pudo pedir trabajo: %s", e.code().name)
                    lanzado = False
                if lanzado:
                    espera_vacia = 0.5
                    self.atender_mensajes(0.0)  # ¿hay otro hueco? pedir de inmediato
                elif self.corriendo:
                    self.atender_mensajes(2.0)  # ocupado: esperar a que termine algo (sale antes si termina)
                else:
                    # Sin trabajo en la cola: preguntar cada vez menos seguido (hasta 2 s) para no
                    # saturar al coordinador.
                    self.atender_mensajes(espera_vacia)
                    espera_vacia = min(2.0, espera_vacia * 1.5)
        finally:
            self.parar.set()
            for jid in list(self.corriendo):
                self.cancelar(jid, "el nodo se está apagando")
            for t in self.trabajadores:
                t.matar()
            if self.archivo_salud and os.path.exists(self.archivo_salud):
                os.remove(self.archivo_salud)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    nodo = Nodo(
        direccion=os.environ.get("COORDINADOR", "localhost:50051"),
        # En Docker el hostname es el id del contenedor (único). Con varias computadoras se le
        # antepone MAQUINA (p. ej. "pc2-3f2a9c1b7d4e") para saber en el dashboard dónde corre.
        nodo_id=os.environ.get("NODO_ID") or "-".join(filter(None, [os.environ.get("MAQUINA"), socket.gethostname()])),
        dir_datos=os.environ.get("DIR_DATOS", os.path.join(raiz, "datos", "salida")),
        dir_trabajos=os.environ.get("DIR_TRABAJOS", os.path.join(raiz, "trabajos_compartidos")),
        capacidad=leer_capacidad(os.environ.get("CAPACIDAD", "lineal=1,mlp=1,cnn=1")),
        max_trabajos=int(os.environ.get("MAX_TRABAJOS", 1)),
        archivo_salud=os.environ.get("ARCHIVO_SALUD"),
    )
    # Docker detiene los contenedores con SIGTERM: lo convertimos en un apagado ordenado.
    signal.signal(signal.SIGTERM, lambda *_: nodo.parar.set())
    try:
        nodo.correr()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
