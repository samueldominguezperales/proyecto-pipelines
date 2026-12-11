"""Coordinador: recibe peticiones, mantiene la cola y el estado de cada trabajo, y reparte
el trabajo entre los nodos tolerando fallos.

Patrones que implementa (ver README):
  - Coordinador con cola de trabajos: estados PENDIENTE -> CORRIENDO -> TERMINADO / FALLIDO.
  - Health check y heartbeat: un nodo que deja de mandar latidos se marca CAIDO y sus
    trabajos vuelven a la cola.
  - Timeout: cada trabajo tiene un plazo según su modelo; si vence, se reasigna.
  - Idempotencia: job_id determinista, envío repetido = mismo trabajo, un solo resultado por job_id.
  - Consumidores competidores: los nodos piden trabajo cuando tienen un hueco.
  - Bulkhead: cada nodo declara capacidad por modelo; el dashboard tiene un cupo de conexiones.

Recuperación: el estado se guarda en disco (estado.json, escritura atómica). Si el coordinador
se cae, al arrancar lo vuelve a leer; los trabajos que estaban CORRIENDO esperan a que su nodo
se vuelva a registrar y, si no lo hace a tiempo, regresan a la cola.

Checkpoints: los nodos suben una copia al terminar cada época (SubirCheckpoint) y el coordinador
guarda la última de cada trabajo en curso. Si el trabajo se reasigna, la copia viaja con la
asignación: así se puede reanudar aunque los nodos estén en computadoras distintas.

Uso:
    python -m sistema.coordinador
Variables de entorno: PUERTO, DIR_ESTADO, DIR_DATOS, LATIDO_S, LATIDOS_PERDIDOS,
PLAZO_LINEAL_S, PLAZO_MLP_S, PLAZO_CNN_S, MAX_INTENTOS, MAX_DASHBOARDS.
"""

import hashlib
import json
import logging
import os
import queue
import threading
import time
from concurrent import futures
from dataclasses import dataclass, field

import grpc

from pipelines.comun import (ConfigInvalida, completar_config, guardar_json_atomico, job_id as calcular_job_id,
                             ruta_temporal, version_datos)
from pipelines.grid import expandir
from rpc import entrenamiento_pb2 as pb
from rpc import entrenamiento_pb2_grpc as rpc
from sistema.canal import MAX_MENSAJE  # los modelos viajan como bytes

log = logging.getLogger("coordinador")

# Los trabajos pesados salen primero de la cola: así una CNN no queda sola al final mientras
# los demás nodos esperan sin nada que hacer (reduce el tiempo total del conjunto).
PRIORIDAD = {"cnn": 0, "mlp": 1, "lineal": 2}

# Margen extra para que una asignación con checkpoint llegue al nodo por una red lenta (igual al
# plazo que el nodo da a PedirTrabajo).
GRACIA_CHECKPOINT_S = 120.0

# Con qué métrica de validación se elige el mejor trabajo de un grid search.
CRITERIO = {"lineal": ("r2", "max validacion.r2"),
            "mlp": ("r2", "max validacion.r2"),
            "cnn": ("exactitud", "max validacion.exactitud")}

ESTADO_PB = {"PENDIENTE": pb.PENDIENTE, "CORRIENDO": pb.CORRIENDO, "TERMINADO": pb.TERMINADO, "FALLIDO": pb.FALLIDO}
NODO_PB = {"LISTO": pb.LISTO, "OCUPADO": pb.OCUPADO, "CAIDO": pb.CAIDO}



@dataclass
class Parametros:
    intervalo_latido: float = 2.0
    latidos_perdidos: int = 3                 # caído si pasan intervalo * latidos_perdidos sin latido
    plazos: dict = field(default_factory=lambda: {"lineal": 120, "mlp": 600, "cnn": 1800})
    max_intentos: int = 3                     # asignaciones máximas antes de marcar FALLIDO
    max_dashboards: int = 4                   # bulkhead: conexiones de streaming simultáneas

    @classmethod
    def desde_entorno(cls):
        e = os.environ.get
        return cls(
            intervalo_latido=float(e("LATIDO_S", 2.0)),
            latidos_perdidos=int(e("LATIDOS_PERDIDOS", 3)),
            plazos={"lineal": int(e("PLAZO_LINEAL_S", 120)), "mlp": int(e("PLAZO_MLP_S", 600)),
                    "cnn": int(e("PLAZO_CNN_S", 1800))},
            max_intentos=int(e("MAX_INTENTOS", 3)),
            max_dashboards=int(e("MAX_DASHBOARDS", 4)),
        )


class Coordinador(rpc.CoordinadorServicer):
    def __init__(self, dir_estado, version, parametros=None):
        self.p = parametros or Parametros()
        self.version = version
        self.dir_estado = dir_estado
        self.dir_resultados = os.path.join(dir_estado, "resultados")
        os.makedirs(self.dir_resultados, exist_ok=True)
        # Última copia del checkpoint de cada trabajo en curso (para nodos en otras computadoras).
        self.dir_checkpoints = os.path.join(dir_estado, "checkpoints")
        os.makedirs(self.dir_checkpoints, exist_ok=True)
        self.ruta_estado = os.path.join(dir_estado, "estado.json")

        self.candado = threading.RLock()  # todo el estado se toca con este candado
        self.trabajos = {}                # job_id -> dict
        self.grids = {}                   # grid_id -> {"modelo", "job_ids", "criterio"}
        self.nodos = {}                   # nodo_id -> dict
        self.secuencia = 0                # orden de llegada (FIFO dentro de cada prioridad)
        self.reasignados_total = 0
        self.suscriptores = []            # colas de eventos de los dashboards
        self._sucio = False

        self._cargar()
        self._detener = threading.Event()
        self._monitor = threading.Thread(target=self._vigilar, name="monitor", daemon=True)
        self._monitor.start()

    # ================================================================ persistencia

    def _cargar(self):
        if not os.path.exists(self.ruta_estado):
            return
        with open(self.ruta_estado, encoding="utf-8") as f:
            datos = json.load(f)
        self.trabajos = datos["trabajos"]
        self.grids = datos["grids"]
        self.secuencia = datos["secuencia"]
        self.reasignados_total = datos.get("reasignados_total", 0)
        # Los nodos no se guardan: tras un reinicio el coordinador no sabe si siguen vivos.
        # Para cada trabajo que estaba CORRIENDO se crea su nodo como "no registrado", con el reloj
        # de latidos empezando ahora: si el nodo vuelve (Registrar + Latido) conserva su trabajo;
        # si no vuelve a tiempo, el monitor lo marca CAIDO y el trabajo regresa a la cola.
        ahora = time.time()
        for t in self.trabajos.values():
            if t["estado"] == "CORRIENDO":
                n = self.nodos.setdefault(t["nodo"], self._nodo_nuevo(t["nodo"], {}, registrado=False))
                n["job_ids"].add(t["job_id"])
                t["asignado_en"] = ahora
                t["plazo_limite"] = ahora + self.p.plazos[t["modelo"]]
        log.info("estado recuperado: %d trabajos, %d grids, %d corriendo",
                 len(self.trabajos), len(self.grids), sum(t["estado"] == "CORRIENDO" for t in self.trabajos.values()))

    def _guardar(self):
        with self.candado:
            datos = {"trabajos": self.trabajos, "grids": self.grids, "secuencia": self.secuencia,
                     "reasignados_total": self.reasignados_total}
            guardar_json_atomico(self.ruta_estado, datos)
            self._sucio = False

    # ================================================================ eventos (dashboard)

    def _evento(self, tipo, nodo_id="", job_id="", detalle="", epoca=0, total=0, perdida=0.0):
        ev = pb.Evento(tipo=tipo, instante=time.time(), nodo_id=nodo_id or "", job_id=job_id or "",
                       detalle=detalle, epoca=epoca, epocas_totales=total, perdida=perdida)
        for cola in list(self.suscriptores):
            try:
                cola.put_nowait(ev)
            except queue.Full:
                pass  # un dashboard lento pierde eventos; el coordinador nunca se bloquea por él

    # ================================================================ utilidades internas

    @staticmethod
    def _nodo_nuevo(nodo_id, capacidad, registrado=True):
        return {"nodo_id": nodo_id, "capacidad": dict(capacidad), "estado": "LISTO", "listo": True,
                "registrado": registrado, "ultimo_latido": time.time(), "job_ids": set(), "cancelar": set()}

    def _encolar(self, config):
        """Crea el trabajo si no existe. Devuelve (job_id, ya_existia)."""
        jid = calcular_job_id(config, self.version)
        t = self.trabajos.get(jid)
        if t is not None and t["estado"] != "FALLIDO":
            return jid, True
        if t is not None:  # reenviar un trabajo FALLIDO = darle otra oportunidad, desde cero
            t.update(estado="PENDIENTE", intentos=0, error="", nodo=None, epoca_checkpoint=0)
            self._borrar_checkpoint(jid)
            self._evento(pb.TRABAJO_ENCOLADO, job_id=jid, detalle="reenvío de un trabajo fallido")
            return jid, True
        self.secuencia += 1
        self.trabajos[jid] = {
            "job_id": jid, "config": config, "modelo": config["modelo"], "estado": "PENDIENTE",
            "orden": self.secuencia, "nodo": None, "intentos": 0, "reasignaciones": 0,
            "epoca": 0, "epocas_totales": config.get("epocas", 1), "perdida": 0.0,
            "metricas": None, "segundos": 0.0, "error": "", "modelo_nombre": "",
            "asignado_en": None, "plazo_limite": None, "epoca_checkpoint": 0,
        }
        self._evento(pb.TRABAJO_ENCOLADO, job_id=jid)
        return jid, False

    def _devolver_a_cola(self, t, motivo):
        """Quita el trabajo a su nodo y lo regresa a la cola (o lo marca FALLIDO si ya no le quedan intentos)."""
        nodo = self.nodos.get(t["nodo"])
        if nodo:
            nodo["job_ids"].discard(t["job_id"])
            nodo["cancelar"].add(t["job_id"])  # si el nodo sigue vivo (lento), que deje de correrlo
        t["reasignaciones"] += 1
        self.reasignados_total += 1
        if t["intentos"] >= self.p.max_intentos:
            t.update(estado="FALLIDO", error=f"{motivo} ({t['intentos']} intentos)", plazo_limite=None)
            self._evento(pb.TRABAJO_FALLIDO, nodo_id=t["nodo"], job_id=t["job_id"], detalle=t["error"])
        else:
            t.update(estado="PENDIENTE", plazo_limite=None)
            self._evento(pb.TRABAJO_REASIGNADO, nodo_id=t["nodo"], job_id=t["job_id"], detalle=motivo)
        log.warning("trabajo %s quitado al nodo %s: %s", t["job_id"], t["nodo"], motivo)
        self._sucio = True

    def _estado_pb(self, t):
        return pb.EstadoTrabajo(
            job_id=t["job_id"], config_json=json.dumps(t["config"], sort_keys=True), estado=ESTADO_PB[t["estado"]],
            nodo_id=t["nodo"] or "", intentos=t["intentos"], reasignaciones=t["reasignaciones"],
            epoca=t["epoca"], epocas_totales=t["epocas_totales"], perdida=t["perdida"],
            metricas_json=json.dumps(t["metricas"]) if t["metricas"] else "", segundos=t["segundos"], error=t["error"])

    def _ruta_checkpoint(self, job_id):
        return os.path.join(self.dir_checkpoints, job_id + ".pt")

    def _borrar_checkpoint(self, job_id):
        try:
            os.remove(self._ruta_checkpoint(job_id))
        except FileNotFoundError:
            pass

    def _trabajo_o_404(self, job_id, ctx):
        t = self.trabajos.get(job_id)
        if t is None:
            ctx.abort(grpc.StatusCode.NOT_FOUND, f"no existe el trabajo {job_id}")
        return t

    # ================================================================ monitor (heartbeat y plazos)

    def _vigilar(self):
        paso = min(0.5, self.p.intervalo_latido / 4)
        while not self._detener.wait(paso):
            with self.candado:
                ahora = time.time()
                limite_silencio = self.p.intervalo_latido * self.p.latidos_perdidos
                for n in self.nodos.values():
                    if n["estado"] != "CAIDO" and ahora - n["ultimo_latido"] > limite_silencio:
                        n["estado"] = "CAIDO"
                        log.warning("nodo %s CAIDO (%.1f s sin latido)", n["nodo_id"], ahora - n["ultimo_latido"])
                        self._evento(pb.NODO_CAIDO, nodo_id=n["nodo_id"])
                        for jid in list(n["job_ids"]):
                            self._devolver_a_cola(self.trabajos[jid], "nodo caído")
                for t in self.trabajos.values():
                    if t["estado"] == "CORRIENDO" and t["plazo_limite"] and ahora > t["plazo_limite"]:
                        self._devolver_a_cola(t, f"plazo vencido ({self.p.plazos[t['modelo']]} s)")
                if self._sucio:
                    self._guardar()

    def detener(self):
        self._detener.set()
        self._monitor.join()
        self._guardar()

    # ================================================================ RPC: usuario

    def EnviarTrabajo(self, req, ctx):
        try:
            config = completar_config(json.loads(req.config_json))
        except (ConfigInvalida, json.JSONDecodeError) as e:
            ctx.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
        with self.candado:
            jid, ya = self._encolar(config)
            self._guardar()  # la respuesta solo sale cuando el trabajo ya está en disco
        log.info("trabajo %s %s", jid, "ya existía" if ya else "encolado")
        return pb.RespuestaEnvio(job_ids=[jid], ya_existia=[ya])

    def EnviarGrid(self, req, ctx):
        try:
            malla, fijos = json.loads(req.malla_json or "{}"), json.loads(req.fijos_json or "{}")
            if not malla or not all(isinstance(v, list) and v for v in malla.values()):
                raise ConfigInvalida("malla_json debe ser un objeto {parametro: [valores...]} sin listas vacías")
            configs = [completar_config(c) for c in expandir(req.modelo, malla, fijos)]
        except (ConfigInvalida, json.JSONDecodeError) as e:
            ctx.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
        with self.candado:
            resultado = [self._encolar(c) for c in configs]
            job_ids = [jid for jid, _ in resultado]
            # grid_id determinista: el mismo grid enviado dos veces es el mismo grid.
            grid_id = "grid-" + hashlib.sha256(json.dumps(sorted(job_ids)).encode()).hexdigest()[:12]
            self.grids[grid_id] = {"modelo": req.modelo, "job_ids": job_ids}
            self._guardar()
        log.info("grid %s: %d trabajos (%d ya existían)", grid_id, len(job_ids), sum(y for _, y in resultado))
        return pb.RespuestaEnvio(grid_id=grid_id, job_ids=job_ids, ya_existia=[y for _, y in resultado])

    def ConsultarTrabajo(self, req, ctx):
        with self.candado:
            return self._estado_pb(self._trabajo_o_404(req.job_id, ctx))

    def ConsultarGrid(self, req, ctx):
        with self.candado:
            g = self.grids.get(req.grid_id)
            if g is None:
                ctx.abort(grpc.StatusCode.NOT_FOUND, f"no existe el grid {req.grid_id}")
            trabajos = [self.trabajos[j] for j in g["job_ids"]]
            metrica, criterio = CRITERIO[g["modelo"]]
            terminados = [t for t in trabajos if t["estado"] == "TERMINADO"]
            mejor = ""
            if terminados and all(t["estado"] in ("TERMINADO", "FALLIDO") for t in trabajos):
                mejor = max(terminados, key=lambda t: t["metricas"]["validacion"][metrica])["job_id"]
            return pb.EstadoGrid(grid_id=req.grid_id, modelo=g["modelo"], trabajos=[self._estado_pb(t) for t in trabajos],
                                 terminados=len(terminados), total=len(trabajos), mejor_job_id=mejor, criterio=criterio)

    def ObtenerResultado(self, req, ctx):
        with self.candado:
            t = self._trabajo_o_404(req.job_id, ctx)
            if t["estado"] != "TERMINADO":
                ctx.abort(grpc.StatusCode.FAILED_PRECONDITION, f"el trabajo está {t['estado']}, aún no hay resultado")
            t = dict(t)
        with open(os.path.join(self.dir_resultados, t["job_id"], t["modelo_nombre"]), "rb") as f:
            modelo = f.read()
        return pb.Resultado(job_id=t["job_id"], config_json=json.dumps(t["config"], sort_keys=True),
                            metricas_json=json.dumps(t["metricas"]), nodo_id=t["nodo"] or "", segundos=t["segundos"],
                            modelo_nombre=t["modelo_nombre"], modelo=modelo)

    # ================================================================ RPC: nodos

    def Registrar(self, req, ctx):
        with self.candado:
            n = self.nodos.get(req.nodo_id)
            if n is None:
                n = self.nodos[req.nodo_id] = self._nodo_nuevo(req.nodo_id, req.capacidad)
            n.update(capacidad=dict(req.capacidad), max_trabajos=req.max_trabajos, registrado=True, estado="LISTO",
                     ultimo_latido=time.time())
        log.info("nodo %s registrado, capacidad %s", req.nodo_id, dict(req.capacidad))
        self._evento(pb.NODO_REGISTRADO, nodo_id=req.nodo_id, detalle=json.dumps(dict(req.capacidad)))
        return pb.RespuestaRegistro(aceptado=True, intervalo_latido_s=max(1, round(self.p.intervalo_latido)))

    def Latido(self, req, ctx):
        with self.candado:
            n = self.nodos.get(req.nodo_id)
            if n is None or not n["registrado"]:
                return pb.RespuestaLatido(registrado=False)  # el nodo debe llamar a Registrar
            ahora = time.time()
            if n["estado"] == "CAIDO":
                log.info("nodo %s volvió", req.nodo_id)
                self._evento(pb.NODO_REGISTRADO, nodo_id=req.nodo_id, detalle="volvió tras estar caído")
            n["ultimo_latido"] = ahora
            n["listo"] = req.listo
            reportados = set(req.job_ids)

            cancelar = set(n["cancelar"])
            for jid in reportados:
                t = self.trabajos.get(jid)
                if t is None or t["estado"] != "CORRIENDO" or t["nodo"] != req.nodo_id:
                    cancelar.add(jid)  # ya no es suyo (reasignado, terminado o desconocido)
            # Asignación perdida: le dimos un trabajo pero no lo reporta (p. ej. se perdió la
            # respuesta de PedirTrabajo). Si sigue sin reportarlo durante un margen, vuelve a la cola.
            # No basta con un latido que no lo incluya: puede ser un hueco momentáneo (el trabajo
            # acaba de terminar y su resultado viene en camino).
            margen = 2 * self.p.intervalo_latido
            for jid in list(n["job_ids"]):
                t = self.trabajos[jid]
                if jid in reportados or ahora - t["asignado_en"] <= margen + t.get("gracia_s", 0.0):
                    t["ausente_desde"] = None
                elif not t.get("ausente_desde"):
                    t["ausente_desde"] = ahora
                elif ahora - t["ausente_desde"] > margen:
                    self._devolver_a_cola(t, "el nodo no reporta el trabajo asignado")
            n["cancelar"] = cancelar & reportados  # solo hace falta repetir lo que sigue corriendo
            cabe_otro = not n.get("max_trabajos") or len(n["job_ids"]) < n["max_trabajos"]
            libre = cabe_otro and any(sum(self.trabajos[j]["modelo"] == m for j in n["job_ids"]) < c
                                      for m, c in n["capacidad"].items())
            n["estado"] = "LISTO" if (req.listo and libre) else "OCUPADO"
            return pb.RespuestaLatido(registrado=True, cancelar=sorted(cancelar & reportados))

    def PedirTrabajo(self, req, ctx):
        with self.candado:
            n = self.nodos.get(req.nodo_id)
            if n is None or not n["registrado"] or n["estado"] == "CAIDO" or not n["listo"]:
                return pb.AsignacionTrabajo(hay_trabajo=False)
            libres = set(req.modelos_libres)
            candidatos = [t for t in self.trabajos.values() if t["estado"] == "PENDIENTE" and t["modelo"] in libres]
            if not candidatos:
                return pb.AsignacionTrabajo(hay_trabajo=False)
            t = min(candidatos, key=lambda t: (PRIORIDAD[t["modelo"]], t["orden"]))
            ahora = time.time()
            plazo = self.p.plazos[t["modelo"]]
            # Si la asignación lleva checkpoint (~6 MB), por una red lenta puede tardar en llegar al
            # nodo: se le da más margen antes de concluir que "no reporta el trabajo".
            gracia = GRACIA_CHECKPOINT_S if t.get("epoca_checkpoint", 0) else 0.0
            t.update(estado="CORRIENDO", nodo=req.nodo_id, asignado_en=ahora, plazo_limite=ahora + plazo + gracia,
                     epoca=0, perdida=0.0, ausente_desde=None, gracia_s=gracia)
            t["intentos"] += 1
            n["job_ids"].add(t["job_id"])
            n["cancelar"].discard(t["job_id"])
            self._sucio = True
            jid, intento, epoca_ckpt = t["job_id"], t["intentos"], t.get("epoca_checkpoint", 0)
        # Si un intento anterior dejó checkpoint, viaja con la asignación: el nodo nuevo (quizá en
        # otra computadora) sigue desde esa época en vez de empezar de cero.
        checkpoint = b""
        if epoca_ckpt:
            try:
                with open(self._ruta_checkpoint(jid), "rb") as f:
                    checkpoint = f.read()
            except FileNotFoundError:
                epoca_ckpt = 0
        detalle = f"intento {intento}" + (f", sigue desde la época {epoca_ckpt} (checkpoint del coordinador)" if checkpoint else "")
        log.info("trabajo %s -> nodo %s (%s)", jid, req.nodo_id, detalle)
        self._evento(pb.TRABAJO_ASIGNADO, nodo_id=req.nodo_id, job_id=jid, detalle=detalle)
        return pb.AsignacionTrabajo(hay_trabajo=True, job_id=jid, config_json=json.dumps(t["config"], sort_keys=True),
                                    plazo_s=plazo, intento=intento, epoca_checkpoint=epoca_ckpt if checkpoint else 0,
                                    checkpoint=checkpoint)

    def ReportarAvance(self, req, ctx):
        with self.candado:
            t = self.trabajos.get(req.job_id)
            if t is None or t["estado"] != "CORRIENDO" or t["nodo"] != req.nodo_id:
                return pb.Ack(aceptado=False, motivo="el trabajo ya no está asignado a este nodo")
            t.update(epoca=req.epoca, epocas_totales=req.epocas_totales, perdida=req.perdida)
            self._sucio = True
        self._evento(pb.TRABAJO_AVANCE, nodo_id=req.nodo_id, job_id=req.job_id,
                     epoca=req.epoca, total=req.epocas_totales, perdida=req.perdida)
        return pb.Ack(aceptado=True)

    def SubirCheckpoint(self, req, ctx):
        def vigente(t):
            return t is not None and t["estado"] == "CORRIENDO" and t["nodo"] == req.nodo_id
        with self.candado:
            t = self.trabajos.get(req.job_id)
            if not vigente(t):
                return pb.Ack(aceptado=False, motivo="el trabajo ya no está asignado a este nodo")
            if req.epoca <= t.get("epoca_checkpoint", 0):
                return pb.Ack(aceptado=False, motivo="ya hay un checkpoint igual o más avanzado")
        # El archivo (varios MB) se escribe fuera del candado para no frenar latidos ni asignaciones;
        # luego, con el candado, se vuelve a revisar y se renombra (escritura atómica).
        ruta = self._ruta_checkpoint(req.job_id)
        tmp = ruta_temporal(ruta)
        with open(tmp, "wb") as f:
            f.write(req.contenido)
        with self.candado:
            t = self.trabajos.get(req.job_id)
            if not vigente(t) or req.epoca <= t.get("epoca_checkpoint", 0):
                os.remove(tmp)
                return pb.Ack(aceptado=False, motivo="el trabajo cambió mientras llegaba el checkpoint")
            os.replace(tmp, ruta)
            t["epoca_checkpoint"] = req.epoca
            self._sucio = True
        return pb.Ack(aceptado=True)

    def ReportarResultado(self, req, ctx):
        with self.candado:
            t = self.trabajos.get(req.job_id)
            if t is None:
                return pb.Ack(aceptado=False, motivo="trabajo desconocido")
            if t["estado"] == "TERMINADO":
                # Resultado único: ya hay uno (p. ej. este nodo era lento y otro terminó antes).
                log.info("resultado duplicado de %s para %s: descartado", req.nodo_id, req.job_id)
                self._evento(pb.RESULTADO_DESCARTADO, nodo_id=req.nodo_id, job_id=req.job_id,
                             detalle=f"ya había resultado de {t['nodo']}")
                return pb.Ack(aceptado=False, motivo=f"resultado duplicado: ya había uno de {t['nodo']}")

            # Escritura atómica del modelo: temporal + renombrar.
            carpeta = os.path.join(self.dir_resultados, req.job_id)
            os.makedirs(carpeta, exist_ok=True)
            ruta = os.path.join(carpeta, req.modelo_nombre)
            with open(ruta + ".tmp", "wb") as f:
                f.write(req.modelo)
            os.replace(ruta + ".tmp", ruta)

            anterior = self.nodos.get(t["nodo"])
            if anterior:
                anterior["job_ids"].discard(req.job_id)
                if t["nodo"] != req.nodo_id:
                    anterior["cancelar"].add(req.job_id)  # lo tenía otro nodo: que pare
            reportador = self.nodos.get(req.nodo_id)
            if reportador:
                reportador["job_ids"].discard(req.job_id)
            t.update(estado="TERMINADO", nodo=req.nodo_id, metricas=json.loads(req.metricas_json),
                     segundos=req.segundos, modelo_nombre=req.modelo_nombre, plazo_limite=None, error="",
                     epoca=t["epocas_totales"], epoca_checkpoint=0)
            self._guardar()
            self._borrar_checkpoint(req.job_id)  # ya hay resultado: el checkpoint no se vuelve a usar
        log.info("trabajo %s TERMINADO por %s en %.1f s", req.job_id, req.nodo_id, req.segundos)
        self._evento(pb.TRABAJO_TERMINADO, nodo_id=req.nodo_id, job_id=req.job_id, detalle=req.metricas_json)
        return pb.Ack(aceptado=True)

    def ReportarFallo(self, req, ctx):
        with self.candado:
            t = self.trabajos.get(req.job_id)
            if t is None or t["estado"] != "CORRIENDO" or t["nodo"] != req.nodo_id:
                return pb.Ack(aceptado=False, motivo="el trabajo ya no está asignado a este nodo")
            nodo = self.nodos.get(req.nodo_id)
            if nodo:
                nodo["job_ids"].discard(req.job_id)
            t["error"] = req.error[-2000:]
            if t["intentos"] >= self.p.max_intentos:
                t.update(estado="FALLIDO", plazo_limite=None)
                self._evento(pb.TRABAJO_FALLIDO, nodo_id=req.nodo_id, job_id=req.job_id, detalle=t["error"])
            else:
                t.update(estado="PENDIENTE", plazo_limite=None)  # reintento: vuelve a la cola
                self._evento(pb.TRABAJO_REASIGNADO, nodo_id=req.nodo_id, job_id=req.job_id,
                             detalle="error en el pipeline: " + t["error"][-200:])
            self._guardar()
        log.warning("trabajo %s falló en %s (intento %d): %s", req.job_id, req.nodo_id, t["intentos"], req.error[-200:])
        return pb.Ack(aceptado=True)

    # ================================================================ RPC: dashboard

    def ObtenerResumen(self, req, ctx):
        with self.candado:
            ahora = time.time()
            cuenta = {e: sum(t["estado"] == e for t in self.trabajos.values()) for e in ESTADO_PB}
            nodos = [pb.InfoNodoResumen(nodo_id=n["nodo_id"], estado=NODO_PB[n["estado"]], job_ids=sorted(n["job_ids"]),
                                        segundos_desde_latido=ahora - n["ultimo_latido"])
                     for n in sorted(self.nodos.values(), key=lambda n: n["nodo_id"])]
            return pb.Resumen(nodos=nodos, pendientes=cuenta["PENDIENTE"], corriendo=cuenta["CORRIENDO"],
                              terminados=cuenta["TERMINADO"], fallidos=cuenta["FALLIDO"], reasignados=self.reasignados_total)

    def ListarTrabajos(self, req, ctx):
        with self.candado:
            orden = sorted(self.trabajos.values(), key=lambda t: t["orden"])
            return pb.ListaTrabajos(trabajos=[self._estado_pb(t) for t in orden])

    def SeguirEventos(self, req, ctx):
        # Bulkhead: cada flujo abierto ocupa un hilo del servidor. Con un cupo máximo, muchos
        # dashboards no pueden dejar sin hilos a los nodos.
        with self.candado:
            if len(self.suscriptores) >= self.p.max_dashboards:
                ctx.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, "demasiados dashboards conectados")
            cola = queue.Queue(maxsize=1000)
            self.suscriptores.append(cola)
        try:
            while ctx.is_active() and not self._detener.is_set():
                try:
                    yield cola.get(timeout=1.0)
                except queue.Empty:
                    continue
        finally:
            with self.candado:
                self.suscriptores.remove(cola)


def servir(coordinador, puerto, hilos=32):
    servidor = grpc.server(futures.ThreadPoolExecutor(max_workers=hilos),
                           options=[("grpc.max_send_message_length", MAX_MENSAJE),
                                    ("grpc.max_receive_message_length", MAX_MENSAJE)])
    rpc.add_CoordinadorServicer_to_server(coordinador, servidor)
    puerto_real = servidor.add_insecure_port(f"0.0.0.0:{puerto}")
    servidor.start()
    return servidor, puerto_real


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dir_datos = os.environ.get("DIR_DATOS", os.path.join(raiz, "datos", "salida"))
    dir_estado = os.environ.get("DIR_ESTADO", os.path.join(raiz, "estado_coordinador"))
    puerto = int(os.environ.get("PUERTO", 50051))

    coordinador = Coordinador(dir_estado, version_datos(dir_datos), Parametros.desde_entorno())
    servidor, puerto = servir(coordinador, puerto)
    log.info("coordinador escuchando en el puerto %d (datos %s, estado en %s)", puerto, coordinador.version, dir_estado)
    try:
        servidor.wait_for_termination()
    except KeyboardInterrupt:
        pass
    finally:
        servidor.stop(grace=2)
        coordinador.detener()


if __name__ == "__main__":
    main()
