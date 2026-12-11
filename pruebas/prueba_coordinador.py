"""Pruebas del coordinador con nodos SIMULADOS (no entrenan nada: solo hablan gRPC).

Cada prueba levanta un coordinador real en un puerto local, con tiempos cortos
(latido cada 0.2 s, caído tras 0.6 s sin latido), y reproduce una situación de falla.

Uso:  python -m pruebas.prueba_coordinador
"""

import json
import os
import shutil
import tempfile
import threading
import time

import grpc

from rpc import entrenamiento_pb2 as pb
from rpc import entrenamiento_pb2_grpc as rpc
from sistema.coordinador import Coordinador, Parametros, servir

VERSION = "datos-prueba"
METRICAS_REG = {"validacion": {"rmse": 1.0, "r2": 0.5, "n": 10}, "prueba": {"rmse": 1.0, "r2": 0.5, "n": 10}}


def parametros(**cambios):
    p = Parametros(intervalo_latido=0.2, latidos_perdidos=3,
                   plazos={"lineal": 30, "mlp": 30, "cnn": 30}, max_intentos=3, max_dashboards=4)
    for k, v in cambios.items():
        setattr(p, k, v)
    return p


class Entorno:
    """Coordinador + servidor gRPC + stub de cliente, sobre una carpeta temporal."""

    def __init__(self, p=None, dir_estado=None):
        self.dir = dir_estado or tempfile.mkdtemp()
        self.coord = Coordinador(self.dir, VERSION, p or parametros())
        self.servidor, puerto = servir(self.coord, 0)
        self.canal = grpc.insecure_channel(f"127.0.0.1:{puerto}")
        self.stub = rpc.CoordinadorStub(self.canal)

    def apagar(self, borrar=True):
        self.canal.close()
        self.servidor.stop(0)
        self.coord.detener()
        if borrar:
            shutil.rmtree(self.dir, ignore_errors=True)

    def enviar(self, **config):
        return self.stub.EnviarTrabajo(pb.PeticionTrabajo(config_json=json.dumps(config)), timeout=5)

    def estado(self, job_id):
        return self.stub.ConsultarTrabajo(pb.ConsultaTrabajo(job_id=job_id), timeout=5)


class NodoFalso:
    """Un nodo que habla con el coordinador pero no entrena: los resultados los inventa la prueba."""

    def __init__(self, stub, nodo_id, capacidad=None):
        self.stub, self.id = stub, nodo_id
        self.capacidad = capacidad or {"lineal": 4, "mlp": 2, "cnn": 1}
        self.trabajos = set()
        self._parar = threading.Event()
        self.registrar()

    def registrar(self):
        self.stub.Registrar(pb.InfoNodo(nodo_id=self.id, capacidad=self.capacidad), timeout=5)

    def latido(self, job_ids=None):
        return self.stub.Latido(pb.PeticionLatido(nodo_id=self.id, listo=True,
                                                  job_ids=sorted(self.trabajos if job_ids is None else job_ids)), timeout=5)

    def latir_en_segundo_plano(self):
        def bucle():
            while not self._parar.wait(0.1):
                self.latido()
        threading.Thread(target=bucle, daemon=True).start()

    def morir(self):
        self._parar.set()

    def pedir(self, modelos=("lineal", "mlp", "cnn")):
        a = self.stub.PedirTrabajo(pb.PeticionTrabajoNodo(nodo_id=self.id, modelos_libres=list(modelos)), timeout=5)
        if a.hay_trabajo:
            self.trabajos.add(a.job_id)
        return a

    def resultado(self, job_id, metricas=None, modelo=b"modelo"):
        self.trabajos.discard(job_id)
        return self.stub.ReportarResultado(pb.ResultadoNodo(
            nodo_id=self.id, job_id=job_id, metricas_json=json.dumps(metricas or METRICAS_REG),
            segundos=1.0, modelo_nombre="modelo.pkl", modelo=modelo), timeout=5)

    def fallo(self, job_id, error="ValueError: algo salió mal"):
        self.trabajos.discard(job_id)
        return self.stub.ReportarFallo(pb.FalloNodo(nodo_id=self.id, job_id=job_id, error=error), timeout=5)

    def subir_checkpoint(self, job_id, epoca, contenido):
        return self.stub.SubirCheckpoint(pb.Checkpoint(nodo_id=self.id, job_id=job_id, epoca=epoca,
                                                       contenido=contenido), timeout=5)


def consumir(flujo, destino=None):
    """Lee un flujo de eventos en otro hilo hasta que la prueba lo cancele."""
    def bucle():
        try:
            for ev in flujo:
                if destino is not None:
                    destino.append(ev)
        except grpc.RpcError as e:
            if e.code() != grpc.StatusCode.CANCELLED:
                raise
    threading.Thread(target=bucle, daemon=True).start()


def esperar(condicion, timeout=5.0, que="condición"):
    limite = time.time() + timeout
    while time.time() < limite:
        if condicion():
            return
        time.sleep(0.05)
    raise AssertionError(f"tiempo agotado esperando: {que}")


def codigo_de(funcion):
    try:
        funcion()
    except grpc.RpcError as e:
        return e.code()
    return None


# ==================================================================== pruebas

def prueba_validacion():
    e = Entorno()
    try:
        assert codigo_de(lambda: e.enviar(modelo="svm")) == grpc.StatusCode.INVALID_ARGUMENT
        assert codigo_de(lambda: e.stub.EnviarTrabajo(pb.PeticionTrabajo(config_json="{no es json"), timeout=5)) \
            == grpc.StatusCode.INVALID_ARGUMENT
        assert codigo_de(lambda: e.enviar(modelo="cnn", filtro=8)) == grpc.StatusCode.INVALID_ARGUMENT
        assert codigo_de(lambda: e.estado("no-existe")) == grpc.StatusCode.NOT_FOUND
        jid = e.enviar(modelo="lineal").job_ids[0]
        assert codigo_de(lambda: e.stub.ObtenerResultado(pb.ConsultaTrabajo(job_id=jid), timeout=5)) \
            == grpc.StatusCode.FAILED_PRECONDITION
        print("  OK  modelo desconocido / JSON roto / parámetro mal escrito -> INVALID_ARGUMENT; "
              "job inexistente -> NOT_FOUND; resultado antes de terminar -> FAILED_PRECONDITION")
    finally:
        e.apagar()


def prueba_envio_repetido():
    e = Entorno()
    try:
        r1 = e.enviar(modelo="mlp", epocas=5)
        r2 = e.enviar(modelo="mlp", epocas=5, semilla=42)  # 42 es la semilla por omisión: mismo trabajo
        assert r1.job_ids == r2.job_ids and list(r1.ya_existia) == [False] and list(r2.ya_existia) == [True]
        assert e.stub.ObtenerResumen(pb.Vacio(), timeout=5).pendientes == 1
        print("  OK  mismo trabajo enviado dos veces -> mismo job_id, ya_existia=True, un solo trabajo en la cola")
    finally:
        e.apagar()


def prueba_prioridad_y_bulkhead():
    e = Entorno()
    try:
        g = e.stub.EnviarGrid(pb.PeticionGrid(modelo="lineal", malla_json=json.dumps({"alpha": [0.1, 1], "tipo": ["ridge", "lasso"]})), timeout=5)
        assert len(g.job_ids) == 4
        cnn = e.enviar(modelo="cnn", epocas=1).job_ids[0]  # llega al final, pero es pesado
        n = NodoFalso(e.stub, "n1")
        assert n.pedir().job_id == cnn, "la CNN debe salir primero aunque llegó al final"
        assert n.pedir(modelos=["lineal"]).job_id in g.job_ids
        assert not n.pedir(modelos=["mlp"]).hay_trabajo, "no hay MLP en la cola"
        print("  OK  los trabajos pesados salen primero; el nodo solo recibe modelos para los que tiene hueco")
    finally:
        e.apagar()


def prueba_caida_de_nodo_y_resultado_duplicado():
    e = Entorno()
    eventos = []
    flujo = e.stub.SeguirEventos(pb.Vacio())
    consumir(flujo, eventos)
    try:
        time.sleep(0.2)
        jid = e.enviar(modelo="cnn", epocas=3).job_ids[0]
        a, b = NodoFalso(e.stub, "nodo-a"), NodoFalso(e.stub, "nodo-b")
        a.latir_en_segundo_plano()
        b.latir_en_segundo_plano()
        assert a.pedir().job_id == jid
        a.morir()  # nodo-a deja de mandar latidos a media ejecución
        esperar(lambda: e.estado(jid).estado == pb.PENDIENTE, que="que el trabajo vuelva a la cola")
        assert e.estado(jid).reasignaciones == 1
        nodos = {n.nodo_id: n.estado for n in e.stub.ObtenerResumen(pb.Vacio(), timeout=5).nodos}
        assert nodos["nodo-a"] == pb.CAIDO and nodos["nodo-b"] != pb.CAIDO
        print("  OK  nodo caído (sin latidos) -> marcado CAIDO y su trabajo regresa a la cola")

        assert b.pedir().job_id == jid
        assert b.resultado(jid, modelo=b"modelo-de-b").aceptado
        tardio = a.resultado(jid, modelo=b"modelo-de-a")  # nodo-a no estaba muerto, solo muy lento
        assert not tardio.aceptado and "duplicado" in tardio.motivo
        r = e.stub.ObtenerResultado(pb.ConsultaTrabajo(job_id=jid), timeout=5)
        assert r.modelo == b"modelo-de-b" and r.nodo_id == "nodo-b"
        print("  OK  otro nodo lo termina; el resultado tardío del nodo caído se descarta (queda uno solo)")

        esperar(lambda: {pb.NODO_CAIDO, pb.TRABAJO_REASIGNADO, pb.RESULTADO_DESCARTADO, pb.TRABAJO_TERMINADO}
                <= {ev.tipo for ev in eventos}, que="eventos en el flujo del dashboard")
        print("  OK  el flujo de eventos (dashboard) mostró la caída, la reasignación y el descarte")
    finally:
        flujo.cancel()
        a.morir()
        b.morir()
        e.apagar()


def prueba_checkpoint_entre_computadoras():
    e = Entorno()
    try:
        jid = e.enviar(modelo="cnn", epocas=5).job_ids[0]
        a, b = NodoFalso(e.stub, "pc2-nodo"), NodoFalso(e.stub, "pc3-nodo")
        a.latir_en_segundo_plano()
        b.latir_en_segundo_plano()
        primera = a.pedir()
        assert primera.job_id == jid and primera.epoca_checkpoint == 0 and not primera.checkpoint
        assert a.subir_checkpoint(jid, 2, b"checkpoint-epoca-2").aceptado
        assert not a.subir_checkpoint(jid, 1, b"viejo").aceptado, "no se acepta uno más atrasado"
        assert not b.subir_checkpoint(jid, 3, b"ajeno").aceptado, "solo el nodo asignado puede subirlo"
        a.morir()  # la computadora de nodo-a se apaga a media ejecución
        esperar(lambda: e.estado(jid).estado == pb.PENDIENTE, que="que el trabajo vuelva a la cola")
        segunda = b.pedir()
        assert segunda.job_id == jid and segunda.epoca_checkpoint == 2 and segunda.checkpoint == b"checkpoint-epoca-2"
        assert not a.subir_checkpoint(jid, 3, b"tardio").aceptado, "el nodo caído ya no puede subirlo"
        assert b.resultado(jid).aceptado
        assert not os.path.exists(e.coord._ruta_checkpoint(jid)), "con resultado, el checkpoint se borra"
        print("  OK  checkpoint por gRPC: el nodo asignado lo sube, y al reasignar el trabajo viaja al nodo "
              "de otra computadora (que sigue desde la época 2)")
    finally:
        a.morir()
        b.morir()
        e.apagar()


def prueba_plazo_vencido():
    e = Entorno(parametros(plazos={"lineal": 30, "mlp": 30, "cnn": 1}))
    try:
        jid = e.enviar(modelo="cnn", epocas=3).job_ids[0]
        lento = NodoFalso(e.stub, "lento")
        lento.latir_en_segundo_plano()  # sigue vivo, pero nunca termina
        assert lento.pedir().job_id == jid
        esperar(lambda: e.estado(jid).estado == pb.PENDIENTE, que="vencimiento del plazo")
        assert jid in lento.latido().cancelar
        print("  OK  nodo lento: vence el plazo, el trabajo se reasigna y al nodo se le pide cancelarlo")
    finally:
        lento.morir()
        e.apagar()


def prueba_fallos_y_reintentos():
    e = Entorno()
    try:
        jid = e.enviar(modelo="lineal").job_ids[0]
        n = NodoFalso(e.stub, "n1")
        n.latir_en_segundo_plano()
        for intento in (1, 2, 3):
            a = n.pedir()
            assert a.job_id == jid and a.intento == intento
            n.fallo(jid)
        assert e.estado(jid).estado == pb.FALLIDO and "salió mal" in e.estado(jid).error
        assert list(e.enviar(modelo="lineal").ya_existia) == [True] and e.estado(jid).estado == pb.PENDIENTE
        print("  OK  error del pipeline -> se reintenta; tras 3 intentos queda FALLIDO; reenviarlo le da otra oportunidad")
    finally:
        n.morir()
        e.apagar()


def prueba_asignacion_perdida():
    e = Entorno()
    try:
        jid = e.enviar(modelo="lineal").job_ids[0]
        n = NodoFalso(e.stub, "n1")
        n.pedir()
        n.trabajos.clear()  # simula que la respuesta de PedirTrabajo nunca llegó al nodo
        n.latir_en_segundo_plano()
        esperar(lambda: e.estado(jid).estado == pb.PENDIENTE, que="detectar la asignación perdida")
        print("  OK  asignación perdida (el nodo no reporta el trabajo en sus latidos) -> vuelve a la cola")
    finally:
        n.morir()
        e.apagar()


def prueba_reinicio_del_coordinador():
    e = Entorno()
    dir_estado = e.dir
    terminado = e.enviar(modelo="lineal", alpha=0.5).job_ids[0]
    vuelve = e.enviar(modelo="mlp", epocas=5).job_ids[0]
    no_vuelve = e.enviar(modelo="cnn", epocas=5).job_ids[0]
    pendiente = e.enviar(modelo="lineal", alpha=2.0).job_ids[0]
    c, d = NodoFalso(e.stub, "nodo-c"), NodoFalso(e.stub, "nodo-d")
    assert d.pedir(["cnn"]).job_id == no_vuelve
    assert c.pedir(["mlp"]).job_id == vuelve
    assert c.pedir(["lineal"]).job_id == terminado
    c.resultado(terminado, modelo=b"modelo-guardado")
    e.apagar(borrar=False)  # el coordinador "se cae"
    print("  ..  coordinador detenido con 1 terminado, 2 corriendo (nodo-c y nodo-d) y 1 pendiente")

    e = Entorno(dir_estado=dir_estado)  # arranca otro coordinador sobre el mismo disco
    try:
        assert e.estado(terminado).estado == pb.TERMINADO
        assert e.stub.ObtenerResultado(pb.ConsultaTrabajo(job_id=terminado), timeout=5).modelo == b"modelo-guardado"
        assert e.estado(pendiente).estado == pb.PENDIENTE
        assert e.estado(vuelve).estado == pb.CORRIENDO and e.estado(no_vuelve).estado == pb.CORRIENDO
        c.stub = e.stub
        assert not c.latido().registrado, "tras el reinicio el coordinador pide registrarse de nuevo"
        c.registrar()
        assert list(c.latido().cancelar) == []
        c.latir_en_segundo_plano()
        esperar(lambda: e.estado(no_vuelve).estado == pb.PENDIENTE, que="que el trabajo del nodo que no volvió regrese a la cola")
        assert e.estado(vuelve).estado == pb.CORRIENDO and e.estado(vuelve).nodo_id == "nodo-c"
        print("  OK  tras el reinicio: resultados y cola intactos; nodo-c se re-registra y conserva su trabajo; "
              "el de nodo-d (no volvió) regresa a la cola")
    finally:
        c.morir()
        e.apagar()


def prueba_grid_mejor():
    e = Entorno()
    try:
        malla = json.dumps({"alpha": [0.1, 1, 10]})
        g = e.stub.EnviarGrid(pb.PeticionGrid(modelo="lineal", malla_json=malla), timeout=5)
        n = NodoFalso(e.stub, "n1")
        r2 = {g.job_ids[0]: 0.4, g.job_ids[1]: 0.7, g.job_ids[2]: 0.6}
        for _ in range(3):
            jid = n.pedir().job_id
            n.resultado(jid, metricas={"validacion": {"rmse": 1, "r2": r2[jid], "n": 1}, "prueba": {}})
        eg = e.stub.ConsultarGrid(pb.ConsultaGrid(grid_id=g.grid_id), timeout=5)
        assert eg.terminados == 3 and eg.mejor_job_id == g.job_ids[1], eg.mejor_job_id
        g2 = e.stub.EnviarGrid(pb.PeticionGrid(modelo="lineal", malla_json=malla), timeout=5)
        assert g2.grid_id == g.grid_id and all(g2.ya_existia)
        print("  OK  grid search: reporta el mejor por la métrica de validación; reenviar el grid no duplica nada")
    finally:
        e.apagar()


def prueba_bulkhead_dashboard():
    e = Entorno(parametros(max_dashboards=1))
    try:
        primero = e.stub.SeguirEventos(pb.Vacio())
        consumir(primero)
        esperar(lambda: len(e.coord.suscriptores) == 1, que="primer dashboard conectado")
        segundo = e.stub.SeguirEventos(pb.Vacio())
        assert codigo_de(lambda: next(segundo)) == grpc.StatusCode.RESOURCE_EXHAUSTED
        assert e.enviar(modelo="lineal").job_ids, "el sistema sigue atendiendo trabajos"
        primero.cancel()
        print("  OK  cupo de dashboards lleno -> RESOURCE_EXHAUSTED, y el sistema sigue atendiendo")
    finally:
        e.apagar()


if __name__ == "__main__":
    pruebas = [prueba_validacion, prueba_envio_repetido, prueba_prioridad_y_bulkhead,
               prueba_caida_de_nodo_y_resultado_duplicado, prueba_checkpoint_entre_computadoras,
               prueba_plazo_vencido, prueba_fallos_y_reintentos,
               prueba_asignacion_perdida, prueba_reinicio_del_coordinador, prueba_grid_mejor, prueba_bulkhead_dashboard]
    for prueba in pruebas:
        print(prueba.__name__)
        prueba()
    print(f"\nLas {len(pruebas)} pruebas del coordinador pasaron.")
