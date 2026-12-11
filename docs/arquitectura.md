# Arquitectura y patrones de diseño

![Arquitectura del sistema](arquitectura.svg)

## Componentes

| Componente | Imagen / archivo | Responsabilidad |
|---|---|---|
| **Cliente** (usuario) | `pipelines-coordinador:1.0` · `sistema/cliente.py` | Envía trabajos y grids, consulta estado, descarga modelos, sigue eventos. |
| **Coordinador** | `pipelines-coordinador:1.0` · `sistema/coordinador.py` | Valida peticiones, calcula el `job_id`, mantiene la cola y el estado de cada trabajo, detecta nodos caídos y plazos vencidos, guarda un único resultado por trabajo, publica eventos. Estado en disco (volumen `estado`). |
| **Nodo** (×N) | `pipelines-nodo:1.0` · `sistema/nodo.py` | Se registra, manda latidos, pide trabajo cuando tiene un hueco, lo corre en un proceso trabajador y entrega avance y resultado. |
| **Pipelines** | `pipelines/lineal.py`, `mlp.py`, `cnn.py` | Misma interfaz: reciben la configuración, cargan datos, entrenan, evalúan y guardan modelo y métricas. |
| **Servicio datos** | `busybox` | Copia una sola vez los datos preparados a un volumen (copia local para los nodos). |
| **Dashboard** (punto extra) | `pipelines-coordinador:1.0` · `dashboard/servidor.py` | Abre un solo flujo de eventos con el coordinador, pide una foto completa cada segundo y la reparte a los navegadores (Server-Sent Events) en `http://localhost:8080`. Contenedor propio: su caída no afecta al sistema. |

Las llamadas gRPC están en [`rpc/entrenamiento.proto`](../rpc/entrenamiento.proto).

## Vida de un trabajo, con una falla

```mermaid
sequenceDiagram
    participant U as Usuario
    participant C as Coordinador
    participant A as Nodo A
    participant B as Nodo B
    U->>C: EnviarGrid(cnn, malla)
    C-->>U: grid_id y job_ids (ya_existia = false)
    A->>C: PedirTrabajo(huecos libres: cnn)
    C-->>A: job_id, configuración, plazo
    loop cada época
        A->>C: ReportarAvance(época, pérdida)
        Note over A: checkpoint en el volumen trabajos
    end
    Note over A: el nodo A se cae (docker kill)
    Note over C: 3 latidos perdidos (6 s): A CAIDO, el trabajo vuelve a la cola
    B->>C: PedirTrabajo
    C-->>B: el mismo job_id (intento 2)
    Note over B: carga el checkpoint y sigue desde la última época
    B->>C: ReportarResultado(métricas, modelo)
    C-->>B: aceptado
    A->>C: ReportarResultado (si A vuelve tarde)
    C-->>A: descartado: ya hay resultado
    U->>C: ObtenerResultado(job_id)
    C-->>U: métricas y modelo entrenado
```

## Estados de un trabajo

```mermaid
stateDiagram-v2
    [*] --> PENDIENTE: EnviarTrabajo o EnviarGrid
    PENDIENTE --> CORRIENDO: un nodo lo pide
    CORRIENDO --> TERMINADO: ReportarResultado (el primero gana)
    CORRIENDO --> PENDIENTE: nodo caído, plazo vencido o error (quedan intentos)
    CORRIENDO --> FALLIDO: se agotaron los intentos (3)
    FALLIDO --> PENDIENTE: el usuario lo reenvía
    TERMINADO --> [*]
```

## Patrones de diseño

### Núcleo (los cinco obligatorios)

| Patrón | Dónde | Problema que resuelve | Cómo se comprobó |
|---|---|---|---|
| **Coordinador con cola de trabajos** | `sistema/coordinador.py`: `_encolar`, `PedirTrabajo`, `PRIORIDAD` | Un solo lugar que convierte peticiones en trabajos, sabe en qué estado está cada uno y reasigna los de un nodo caído. La cola entrega primero los trabajos pesados (CNN) para que ninguno quede solo al final. | 10 escenarios en `pruebas/prueba_coordinador.py`; 306 trabajos distribuidos en las mediciones sin pérdidas. |
| **Health check y heartbeat** | Nodo: `_bucle_latidos` (cada 2 s). Coordinador: `_vigilar`. Docker: `HEALTHCHECK` del nodo (datos + registro) y del coordinador (`sistema/salud.py`, llamada gRPC real). | Saber si un nodo sigue vivo sin preguntarle. Si faltan 3 latidos seguidos (6 s), el nodo queda `CAIDO` y sus trabajos vuelven a la cola. Un nodo sin datos no se registra y no recibe trabajo. Los nodos no arrancan hasta que el coordinador está `healthy`. | `docker kill` a un nodo en la época 4: marcado `CAIDO` a los 6.3 s y su trabajo reasignado. |
| **Timeout** | Cada llamada gRPC lleva plazo (`sistema/reintentos.py`: 5 s; latido 2 s; entrega de resultado 30 s). Cada trabajo tiene plazo según su modelo (`PLAZO_LINEAL_S`=120, `PLAZO_MLP_S`=600, `PLAZO_CNN_S`=1800). | Nunca esperar indefinidamente. Un nodo lento (vivo pero sin terminar) pierde el trabajo al vencer el plazo, y en su siguiente latido el coordinador le pide cancelarlo. | `prueba_plazo_vencido`; prueba con plazo de CNN de 4 s: el trabajo se canceló y reasignó 3 veces y quedó `FALLIDO`. |
| **Retry con backoff** | `sistema/reintentos.py`: backoff exponencial con *full jitter* (0.25 s, 0.5 s, 1 s… hasta 8 s), máximo 6 intentos. Solo para errores pasajeros (`UNAVAILABLE`, `DEADLINE_EXCEEDED`, `RESOURCE_EXHAUSTED`). Además, un trabajo cuyo pipeline falla se reintenta hasta `MAX_INTENTOS` = 3. | Sobrevivir a fallas pasajeras (coordinador reiniciándose, red saturada) sin que todos los nodos reintenten al mismo instante. Un `INVALID_ARGUMENT` no se reintenta: reintentar no lo arregla. Es seguro reintentar porque todo es idempotente. | `prueba_fallos_y_reintentos`; los nodos se re-registran solos cuando el coordinador se reinicia (`prueba_reinicio_del_coordinador`). |
| **Idempotencia** (`job_id`) | `pipelines/comun.py`: `job_id` = hash de la configuración completa (con valores por omisión) + versión de los datos + semilla. Coordinador: `ya_existia`, un resultado por `job_id`. Escritura atómica (`ruta_temporal` + `os.replace`). | Repetir o reasignar un trabajo no lo duplica ni cambia el resultado. Envío repetido: devuelve el existente. Resultado tardío de un nodo lento: se descarta. Nadie lee un archivo a medias. Semillas fijas y algoritmos deterministas: repetir da las mismas métricas. | `prueba_pipelines.py` (repetir y reanudar dan métricas idénticas); `prueba_envio_repetido`; resultado duplicado descartado; 102/102 métricas idénticas a la referencia en las mediciones. |

### Recomendados (usamos dos)

| Patrón | Dónde | Problema que resuelve | Cómo se comprobó |
|---|---|---|---|
| **Consumidores competidores** | Nodo: `pedir_y_lanzar`. Coordinador: `PedirTrabajo`. | Los nodos piden trabajo cuando tienen un hueco, en vez de que el coordinador se lo empuje: el reparto se equilibra solo (un nodo más rápido toma más trabajos) y los nodos no necesitan servidor propio. | En las mediciones con 4 nodos el reparto quedó 19 / 9 / 3 / 3 trabajos sin configurarlo: los dos nodos que tomaron las CNN más largas (≈2 min) hicieron solo 3 trabajos, y mientras tanto otro despachó 19 trabajos cortos. |
| **Bulkhead** | Nodo: capacidad por modelo (`CAPACIDAD`) y `MAX_TRABAJOS`; un proceso trabajador por hueco; límites de CPU y memoria por contenedor. Coordinador: cupo de flujos de eventos (`MAX_DASHBOARDS`) y una cola propia por suscriptor que descarta eventos si se llena. Dashboard: contenedor propio (0.5 CPU), un solo flujo hacia el coordinador y cupo de navegadores (`MAX_NAVEGADORES`). | Que un compartimento saturado no hunda a los demás: una CNN no acapara el nodo; un entrenamiento que revienta no tumba al nodo; muchas visitas al dashboard no llegan al coordinador. | `prueba_bulkhead_dashboard`; `prueba_prioridad_y_bulkhead`; `pruebas/carga_dashboard.py`: 60 navegadores, 50 aceptados, el coordinador sin cambios (8.8 ms → 3.6 ms); dashboard muerto 25 s y el sistema siguió entrenando. |

### Otros que agregamos (y por qué)

| Patrón / técnica | Por qué |
|---|---|
| **Checkpoints por época** en un volumen compartido y copiados al coordinador (`pipelines/entrenamiento_torch.py`, `SubirCheckpoint`) | Lo pide el proyecto para MLP y CNN: un trabajo reasignado sigue desde la última época en vez de empezar de cero. El orden de los datos de cada época sale de (semilla, época), así que reanudar da exactamente el mismo resultado. Probado: CNN reanudada desde la época 4 con métricas idénticas a una corrida sin interrupción. Con nodos en varias computadoras (sin disco compartido), el coordinador entrega la última copia junto con la asignación. |
| **Estado del coordinador en disco** (`estado.json`, escritura atómica, `restart: unless-stopped`) | Si el coordinador se cae, al volver recupera la cola y los resultados; los trabajos que estaban corriendo esperan a que su nodo se vuelva a registrar o regresan a la cola. Cada envío y cada resultado se guardan antes de responder. |
| **Cancelación de trabajos reasignados** (`RespuestaLatido.cancelar`) | Un nodo lento que perdió su trabajo deja de gastar CPU en él. |
| **Verificación de la versión de datos en el nodo** | Antes de correr, el nodo recalcula el `job_id` con sus datos: si no coincide con el del coordinador, tiene otros datos y no corre (sus métricas no servirían). |

### Patrones que no usamos

| Patrón | Por qué no |
|---|---|
| **Circuit Breaker** | No se implementó. Con consumidores competidores, un nodo defectuoso solo recibe trabajo cuando lo pide, cada trabajo tiene un máximo de 3 intentos y un nodo con datos distintos se detecta por el `job_id`. Sería una mejora para dejar de darle trabajo a un nodo que falla una y otra vez. |
| **Colas de mensajes** (Kafka, RabbitMQ) | El coordinador ya es la cola; agregar otra pieza sería otra dependencia que puede fallar, sin resolver un problema que tengamos. |
| **Balanceador externo / Embajador** | Hay un solo coordinador y los nodos se conectan a él directamente por gRPC. |

## Decisiones y límites

- **gRPC con la configuración en JSON**: los tres modelos tienen parámetros distintos y el `job_id`
  se calcula sobre ese mismo diccionario; la validación la hace el coordinador (`INVALID_ARGUMENT`).
- **Pull en vez de push**: más simple (los nodos no tienen servidor) y equilibra la carga solo.
- **Un proceso trabajador persistente por hueco**: importa PyTorch una vez; para cancelar se mata
  el proceso y se arranca otro. La versión con un proceso nuevo por trabajo perdía ~2 s por trabajo.
- **Checkpoints en el volumen compartido y en el coordinador**: en una sola máquina basta el volumen
  compartido. Con varias computadoras (unidas con NetBird, `docker-compose.nodo.yml`) no hay disco
  común, así que cada nodo sube su checkpoint al coordinador (como máximo uno cada 30 s, por una
  conexión aparte de la de los latidos) y el coordinador se lo da al nodo que recibe el trabajo
  reasignado. Se prefirió a un disco de red (NFS/SMB) porque no requiere configurar carpetas
  compartidas ni contraseñas en cada computadora. En la prueba real con 3 computadoras, subir uno
  por época por la misma conexión retrasaba los latidos y producía caídas falsas.
- **Un solo coordinador**: es un punto único de falla; se mitiga con el estado en disco y el reinicio
  automático, pero no está replicado. Al volver, los nodos se re-registran y conservan sus trabajos
  (siguieron entrenando mientras estaba caído).
- **Reconexión del canal gRPC** (`sistema/canal.py`, `Nodo._reconectar`): en el ensayo de la demo,
  tras un `docker kill` del coordinador el canal de los nodos no volvía a conectarse (minutos), aunque
  un canal nuevo conectaba al instante. Ahora la espera de reconexión tiene tope de 2 s y, si fallan 3
  latidos seguidos, el nodo descarta el canal y crea uno nuevo.
- **Todo en una máquina**: los nodos compiten por el mismo procesador (con 4 CNN a la vez cada una
  tarda 2.16 veces más), lo que limita la reducción de tiempo con 4 nodos (ver la sección
  Reporte de medición del README).
