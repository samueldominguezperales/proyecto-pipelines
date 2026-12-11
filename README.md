# Servidor distribuido de pipelines de entrenamiento

Sistema distribuido que recibe peticiones para entrenar tres modelos (regresión lineal, MLP y CNN) con los datos de nuScenes mini y las reparte entre varios nodos que trabajan en paralelo. Los componentes se comunican con gRPC y corren en contenedores Docker.

## Integrantes

- Justin Eliot Joao Flores Espinoza
- Osvaldo Hernandez Mendez
- Samuel Dominguez Perales

## Arquitectura

![Diagrama de arquitectura](docs/arquitectura.svg)

- Cliente: envía los trabajos y consulta los resultados.
- Coordinador: recibe las peticiones, genera los trabajos del grid search, los pone en una cola y guarda un solo resultado por trabajo.
- Nodos: piden trabajo cuando están libres, entrenan el modelo y entregan las métricas y el modelo entrenado.
- Dashboard: muestra en tiempo real lo que está corriendo.

La explicación completa está en [Arquitectura y patrones de diseño](docs/arquitectura.md).

## Patrones de diseño

| Patrón | Por qué lo usamos |
|---|---|
| Coordinador con cola de trabajos | Un solo lugar reparte los trabajos, sabe en qué estado está cada uno y reasigna los de un nodo caído. |
| Health check y heartbeat | Cada nodo avisa cada 2 segundos que sigue vivo. Si pasan 6 segundos sin aviso, se marca como caído y sus trabajos vuelven a la cola. |
| Timeout | Cada llamada y cada trabajo tienen un plazo máximo, para no esperar indefinidamente a un nodo lento. |
| Retry con backoff | Las llamadas que fallan por causas pasajeras se reintentan, esperando más cada vez y con un máximo de intentos. |
| Idempotencia | Cada trabajo tiene un identificador que sale del modelo, la configuración, los datos y la semilla. Si se repite, no se duplica. |
| Consumidores competidores | Los nodos piden trabajo cuando están libres. Los más rápidos toman más y el reparto se equilibra solo. |
| Bulkhead | Cada nodo limita cuántos trabajos corre a la vez y cada contenedor tiene un límite de CPU y memoria. |

## Cómo levantar el sistema desde cero

Se necesita Docker Desktop y Python 3.12. Los comandos se corren en PowerShell, dentro de la carpeta del proyecto.

### 1. Descargar los datos

Descargar nuScenes v1.0-mini de la carpeta de Drive del profesor y descomprimir todas las partes en la misma carpeta.

### 2. Preparar los datos

Se hace una sola vez. En los dos últimos comandos, cambiar RUTA por el lugar donde quedó la carpeta v1.0-mini.

python -m venv .venv

.venv\Scripts\python -m pip install -r datos/requirements.txt

.venv\Scripts\python datos/preparar.py --nuscenes "RUTA\v1.0-mini"

.venv\Scripts\python datos/recortes.py --nuscenes "RUTA\v1.0-mini"

Esto crea en datos/salida la tabla de objetos (objetos.csv) y los recortes de imagen (recortes.npy). La partición es por escena: 7 para entrenamiento, 1 para validación y 2 para prueba.

### 3. Encender el sistema

docker compose build

docker compose up -d --scale nodo=2

Arrancan el coordinador, el dashboard y 2 nodos. Para usar más nodos se cambia el número. Este comando muestra los nodos conectados:

docker compose run --rm cliente resumen

### 4. Enviar los trabajos

docker compose run --rm cliente referencia --etiqueta prueba

Envía los 34 trabajos del conjunto de referencia (8 regresiones lineales, 18 MLP y 8 CNN), espera a que terminen y muestra el mejor de cada modelo. Para descargar un modelo entrenado con sus métricas, cambiar JOB_ID por el identificador del trabajo:

docker compose run --rm cliente resultado JOB_ID

### 5. Apagar el sistema

docker compose down -v

También borra los trabajos guardados, para empezar de cero la siguiente vez.

### Usar varias computadoras

La primera computadora enciende el sistema con los pasos anteriores. En las demás se copia la carpeta datos/salida y se crea un archivo llamado .env con estas dos líneas, usando la IP de la primera computadora:

COORDINADOR=IP:50051

MAQUINA=pc2

Después se enciende solo el nodo:

docker compose -f docker-compose.nodo.yml up -d --build

## Tolerancia a fallos e idempotencia

Caída de un nodo: mientras se entrena una CNN, se detiene un nodo con este comando.

docker kill pipelines-nodo-1

El coordinador lo marca como caído a los 6 segundos y le pasa su trabajo a otro nodo, que continúa desde el último checkpoint. En nuestras pruebas el resultado fue idéntico al de un entrenamiento sin interrupción.

Envío repetido: se vuelve a correr el comando del paso 4. El sistema responde que los trabajos ya existían y no los entrena otra vez.

Nodo lento: si vence el plazo del trabajo, se reasigna a otro nodo. Si el primero entrega tarde, su resultado se descarta.

Caída del coordinador: la cola y los resultados se guardan en disco. Al volver a arrancar, los recupera y sigue donde iba.

## Reporte de medición

Se midió el conjunto de referencia con 1, 2 y 4 nodos, 3 veces cada configuración, con los mismos datos, partición y semillas. Todos los nodos corrieron en la misma computadora (Intel i7-14700KF), cada uno con 4 CPUs y 2 GB de memoria.

Reducción (%) = (T_base − T_distribuido) / T_base × 100

T_base es el tiempo de los 34 trabajos en un solo contenedor, sin el sistema. T_distribuido es el tiempo con el sistema y cuenta el arranque de los contenedores y la copia de los datos.

### Tiempos

| Configuración | Promedio | Variación (desv. est.) | Reducción |
|---|---|---|---|
| Sin distribuir (T_base) | 279.4 s | 5.1 s | |
| 1 nodo | 289.8 s | 6.1 s | -3.7 % |
| 2 nodos | 195.0 s | 1.1 s | 30.2 % |
| 4 nodos | 188.2 s | 4.8 s | 32.7 % |

![Tiempos por configuración](docs/tiempos.svg)

- Con 1 nodo tarda un poco más, porque se suma el arranque del sistema y no hay trabajo en paralelo.
- De 2 a 4 nodos mejora poco, porque todos comparten el mismo procesador: con 4 CNN a la vez, cada una tarda 2.16 veces lo que tarda sola.

### Métricas contra la referencia

Se comparó cada trabajo distribuido con el mismo trabajo sin distribuir. La tolerancia fijada es de 0.0001 y la diferencia fue cero en todos.

| Modelo | Trabajos iguales | Mejor en validación | El mismo en prueba |
|---|---|---|---|
| Regresión lineal | 72 de 72 | RMSE 1.097, R² 0.602 | RMSE 1.037, R² 0.604 |
| MLP | 162 de 162 | RMSE 0.729, R² 0.824 | RMSE 0.750, R² 0.793 |
| CNN | 72 de 72 | Exactitud 0.800 | Exactitud 0.826 |

Matriz de confusión de la mejor CNN en prueba:

| Real | Predijo vehículo | Predijo peatón | Predijo otros |
|---|---|---|---|
| Vehículo | 2667 | 295 | 44 |
| Peatón | 311 | 991 | 52 |
| Otros | 44 | 32 | 35 |

Para repetir la medición:

python -m medicion.medir --repeticiones 3 --nodos 1 2 4

### Prueba con tres computadoras

También se corrió una vez con un nodo en cada una de nuestras tres computadoras, unidas por NetBird. Los 34 trabajos dieron las mismas métricas que la referencia. El tiempo total fue de 569 segundos, porque en la computadora más lenta una sola CNN tardó 501 segundos.

## Bitácora de experimentos

La bitácora está en [docs/bitacora.pdf](docs/bitacora.pdf). Incluye el conjunto de referencia y tres experimentos propios, todos enviados por el sistema distribuido:

- EXP-00: conjunto de referencia.
- EXP-01: efecto de normalizar los datos en la regresión lineal.
- EXP-02: predecir la velocidad del objeto.
- EXP-03: cuántas épocas necesita la CNN.

Datos usados: nuScenes v1.0-mini. La regresión lineal y el MLP predicen el número de puntos de lidar de un objeto a partir de su distancia, tamaño, categoría y visibilidad. La CNN clasifica el recorte del objeto en vehículo, peatón u otros. Validación: scene-1077. Prueba: scene-0103 y scene-0916. Entrenamiento: las otras 7 escenas.

## Dashboard en tiempo real (punto extra)

Con el sistema encendido, se abre en el navegador: http://localhost:8080

Muestra los nodos vivos y caídos, qué trabajo corre cada uno, cuántos trabajos hay en cada estado y el avance de cada entrenamiento con su época y su pérdida. Se actualiza solo, sin recargar la página. Corre en su propio contenedor: si se cae, el sistema sigue entrenando.
