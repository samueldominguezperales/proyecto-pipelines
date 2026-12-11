"""Experimentos propios de la bitácora.

Cada experimento es una o varias búsquedas en malla (grids) que se ENVÍAN AL SISTEMA DISTRIBUIDO
(nunca se corren a mano): así la bitácora también prueba que el sistema funciona.

Las hipótesis se escribieron ANTES de correr los experimentos. Las conclusiones, después de ver los
resultados. Son borradores: el equipo debe revisarlos y reescribirlos con sus propias palabras.
"""

# El conjunto de referencia (34 trabajos, igual para todos los equipos) también va en la bitácora.
# Sus resultados salen de una de las corridas de medición con 4 nodos.
REFERENCIA = {
    "id": "EXP-00",
    "titulo": "Conjunto de referencia (34 trabajos)",
    "fuente": "distribuido/medicion/nodos4_r3.json",
    "hipotesis": (
        "El MLP debería superar a la regresión lineal en la misma tarea, porque la relación entre la "
        "distancia y el número de puntos de lidar no es lineal (los puntos caen aproximadamente con el "
        "cuadrado de la distancia). En la CNN esperamos que las imágenes de 64 px den más exactitud que "
        "las de 32 px, porque conservan más detalle."
    ),
    "conclusion": (
        "Primera parte confirmada: el mejor MLP llega a R² = 0.824 en validación y ~0.80 en prueba, contra "
        "0.602 (validación) y 0.60–0.64 (prueba) de la mejor regresión lineal. Todas las 18 configuraciones del "
        "MLP superan a todas las lineales, así que la ventaja viene del modelo y no de una configuración con "
        "suerte. Segunda parte NO confirmada: las CNN con 64 px no fueron mejores que con 32 px (exactitud de "
        "prueba promedio 0.832 contra 0.842; en validación, 0.772 contra 0.770) y tardan 3-4 veces más. A este "
        "tamaño de recorte la red ya distingue vehículo de peatón, y la clase 'otros' sigue siendo la más "
        "difícil (solo 35 de 111 aciertos en prueba en la mejor CNN), probablemente porque hay pocos ejemplos."
    ),
}

EXPERIMENTOS = [
    {
        "id": "EXP-01",
        "titulo": "Efecto de normalizar las variables en la regresión lineal",
        "hipotesis": (
            "Las variables de entrada tienen escalas muy distintas: la distancia va de 2 a 158 m, el "
            "tamaño de 0.2 a 14.5 m y la categoría es 0/1. Ridge y Lasso penalizan todos los coeficientes "
            "con el mismo alpha, así que sin normalizar la penalización no trata igual a todas las "
            "variables. Esperamos que con alpha pequeño (0.01) casi no haya diferencia, porque el modelo "
            "se parece a mínimos cuadrados y ese no depende de la escala, y que con alpha grande (1 y 10) "
            "normalizar cambie bastante el resultado, sobre todo en Lasso, que puede anular variables."
        ),
        "grids": [
            {"modelo": "lineal",
             "malla": {"tipo": ["ridge", "lasso"], "alpha": [0.01, 0.1, 1, 10], "normalizar": [True, False]},
             "fijos": {}},
        ],
        "conclusion": (
            "Parcialmente confirmada. Con alpha = 0.01 normalizar no cambia nada, como esperábamos. Pero en "
            "Ridge tampoco cambia con alpha grande: las 8 combinaciones dan R² = 0.564-0.565 en validación. Con 13,115 "
            "objetos de entrenamiento, un alpha de hasta 10 es diminuto frente al error de los datos, así que la "
            "penalización casi no actúa y la escala de las variables no importa. En Lasso sí hay una diferencia "
            "grande con alpha 1 y 10, pero al revés de lo que esperábamos: SIN normalizar funciona mejor (R² 0.536 "
            "y 0.428) que normalizado (0.012 y 0.000). Normalizado, todas las variables quedan en la misma escala y "
            "la penalización L1 anula todos los coeficientes (el modelo predice siempre el promedio). Sin "
            "normalizar, la distancia (0-158 m) necesita un coeficiente pequeño y la penalización casi no la "
            "toca. Lección: normalizar no siempre ayuda; cambia qué significa alpha. Nota aparte: la mejor por "
            "validación (Lasso, alpha 0.1, normalizado: R² 0.602) es peor en prueba (0.604) que cualquier Ridge "
            "(0.635), señal de que una sola escena de validación es poco confiable para elegir."
        ),
    },
    {
        "id": "EXP-02",
        "titulo": "Otra variable a predecir: la velocidad del objeto",
        "hipotesis": (
            "La velocidad depende sobre todo de si el objeto se está moviendo en ese momento, y eso no lo "
            "dicen el tamaño, la distancia ni la visibilidad. La categoría sí ayuda: barreras y conos "
            "siempre están quietos y los peatones van lento. Esperamos un R² bajo para ambos modelos "
            "(menor a 0.3) y que el MLP sea algo mejor que la regresión lineal, porque puede combinar la "
            "categoría con las demás variables de forma no lineal."
        ),
        "grids": [
            {"modelo": "lineal", "malla": {"tipo": ["ridge"], "alpha": [0.1, 1, 10]},
             "fijos": {"objetivo": "velocidad"}},
            {"modelo": "mlp", "malla": {"capas": [[32], [64, 32], [128, 64]], "tasa_aprendizaje": [0.001, 0.003]},
             "fijos": {"objetivo": "velocidad", "epocas": 40}},
        ],
        "conclusion": (
            "Confirmada, y peor de lo esperado: el R² es NEGATIVO en validación y en prueba para todos los "
            "modelos (lineal: -0.95 y -0.83; mejor MLP: -0.71 y -0.76), es decir, predicen peor que usar el "
            "promedio de cada partición. La causa principal es que las particiones son muy distintas: en "
            "entrenamiento casi todo está quieto (mediana 0.05 m/s, 32 % se mueve a más de 1 m/s), la escena de "
            "validación es tráfico en movimiento (mediana 8.9 m/s, 75 % se mueve) y la de prueba vuelve a estar "
            "casi quieta (mediana 0.06 m/s). Con tamaño, distancia, visibilidad y categoría no hay forma de saber "
            "si un auto está estacionado o avanzando. El MLP es algo mejor en validación, pero los MLP más grandes "
            "bajan más la pérdida de entrenamiento (0.32 -> 0.18) y empeoran en prueba (R² hasta -2.26): memorizan las escenas de "
            "entrenamiento. Para predecir velocidad harían falta variables temporales (posición en cuadros "
            "anteriores), que es justo de donde se calcula la velocidad."
        ),
    },
    {
        "id": "EXP-03",
        "titulo": "Cuántas épocas necesita la CNN",
        "hipotesis": (
            "Con más épocas la pérdida de entrenamiento sigue bajando, pero llega un punto en que la red "
            "empieza a memorizar los recortes de entrenamiento (sobreajuste). Esperamos que la exactitud de "
            "validación suba hasta unas 10-12 épocas y después se estanque o baje, y que la red más grande "
            "(16 filtros, imágenes de 64 px) se sobreajuste antes que la pequeña (8 filtros, 32 px), "
            "porque tiene muchos más parámetros para memorizar."
        ),
        "grids": [
            {"modelo": "cnn", "malla": {"epocas": [5, 12, 20, 30]},
             "fijos": {"filtros": 8, "tamano_imagen": 32, "tasa_aprendizaje": 0.003}},
            {"modelo": "cnn", "malla": {"epocas": [5, 12, 20, 30]},
             "fijos": {"filtros": 16, "tamano_imagen": 64, "tasa_aprendizaje": 0.001}},
        ],
        "conclusion": (
            "Confirmada en validación. La red pequeña (8 filtros, 32 px) alcanza su mejor exactitud de validación "
            "a las 12 épocas (0.826) y después no mejora (0.782 a 20, 0.814 a 30), aunque su pérdida de "
            "entrenamiento sigue bajando (0.45 -> 0.07). La grande (16 filtros, 64 px) se sobreajusta antes: su "
            "mejor validación es a las 5 épocas (0.802) y baja en cada paso hasta 0.768 a las 30, mientras su "
            "pérdida de entrenamiento llega a 0.01 (prácticamente memorizó los recortes). Pero la exactitud de "
            "prueba no sigue el mismo patrón (la grande es mejor en prueba a las 20 épocas: 0.848), otra vez por "
            "tener una sola escena de validación. Costo: la red grande tarda 39 s con 5 épocas y 151 s con 30, "
            "sin ganar exactitud de validación. Las 20 épocas del conjunto de referencia se eligieron para que "
            "las CNN duren más de un minuto (requisito de la medición), no porque den la mejor exactitud."
        ),
    },
]
