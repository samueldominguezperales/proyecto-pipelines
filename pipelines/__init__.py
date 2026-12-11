"""Pipelines de entrenamiento (regresión lineal, MLP y CNN).

Límite de hilos de las bibliotecas numéricas. numpy y scikit-learn usan OpenBLAS / OpenMP, que por
omisión arrancan tantos hilos como CPUs ve el sistema operativo. Dentro de un contenedor limitado a
4 CPUs, la máquina completa sigue viéndose (28 CPUs): cada trabajo arrancaba 28 hilos que se
estorbaban entre sí, y con 4 nodos un Lasso de 0.5 s llegó a tardar 108 s.

Aquí se fija ese número igual a PIPELINE_HILOS (los mismos hilos que PyTorch). Tiene que hacerse
ANTES de que se importe numpy, por eso vive en el __init__ del paquete: cualquier `import pipelines.x`
pasa primero por aquí. setdefault respeta un valor puesto a mano desde fuera.
"""

import os

_HILOS = os.environ.get("PIPELINE_HILOS", "4")
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, _HILOS)
