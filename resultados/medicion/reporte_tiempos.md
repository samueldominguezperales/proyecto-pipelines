# Reporte de tiempos

reducción (%) = (T_base − T_distribuido) / T_base × 100, con la **media** de T_base.
Tiempos de pared (incluyen arranque de contenedores y copia de datos). Cada medición parte de cero.

| Configuración | Repeticiones | Media (s) | Desv. est. (s) | Mín–máx (s) | Solo procesamiento (s) | Reducción | Métricas = referencia | Reasignaciones |
|---|---|---|---|---|---|---|---|---|
| base | 3 | 279.4 | 5.1 | 273.6–283.1 | 274.9 | — | — | — |
| 1 nodo(s) | 3 | 289.8 | 6.1 | 285.8–296.9 | 276.6 | -3.7 % | 102/102 | 0 |
| 2 nodo(s) | 3 | 195.0 | 1.1 | 193.9–196.0 | 180.9 | 30.2 % | 102/102 | 0 |
| 4 nodo(s) | 3 | 188.2 | 4.8 | 182.9–192.3 | 173.6 | 32.7 % | 102/102 | 0 |

## Mediciones individuales

| Tipo | Nodos | Rep. | Total (s) | Arranque (s) | Procesamiento (s) |
|---|---|---|---|---|---|
| base | 1 | 1 | 273.64 | — | 270.09 |
| distribuido | 1 | 1 | 285.84 | 12.37 | 272.56 |
| distribuido | 2 | 1 | 196.02 | 12.53 | 182.56 |
| distribuido | 4 | 1 | 182.87 | 13.29 | 168.6 |
| base | 1 | 2 | 281.52 | — | 277.51 |
| distribuido | 1 | 2 | 286.83 | 12.38 | 273.54 |
| distribuido | 2 | 2 | 195.02 | 12.5 | 181.57 |
| distribuido | 4 | 2 | 189.33 | 14.77 | 173.6 |
| base | 1 | 3 | 283.14 | — | 277.06 |
| distribuido | 1 | 3 | 296.87 | 12.35 | 283.56 |
| distribuido | 2 | 3 | 193.92 | 14.47 | 178.53 |
| distribuido | 4 | 3 | 192.34 | 12.8 | 178.6 |
