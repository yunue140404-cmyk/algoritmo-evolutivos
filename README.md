# Ruteo de vehículos de reparto con algoritmos genéticos (CVRP)

Proyecto del **3er parcial de Algoritmos Evolutivos** · Tecnológico de Estudios Superiores de Ixtapaluca (TESI) · Ing. en Sistemas Computacionales.

**Problema:** un centro de distribución debe atender a 40 clientes con una flota de vehículos de capacidad 100.
Se minimiza la distancia total recorrida (km), con cada cliente visitado una sola vez y sin exceder la capacidad.
Es el *Capacitated Vehicle Routing Problem* (CVRP), un problema NP-difícil.

**Método:** algoritmo genético con representación por permutación, decodificación *Split* (Prins, 2004),
selección por torneo, cruce OX, mutación por intercambio/inversión, elitismo y paro por estancamiento.
Incluye una variante memética (búsqueda local 2-opt) como mejora propuesta.
Se compara contra: búsqueda aleatoria (sin evolución), vecino más cercano y Clarke y Wright (métodos tradicionales).

## Estructura

| Archivo | Descripción |
|---|---|
| `generador_datos.py` | Genera la instancia (CSV) de forma reproducible con semilla |
| `datos/clientes.csv` | Instancia usada en el informe (40 clientes + depósito, semilla 2026) |
| `cvrp_ga.py` | Algoritmo genético, Split, operadores, líneas base y gráficas |
| `config.json` | Parámetros configurables (sin editar el código) |
| `experimentos.py` | 6 configuraciones × 20 semillas + líneas base; genera tablas y gráficas |
| `pruebas.py` | 10 pruebas automáticas (`unittest`) |
| `resultados/` | `resultados.json` y gráficas del informe |

## Instalación

Requiere Python 3.9 o superior.

```bash
pip install -r requirements.txt
```

## Ejecución

```bash
python generador_datos.py          # (opcional) vuelve a crear datos/clientes.csv
python cvrp_ga.py config.json      # una corrida del AG + líneas base; guarda gráficas en resultados/
python experimentos.py             # experimento completo (20 semillas, ~7 min)
python experimentos.py 5           # versión rápida (5 semillas)
python pruebas.py                  # pruebas automáticas
```

Para usar otra instancia: `python generador_datos.py --n 60 --semilla 7 --salida datos/clientes_60.csv`
y cambia `archivo_datos` en `config.json`.

## Parámetros (`config.json`)

| Parámetro | Significado |
|---|---|
| `archivo_datos` | CSV de la instancia (`id,x_km,y_km,demanda`; `id=0` es el depósito) |
| `capacidad` | Capacidad de cada vehículo |
| `tam_poblacion`, `generaciones` | Tamaño de población y máximo de generaciones |
| `prob_cruce`, `prob_mutacion` | Probabilidades de cruce y mutación |
| `k_torneo`, `elitismo` | Tamaño del torneo y número de élites |
| `paro_estancamiento` | Generaciones sin mejora para detener (0 = desactivado) |
| `semilla` | Semilla aleatoria (reproducibilidad) |
| `busqueda_local` | `true` activa 2-opt (algoritmo memético) |

Si falta un parámetro, tiene un valor fuera de rango o el archivo de datos no existe, el programa muestra un
mensaje de error claro y termina.

## Resultados principales (instancia de 40 clientes, 20 semillas)

| Método | Distancia total (km) |
|---|---|
| Búsqueda aleatoria (30,100 evaluaciones) | 306.18 ± 6.30 |
| Vecino más cercano | 228.83 |
| AG básico (C3: N=100, pc=0.9, pm=0.2) | 175.28 ± 3.97 |
| Clarke y Wright | 170.76 |
| AG memético (C5) | 171.89 ± 3.20 (mejor corrida: 167.42) |

## Reproducibilidad

Todas las corridas usan semillas fijas (1 a 20). Los resultados exactos pueden variar ligeramente entre versiones
de Python porque la biblioteca `random` puede cambiar su implementación interna. Los tiempos dependen del equipo.

## Referencias

Prins, C. (2004). A simple and effective evolutionary algorithm for the vehicle routing problem.
*Computers & Operations Research, 31*(12), 1985–2002. https://doi.org/10.1016/S0305-0548(03)00158-8

Clarke, G., & Wright, J. W. (1964). Scheduling of vehicles from a central depot to a number of delivery points.
*Operations Research, 12*(4), 568–581.

Eiben, A. E., & Smith, J. E. (2015). *Introduction to evolutionary computing* (2.ª ed.). Springer.

## Integrantes

1.-Ramírez González Yunuem Dessire 2.-Corro Hernández Damaris Yurai 3.-Cruz Martínez Libni Itai 4.-Martínez López Isaac Gael 5.- Reyes Reyes Guadalupe Arely
