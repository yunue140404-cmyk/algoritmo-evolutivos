"""
Algoritmo genetico para el Problema de Ruteo de Vehiculos con Capacidad (CVRP).
Algoritmos Evolutivos - TESI - 3er parcial.

Problema : un deposito y n clientes con demanda; una flota homogenea de capacidad Q.
Objetivo : minimizar la distancia total recorrida (km).
Restriccion: la carga de cada ruta no puede exceder Q; cada cliente se visita una sola vez.

Diseno (Prins, 2004):
  - Representacion : permutacion de clientes ("giant tour"), sin delimitadores de ruta.
  - Decodificacion : procedimiento Split (programacion dinamica) que parte la permutacion en
                     rutas factibles de costo minimo -> toda solucion es factible por construccion.
  - Poblacion inicial: permutaciones aleatorias.
  - Seleccion      : torneo de tamano k.
  - Cruce          : OX (Order Crossover).
  - Mutacion       : intercambio (swap) o inversion de segmento.
  - Elitismo       : se conservan los mejores individuos.
  - Criterio de paro: maximo de generaciones o estancamiento (generaciones sin mejora).
  - Opcional (mejora propuesta): busqueda local 2-opt en cada ruta (algoritmo memetico).

Uso:  python cvrp_ga.py [config.json]
"""
import csv
import json
import math
import os
import random
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PARAMS_OBLIGATORIOS = {
    "archivo_datos": str, "capacidad": (int, float), "tam_poblacion": int, "generaciones": int,
    "prob_cruce": (int, float), "prob_mutacion": (int, float), "k_torneo": int, "elitismo": int,
    "paro_estancamiento": int, "semilla": int, "busqueda_local": bool,
}


# ----------------------------------------------------------------- datos y validacion
def validar_config(cfg):
    """Manejo basico de errores: verifica presencia, tipo y rango de los parametros."""
    for k, t in PARAMS_OBLIGATORIOS.items():
        if k not in cfg:
            raise ValueError(f"Falta el parametro '{k}' en la configuracion")
        if not isinstance(cfg[k], t):
            raise ValueError(f"El parametro '{k}' tiene un tipo invalido: {type(cfg[k]).__name__}")
    if cfg["tam_poblacion"] < 4 or cfg["generaciones"] < 1:
        raise ValueError("tam_poblacion debe ser >= 4 y generaciones >= 1")
    for p in ("prob_cruce", "prob_mutacion"):
        if not 0 <= cfg[p] <= 1:
            raise ValueError(f"{p} debe estar entre 0 y 1")
    if not 1 <= cfg["k_torneo"] <= cfg["tam_poblacion"]:
        raise ValueError("k_torneo debe estar entre 1 y tam_poblacion")
    if not 0 <= cfg["elitismo"] < cfg["tam_poblacion"]:
        raise ValueError("elitismo debe estar entre 0 y tam_poblacion - 1")
    return cfg


def cargar_instancia(ruta, capacidad):
    """Lee el CSV (id,x_km,y_km,demanda). La fila id=0 es el deposito. Devuelve un dict."""
    if not os.path.isfile(ruta):
        raise FileNotFoundError(f"No se encontro el archivo de datos: {ruta}. "
                                f"Generalo con: python generador_datos.py")
    xs, ys, dem = [], [], []
    with open(ruta, newline="", encoding="utf-8") as f:
        for fila in csv.DictReader(f):
            xs.append(float(fila["x_km"])); ys.append(float(fila["y_km"])); dem.append(int(fila["demanda"]))
    if len(xs) < 3:
        raise ValueError("El archivo debe tener un deposito y al menos 2 clientes")
    if max(dem) > capacidad:
        raise ValueError("Hay clientes con demanda mayor que la capacidad del vehiculo")
    n = len(xs) - 1
    d = [[math.hypot(xs[i] - xs[j], ys[i] - ys[j]) for j in range(n + 1)] for i in range(n + 1)]
    return dict(n=n, x=xs, y=ys, dem=dem, d=d, Q=capacidad)


# ----------------------------------------------------------------- decodificacion (Split)
def split(perm, inst):
    """Parte la permutacion en rutas factibles de costo minimo (DP). Devuelve (costo, rutas)."""
    d, dem, Q = inst["d"], inst["dem"], inst["Q"]
    n = len(perm)
    INF = float("inf")
    V = [INF] * (n + 1)
    P = [0] * (n + 1)
    V[0] = 0.0
    for i in range(1, n + 1):
        carga, costo, j = 0, 0.0, i
        while j <= n:
            c = perm[j - 1]
            carga += dem[c]
            if carga > Q:
                break
            costo = d[0][c] if j == i else costo + d[perm[j - 2]][c]
            total = V[i - 1] + costo + d[c][0]
            if total < V[j]:
                V[j] = total
                P[j] = i - 1
            j += 1
    rutas, j = [], n
    while j > 0:
        rutas.append(perm[P[j]:j])
        j = P[j]
    rutas.reverse()
    return V[n], rutas


def costo_ruta(ruta, d):
    if not ruta:
        return 0.0
    c = d[0][ruta[0]] + d[ruta[-1]][0]
    for a, b in zip(ruta, ruta[1:]):
        c += d[a][b]
    return c


def costo_total(rutas, d):
    return sum(costo_ruta(r, d) for r in rutas)


def dos_opt(ruta, d):
    """Busqueda local 2-opt dentro de una ruta (deposito en ambos extremos)."""
    r = list(ruta)
    mejor = costo_ruta(r, d)
    mejoro = True
    while mejoro:
        mejoro = False
        for i in range(len(r) - 1):
            for j in range(i + 1, len(r)):
                cand = r[:i] + r[i:j + 1][::-1] + r[j + 1:]
                c = costo_ruta(cand, d)
                if c < mejor - 1e-12:
                    r, mejor, mejoro = cand, c, True
    return r


# ----------------------------------------------------------------- operadores geneticos
def torneo(pob, fit, k, rng):
    idx = rng.sample(range(len(pob)), k)
    return pob[min(idx, key=lambda i: fit[i])]


def cruce_ox(p1, p2, rng):
    """Order Crossover: copia un segmento de p1 y completa con el orden relativo de p2."""
    n = len(p1)
    a, b = sorted(rng.sample(range(n), 2))
    hijo = [None] * n
    hijo[a:b + 1] = p1[a:b + 1]
    usados = set(p1[a:b + 1])
    resto = [g for g in p2[b + 1:] + p2[:b + 1] if g not in usados]
    pos = [i for i in list(range(b + 1, n)) + list(range(0, a))]
    for i, g in zip(pos, resto):
        hijo[i] = g
    return hijo


def mutar(ind, pm, rng):
    """Con probabilidad pm: intercambio de dos clientes o inversion de un segmento."""
    if rng.random() >= pm:
        return ind
    ind = list(ind)
    a, b = sorted(rng.sample(range(len(ind)), 2))
    if rng.random() < 0.5:
        ind[a], ind[b] = ind[b], ind[a]
    else:
        ind[a:b + 1] = ind[a:b + 1][::-1]
    return ind


# ----------------------------------------------------------------- algoritmo genetico
def evaluar(perm, inst, memetico):
    costo, rutas = split(perm, inst)
    if memetico:
        rutas = [dos_opt(r, inst["d"]) for r in rutas]
        perm = [c for r in rutas for c in r]
        costo, rutas = split(perm, inst)
    return costo, perm


def ejecutar_ga(cfg, inst):
    """Ejecuta el AG. Devuelve un diccionario con la mejor solucion y los historiales."""
    rng = random.Random(cfg["semilla"])
    N, G, n = cfg["tam_poblacion"], cfg["generaciones"], inst["n"]
    memetico = cfg["busqueda_local"]
    t0 = time.perf_counter()
    pob = []
    for _ in range(N):
        p = list(range(1, n + 1)); rng.shuffle(p); pob.append(p)
    evals = 0
    fit = []
    for i in range(N):
        c, pob[i] = evaluar(pob[i], inst, memetico); fit.append(c); evals += 1
    mejor_c, mejor_p, gen_mejor = min(fit), None, 0
    mejor_p = list(pob[fit.index(mejor_c)])
    hist_mejor, hist_prom, hist_div = [], [], []
    sin_mejora = 0
    for g in range(G):
        hist_mejor.append(mejor_c)
        hist_prom.append(sum(fit) / N)
        hist_div.append(len(set(map(tuple, pob))) / N)
        orden = sorted(range(N), key=lambda i: fit[i])
        nueva = [list(pob[i]) for i in orden[:cfg["elitismo"]]]
        while len(nueva) < N:
            p1 = torneo(pob, fit, cfg["k_torneo"], rng)
            p2 = torneo(pob, fit, cfg["k_torneo"], rng)
            hijo = cruce_ox(p1, p2, rng) if rng.random() < cfg["prob_cruce"] else list(p1)
            nueva.append(mutar(hijo, cfg["prob_mutacion"], rng))
        pob, fit = [], []
        for ind in nueva:
            c, ind = evaluar(ind, inst, memetico); pob.append(ind); fit.append(c); evals += 1
        i_b = min(range(N), key=lambda i: fit[i])
        if fit[i_b] < mejor_c - 1e-9:
            mejor_c, mejor_p, gen_mejor, sin_mejora = fit[i_b], list(pob[i_b]), g + 1, 0
        else:
            sin_mejora += 1
        if cfg["paro_estancamiento"] > 0 and sin_mejora >= cfg["paro_estancamiento"]:
            break
    costo, rutas = split(mejor_p, inst)
    return dict(costo=costo, rutas=rutas, gen_estab=gen_mejor, evals=evals, generaciones_run=len(hist_mejor),
                tiempo=time.perf_counter() - t0, hist=hist_mejor, prom=hist_prom, div=hist_div)


# ----------------------------------------------------------------- lineas base
def busqueda_aleatoria(inst, presupuesto, semilla):
    """Linea base 'sin evolucion': mejor de `presupuesto` permutaciones aleatorias."""
    rng = random.Random(semilla)
    n = inst["n"]
    mejor, acumulado = float("inf"), 0.0
    for _ in range(presupuesto):
        p = list(range(1, n + 1)); rng.shuffle(p)
        c, _ = split(p, inst)
        acumulado += c
        mejor = min(mejor, c)
    return mejor, acumulado / presupuesto


def vecino_mas_cercano(inst):
    """Metodo tradicional 1: heuristica constructiva del vecino mas cercano con capacidad."""
    d, dem, Q, n = inst["d"], inst["dem"], inst["Q"], inst["n"]
    por_visitar, rutas = set(range(1, n + 1)), []
    while por_visitar:
        ruta, actual, carga = [], 0, 0
        while True:
            cand = [c for c in por_visitar if carga + dem[c] <= Q]
            if not cand:
                break
            sig = min(cand, key=lambda c: d[actual][c])
            ruta.append(sig); carga += dem[sig]; por_visitar.remove(sig); actual = sig
        rutas.append(ruta)
    return costo_total(rutas, d), rutas


def clarke_wright(inst):
    """Metodo tradicional 2: algoritmo de ahorros de Clarke y Wright (1964), version paralela."""
    d, dem, Q, n = inst["d"], inst["dem"], inst["Q"], inst["n"]
    rutas = {i: [i] for i in range(1, n + 1)}
    donde = {i: i for i in range(1, n + 1)}
    cargas = {i: dem[i] for i in range(1, n + 1)}
    ahorros = sorted(((d[0][i] + d[0][j] - d[i][j], i, j) for i in range(1, n + 1) for j in range(i + 1, n + 1)),
                     reverse=True)
    for s, i, j in ahorros:
        if s <= 0:
            break
        ri, rj = donde[i], donde[j]
        if ri == rj or cargas[ri] + cargas[rj] > Q:
            continue
        A, B = rutas[ri], rutas[rj]
        if A[-1] == i and B[0] == j:
            nueva = A + B
        elif A[0] == i and B[-1] == j:
            nueva = B + A
        elif A[0] == i and B[0] == j:
            nueva = A[::-1] + B
        elif A[-1] == i and B[-1] == j:
            nueva = A + B[::-1]
        else:
            continue
        rutas[ri] = nueva; cargas[ri] += cargas[rj]
        del rutas[rj], cargas[rj]
        for c in nueva:
            donde[c] = ri
    lista = list(rutas.values())
    return costo_total(lista, d), lista


# ----------------------------------------------------------------- graficas y reporte
def graficar_rutas(inst, rutas, ruta_png, titulo):
    plt.figure(figsize=(6, 5.6))
    cmap = plt.get_cmap("tab10")
    for k, r in enumerate(rutas):
        xs = [inst["x"][0]] + [inst["x"][c] for c in r] + [inst["x"][0]]
        ys = [inst["y"][0]] + [inst["y"][c] for c in r] + [inst["y"][0]]
        plt.plot(xs, ys, "-o", color=cmap(k % 10), ms=4, lw=1.4, label=f"Ruta {k + 1} ({sum(inst['dem'][c] for c in r)}/{inst['Q']:.0f})")
    plt.scatter([inst["x"][0]], [inst["y"][0]], marker="s", s=110, c="k", zorder=5, label="Deposito")
    plt.xlabel("x (km)"); plt.ylabel("y (km)"); plt.title(titulo); plt.grid(alpha=.3)
    plt.legend(fontsize=7, ncol=2, loc="upper right"); plt.tight_layout(); plt.savefig(ruta_png, dpi=150); plt.close()


def graficar_convergencia(res, ruta_png):
    plt.figure(figsize=(7, 4))
    plt.plot(res["hist"], lw=2, label="Mejor distancia")
    plt.plot(res["prom"], ls="--", label="Distancia promedio de la poblacion")
    plt.xlabel("Generacion"); plt.ylabel("Distancia total (km)"); plt.title("Convergencia del AG")
    plt.grid(alpha=.3); plt.legend(); plt.tight_layout(); plt.savefig(ruta_png, dpi=150); plt.close()


if __name__ == "__main__":
    ruta_cfg = sys.argv[1] if len(sys.argv) > 1 else "config.json"
    try:
        with open(ruta_cfg, encoding="utf-8") as f:
            cfg = validar_config(json.load(f))
        inst = cargar_instancia(cfg["archivo_datos"], cfg["capacidad"])
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as e:
        print(f"[ERROR] {e}")
        sys.exit(1)
    res = ejecutar_ga(cfg, inst)
    c_nn, _ = vecino_mas_cercano(inst)
    c_cw, _ = clarke_wright(inst)
    c_rand, c_rand_prom = busqueda_aleatoria(inst, res["evals"], cfg["semilla"])
    os.makedirs("resultados", exist_ok=True)
    graficar_convergencia(res, "resultados/corrida_convergencia.png")
    graficar_rutas(inst, res["rutas"], "resultados/corrida_mejor_ruta.png", f"Mejor solucion del AG: {res['costo']:.2f} km")
    print(f"Clientes: {inst['n']}  |  capacidad: {inst['Q']:.0f}  |  demanda total: {sum(inst['dem'])}")
    print(f"AG  (N={cfg['tam_poblacion']}, pc={cfg['prob_cruce']}, pm={cfg['prob_mutacion']}, memetico={cfg['busqueda_local']}): "
          f"{res['costo']:.2f} km en {len(res['rutas'])} rutas | gen. de estabilizacion: {res['gen_estab']} | "
          f"evaluaciones: {res['evals']} | tiempo: {res['tiempo']:.2f} s")
    print(f"Busqueda aleatoria (mismo presupuesto) : {c_rand:.2f} km   (permutacion aleatoria promedio: {c_rand_prom:.2f} km)")
    print(f"Vecino mas cercano                     : {c_nn:.2f} km")
    print(f"Clarke y Wright (ahorros)              : {c_cw:.2f} km")
    for k, r in enumerate(res["rutas"], 1):
        print(f"  Ruta {k}: deposito -> " + " -> ".join(map(str, r)) + f" -> deposito  (carga {sum(inst['dem'][c] for c in r)}/{inst['Q']:.0f}, {costo_ruta(r, inst['d']):.2f} km)")
