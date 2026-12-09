"""
Generador de datos del proyecto (Tercer parcial, Algoritmos Evolutivos).

Crea una instancia sintetica y reproducible del problema de ruteo de vehiculos con
capacidad (CVRP): un centro de distribucion (deposito) y n clientes con demanda.

Uso:
    python generador_datos.py                       # 40 clientes, semilla 2026
    python generador_datos.py --n 60 --semilla 7 --salida datos/clientes_60.csv

Salida (CSV): id, x_km, y_km, demanda   (id = 0 es el deposito, demanda = 0)
"""
import argparse
import csv
import os
import random


def generar(n=40, semilla=2026, lado_km=20.0, dem_min=5, dem_max=25):
    """Devuelve una lista de filas (id, x, y, demanda). Deposito al centro del area."""
    if n < 2:
        raise ValueError("n debe ser al menos 2 clientes")
    if dem_min < 1 or dem_max < dem_min:
        raise ValueError("rango de demanda invalido")
    rng = random.Random(semilla)
    filas = [(0, lado_km / 2, lado_km / 2, 0)]
    for i in range(1, n + 1):
        filas.append((i, round(rng.uniform(0, lado_km), 2), round(rng.uniform(0, lado_km), 2),
                      rng.randint(dem_min, dem_max)))
    return filas


def guardar(filas, ruta):
    carpeta = os.path.dirname(ruta)
    if carpeta:
        os.makedirs(carpeta, exist_ok=True)
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "x_km", "y_km", "demanda"])
        w.writerows(filas)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Generador de instancias CVRP")
    ap.add_argument("--n", type=int, default=40, help="numero de clientes")
    ap.add_argument("--semilla", type=int, default=2026)
    ap.add_argument("--lado", type=float, default=20.0, help="lado del area cuadrada en km")
    ap.add_argument("--salida", default="datos/clientes.csv")
    a = ap.parse_args()
    filas = generar(a.n, a.semilla, a.lado)
    guardar(filas, a.salida)
    print(f"Instancia generada: {a.n} clientes, demanda total = {sum(f[3] for f in filas)} -> {a.salida}")
