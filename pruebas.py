"""
Pruebas automaticas del proyecto (unittest). Ejecutar:  python pruebas.py
Verifican la correccion de Split, de los operadores y de las lineas base.
"""
import itertools
import json
import math
import random
import unittest

import cvrp_ga as g
import generador_datos as gen


def instancia_pequena(n=8, semilla=5, Q=40):
    filas = gen.generar(n=n, semilla=semilla, dem_min=5, dem_max=20)
    xs = [f[1] for f in filas]; ys = [f[2] for f in filas]; dem = [f[3] for f in filas]
    d = [[math.hypot(xs[i] - xs[j], ys[i] - ys[j]) for j in range(n + 1)] for i in range(n + 1)]
    return dict(n=n, x=xs, y=ys, dem=dem, d=d, Q=Q)


def mejor_particion_bruta(perm, inst):
    """Prueba todas las formas de cortar la permutacion en rutas consecutivas factibles."""
    n, mejor = len(perm), float("inf")
    for cortes in itertools.product([0, 1], repeat=n - 1):
        rutas, actual = [], [perm[0]]
        for c, corte in zip(perm[1:], cortes):
            if corte:
                rutas.append(actual); actual = [c]
            else:
                actual.append(c)
        rutas.append(actual)
        if all(sum(inst["dem"][c] for c in r) <= inst["Q"] for r in rutas):
            mejor = min(mejor, g.costo_total(rutas, inst["d"]))
    return mejor


class PruebasSplit(unittest.TestCase):
    def test_split_es_optimo_contra_fuerza_bruta(self):
        inst = instancia_pequena()
        rng = random.Random(1)
        for _ in range(20):
            p = list(range(1, inst["n"] + 1)); rng.shuffle(p)
            costo, rutas = g.split(p, inst)
            self.assertAlmostEqual(costo, mejor_particion_bruta(p, inst), places=9)
            self.assertAlmostEqual(costo, g.costo_total(rutas, inst["d"]), places=9)

    def test_rutas_factibles_y_completas(self):
        inst = instancia_pequena()
        p = list(range(1, inst["n"] + 1)); random.Random(2).shuffle(p)
        _, rutas = g.split(p, inst)
        self.assertEqual(sorted(c for r in rutas for c in r), list(range(1, inst["n"] + 1)))
        for r in rutas:
            self.assertLessEqual(sum(inst["dem"][c] for c in r), inst["Q"])


class PruebasOperadores(unittest.TestCase):
    def test_cruce_ox_produce_permutaciones_validas(self):
        rng = random.Random(3)
        for _ in range(200):
            p1 = list(range(1, 21)); p2 = list(range(1, 21)); rng.shuffle(p1); rng.shuffle(p2)
            h = g.cruce_ox(p1, p2, rng)
            self.assertEqual(sorted(h), list(range(1, 21)))

    def test_mutacion_conserva_permutacion(self):
        rng = random.Random(4)
        for _ in range(200):
            p = list(range(1, 21)); rng.shuffle(p)
            self.assertEqual(sorted(g.mutar(p, 1.0, rng)), list(range(1, 21)))

    def test_dos_opt_no_empeora(self):
        inst = instancia_pequena()
        ruta = [3, 1, 5, 2, 4]
        self.assertLessEqual(g.costo_ruta(g.dos_opt(ruta, inst["d"]), inst["d"]), g.costo_ruta(ruta, inst["d"]) + 1e-9)


class PruebasLineasBaseYConfig(unittest.TestCase):
    def test_heuristicas_son_factibles(self):
        inst = instancia_pequena(n=20, Q=60)
        for f in (g.vecino_mas_cercano, g.clarke_wright):
            costo, rutas = f(inst)
            self.assertEqual(sorted(c for r in rutas for c in r), list(range(1, 21)))
            for r in rutas:
                self.assertLessEqual(sum(inst["dem"][c] for c in r), inst["Q"])
            self.assertAlmostEqual(costo, g.costo_total(rutas, inst["d"]), places=9)

    def test_ga_es_reproducible_con_la_misma_semilla(self):
        inst = instancia_pequena(n=15, Q=50)
        cfg = json.load(open("config.json", encoding="utf-8")); cfg.update(tam_poblacion=20, generaciones=15)
        a = g.ejecutar_ga(cfg, inst)["costo"]; b = g.ejecutar_ga(cfg, inst)["costo"]
        self.assertEqual(a, b)

    def test_validacion_de_config(self):
        cfg = json.load(open("config.json", encoding="utf-8"))
        g.validar_config(cfg)
        malo = dict(cfg, prob_cruce=1.5)
        with self.assertRaises(ValueError):
            g.validar_config(malo)
        sin = dict(cfg); del sin["semilla"]
        with self.assertRaises(ValueError):
            g.validar_config(sin)

    def test_archivo_inexistente(self):
        with self.assertRaises(FileNotFoundError):
            g.cargar_instancia("no_existe.csv", 100)

    def test_mejor_solucion_experimentos_es_factible(self):
        inst = g.cargar_instancia("datos/clientes.csv", 100)
        r = json.load(open("resultados/resultados.json", encoding="utf-8"))["mejor_global"]
        self.assertEqual(sorted(c for ru in r["rutas"] for c in ru), list(range(1, inst["n"] + 1)))
        for ru in r["rutas"]:
            self.assertLessEqual(sum(inst["dem"][c] for c in ru), 100)
        self.assertAlmostEqual(g.costo_total(r["rutas"], inst["d"]), r["costo"], places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
