"""
Experimentos del 3er parcial: 6 configuraciones x 20 semillas + lineas base.
Genera resultados/resultados.json y las graficas del informe.
Los resultados de cada configuracion se guardan en resultados/cache_*.json; si el archivo
existe, no se vuelve a calcular (borra la carpeta resultados/ para repetir todo).
Uso: python experimentos.py [n_semillas]      (por defecto 20; la corrida completa tarda unos 7 minutos)
"""
import copy
import json
import os
import statistics as st
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cvrp_ga import (cargar_instancia, ejecutar_ga, busqueda_aleatoria, vecino_mas_cercano,
                     clarke_wright, graficar_rutas, validar_config)

N_SEMILLAS = int(sys.argv[1]) if len(sys.argv) > 1 else 20     # python experimentos.py 5  -> version rapida
SEMILLAS = list(range(1, N_SEMILLAS + 1))
BASE = json.load(open("config.json", encoding="utf-8"))
CONFIGS = {
    "C1": dict(tam_poblacion=30,  prob_cruce=0.8, prob_mutacion=0.05, busqueda_local=False),
    "C2": dict(tam_poblacion=100, prob_cruce=0.8, prob_mutacion=0.05, busqueda_local=False),
    "C3": dict(tam_poblacion=100, prob_cruce=0.9, prob_mutacion=0.20, busqueda_local=False),
    "C4": dict(tam_poblacion=200, prob_cruce=0.9, prob_mutacion=0.20, busqueda_local=False),
    "C5": dict(tam_poblacion=100, prob_cruce=0.9, prob_mutacion=0.20, busqueda_local=True),
    "C6": dict(tam_poblacion=100, prob_cruce=0.9, prob_mutacion=0.20, busqueda_local=False, generaciones=1000),
}
GMAX = max(c.get("generaciones", BASE["generaciones"]) for c in CONFIGS.values())
LIMITE_S = float(os.environ.get("LIMITE_S", "1e9"))   # opcional: corta y reanuda si el entorno limita el tiempo
T0 = time.time()
os.makedirs("resultados", exist_ok=True)
inst = cargar_instancia(BASE["archivo_datos"], BASE["capacidad"])


def correr(nombre, c):
    """Ejecuta (o carga de cache) las 20 corridas del AG y la busqueda aleatoria equivalente."""
    ruta = f"resultados/cache_{nombre}_{N_SEMILLAS}.json"
    if os.path.isfile(ruta):
        return json.load(open(ruta, encoding="utf-8"))
    runs = []
    for s in SEMILLAS:
        cfg = copy.deepcopy(BASE); cfg.update(c); cfg["semilla"] = s
        validar_config(cfg)
        runs.append(ejecutar_ga(cfg, inst))
    pad = lambda h: h + [h[-1]] * (GMAX - len(h))
    costos = [r["costo"] for r in runs]
    i_b = costos.index(min(costos))
    pres = int(round(st.mean(r["evals"] for r in runs)))
    alea = [busqueda_aleatoria(inst, pres, s) for s in SEMILLAS]
    res = dict(costos=costos, gen_estab=[r["gen_estab"] for r in runs], tiempo=[r["tiempo"] for r in runs],
               evals=[r["evals"] for r in runs], rutas=[len(r["rutas"]) for r in runs],
               curva=[st.mean(pad(r["hist"])[g] for r in runs) for g in range(GMAX)],
               div=[st.mean(pad(r["div"])[g] for r in runs) for g in range(GMAX)],
               mejor_rutas=runs[i_b]["rutas"], presupuesto=pres,
               alea_mejor=[a[0] for a in alea], alea_perm_prom=[a[1] for a in alea])
    json.dump(res, open(ruta, "w", encoding="utf-8"))
    return res


if __name__ == "__main__":
    c_nn, r_nn = vecino_mas_cercano(inst)
    c_cw, r_cw = clarke_wright(inst)
    datos = {}
    for nombre, c in CONFIGS.items():
        if time.time() - T0 > LIMITE_S and not os.path.isfile(f"resultados/cache_{nombre}_{N_SEMILLAS}.json"):
            print(f"Tiempo agotado antes de {nombre}. Vuelve a ejecutar: python experimentos.py")
            sys.exit(0)
        datos[nombre] = correr(nombre, c)
        print("listo", nombre, round(time.time() - T0, 1), "s")

    out = dict(n=inst["n"], demanda_total=sum(inst["dem"]), capacidad=inst["Q"], nn=c_nn, cw=c_cw,
               rutas_cw=len(r_cw), rutas_nn=len(r_nn), cfg={}, aleatoria={}, finales={})
    mejor_global = (1e18, None, None)
    for n_, c in CONFIGS.items():
        d = datos[n_]; costos = d["costos"]; out["finales"][n_] = costos
        if min(costos) < mejor_global[0]:
            mejor_global = (min(costos), d["mejor_rutas"], n_)
        out["cfg"][n_] = dict(**{k: v for k, v in c.items() if k != "generaciones"},
            generaciones=c.get("generaciones", BASE["generaciones"]), prom=st.mean(costos), std=st.stdev(costos), mejor=min(costos), peor=max(costos), mediana=st.median(costos),
            gen_estab=st.mean(d["gen_estab"]), tiempo_s=st.mean(d["tiempo"]), evals=st.mean(d["evals"]),
            rutas=st.mean(d["rutas"]), mejora_vs_cw_pct=100 * (c_cw - st.mean(costos)) / c_cw,
            mejor_vs_cw_pct=100 * (c_cw - min(costos)) / c_cw,
            corridas_mejor_que_cw=sum(1 for x in costos if x < c_cw - 1e-9),
            mejora_vs_nn_pct=100 * (c_nn - st.mean(costos)) / c_nn)
        out["aleatoria"][n_] = dict(presupuesto=d["presupuesto"], prom=st.mean(d["alea_mejor"]), std=st.stdev(d["alea_mejor"]),
                                    mejor=min(d["alea_mejor"]), perm_prom=st.mean(d["alea_perm_prom"]))
    out["mejor_global"] = dict(costo=mejor_global[0], config=mejor_global[2], rutas=mejor_global[1])
    try:
        from scipy.stats import mannwhitneyu
        f = out["finales"]
        out["mw"] = {"C1>C3": float(mannwhitneyu(f["C1"], f["C3"], alternative="greater").pvalue),
                     "C2>C3": float(mannwhitneyu(f["C2"], f["C3"], alternative="greater").pvalue),
                     "C3>C5": float(mannwhitneyu(f["C3"], f["C5"], alternative="greater").pvalue),
                     "C3>C4": float(mannwhitneyu(f["C3"], f["C4"], alternative="greater").pvalue),
                     "C3>C6": float(mannwhitneyu(f["C3"], f["C6"], alternative="greater").pvalue)}
    except Exception as e:  # scipy es opcional
        out["mw_error"] = str(e)
    json.dump(out, open("resultados/resultados.json", "w", encoding="utf-8"), indent=1)

    # ---- graficas
    plt.figure(figsize=(7.5, 4.2))
    for k in CONFIGS:
        plt.plot(datos[k]["curva"], lw=2, label=k)
    plt.axhline(c_cw, color="k", ls=":", label="Clarke y Wright")
    plt.xlabel("Generación"); plt.ylabel(f"Mejor distancia (km), promedio de {N_SEMILLAS} corridas")
    plt.title("Convergencia por configuración"); plt.xscale("log"); plt.ylim(160, 260)
    plt.grid(alpha=.3); plt.legend(ncol=2, fontsize=8); plt.tight_layout(); plt.savefig("resultados/conv_configs.png", dpi=150); plt.close()

    plt.figure(figsize=(7.5, 4.2))
    for k in CONFIGS:
        plt.plot(datos[k]["div"], lw=2, label=k)
    plt.xlabel("Generación"); plt.ylabel("Proporción de individuos distintos"); plt.title("Diversidad de la población")
    plt.xscale("log"); plt.grid(alpha=.3); plt.legend(ncol=2, fontsize=8); plt.tight_layout(); plt.savefig("resultados/diversidad.png", dpi=150); plt.close()

    plt.figure(figsize=(7.5, 4.4))
    plt.boxplot([out["finales"][k] for k in CONFIGS], showmeans=True)
    plt.xticks(range(1, len(CONFIGS) + 1), list(CONFIGS))
    plt.axhline(c_cw, color="tab:green", ls="--", label=f"Clarke y Wright ({c_cw:.1f} km)")
    plt.axhline(c_nn, color="tab:red", ls="--", label=f"Vecino más cercano ({c_nn:.1f} km)")
    plt.ylim(160, 240)
    plt.ylabel("Distancia total (km)"); plt.title(f"Distribución de resultados ({N_SEMILLAS} corridas) vs. líneas base")
    plt.grid(alpha=.3); plt.legend(fontsize=8); plt.tight_layout(); plt.savefig("resultados/boxplot_comparacion.png", dpi=150); plt.close()

    graficar_rutas(inst, mejor_global[1], "resultados/mejor_ruta.png", f"Mejor solución encontrada ({mejor_global[2]}): {mejor_global[0]:.2f} km")
    graficar_rutas(inst, r_cw, "resultados/ruta_clarke_wright.png", f"Clarke y Wright: {c_cw:.2f} km")
    plt.figure(figsize=(5.6, 5.2))
    plt.scatter(inst["x"][1:], inst["y"][1:], s=[v * 6 for v in inst["dem"][1:]], c="tab:blue", alpha=.6, label="Clientes (tamaño = demanda)")
    plt.scatter([inst["x"][0]], [inst["y"][0]], marker="s", s=120, c="k", label="Depósito")
    plt.xlabel("x (km)"); plt.ylabel("y (km)"); plt.title("Instancia generada (40 clientes)"); plt.grid(alpha=.3); plt.legend(fontsize=8)
    plt.tight_layout(); plt.savefig("resultados/instancia.png", dpi=150); plt.close()
    print("CW", round(c_cw, 2), "NN", round(c_nn, 2), "mejor global", round(mejor_global[0], 2), mejor_global[2])
