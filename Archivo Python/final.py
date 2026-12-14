import heapq
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

# ==============================================================================
# 1. PARÁMETROS EDITABLES (MODIFICA AQUÍ TUS VARIABLES DE SIMULACIÓN)
# ==============================================================================
N_REPLICAS   = 30      # Cantidad de repeticiones por escenario
DURACION_MIN = 67.2    # Duración de cada simulación en minutos (67.2 min = 1.12 h)
SEMILLA      = 42      # Semilla para reproducibilidad de números aleatorios

# Configura cada escenario modificando:
#   - servidores       -> Número de cajas / servidores atendiendo en paralelo (1, 2, 3...)
#   - llegada_s        -> Tiempo medio entre llegadas de clientes (segundos, distr. Exponencial)
#   - servicio_media_s -> Tiempo promedio de atención por cliente (segundos, distr. Lognormal)
#   - servicio_std_s   -> Desviación estándar del tiempo de atención (segundos)
#   - prob_abandono    -> Probabilidad de que un cliente abandone al llegar (0.00 = 0%, 0.26 = 26%)

ESCENARIOS = {
    "1. Prado Actual":          {"servidores": 1, "llegada_s": 76.6, "servicio_media_s": 83.6, "servicio_std_s": 43.4, "prob_abandono": 0.26},
    "2. Prado Serv. Rápido":    {"servidores": 1, "llegada_s": 76.6, "servicio_media_s": 54.8, "servicio_std_s": 41.0, "prob_abandono": 0.26},
    "3. Prado 2 Servidores":    {"servidores": 2, "llegada_s": 76.6, "servicio_media_s": 83.6, "servicio_std_s": 43.4, "prob_abandono": 0.26},
    "4. Calacoto Actual":       {"servidores": 1, "llegada_s": 77.1, "servicio_media_s": 54.8, "servicio_std_s": 41.0, "prob_abandono": 0.00},
    "5. Calacoto Serv. Lento":  {"servidores": 1, "llegada_s": 77.1, "servicio_media_s": 83.6, "servicio_std_s": 43.4, "prob_abandono": 0.00},
    "6. Calacoto 2 Servidores": {"servidores": 2, "llegada_s": 77.1, "servicio_media_s": 54.8, "servicio_std_s": 41.0, "prob_abandono": 0.00},
}


# ==============================================================================
# 2. MOTOR DE SIMULACIÓN (EVENTOS DISCRETOS)
# ==============================================================================
def simular_replica(duracion_s, p, rng):
    # Parámetros internos de la distribución Lognormal
    sig2 = np.log(1.0 + (p["servicio_std_s"] ** 2) / (p["servicio_media_s"] ** 2))
    sig = np.sqrt(sig2)
    mu = np.log(p["servicio_media_s"]) - 0.5 * sig2

    eventos = [(0.0, "LLEGADA", 1)]
    t_actual = t_prev = 0.0
    ocupados, next_id = 0, 2
    fila, en_servicio = [], {}

    area_ocupacion = 0.0
    atendidos = abandonos = 0
    esperas_s, servicios_s, totales_s = [], [], []

    while eventos:
        t_ev, tipo, cid = heapq.heappop(eventos)
        t_corte = min(t_ev, duracion_s)
        area_ocupacion += ocupados * (t_corte - t_prev)
        t_prev = t_actual = t_corte

        if t_ev > duracion_s:
            break

        if tipo == "LLEGADA":
            dt = rng.exponential(scale=p["llegada_s"])
            if t_actual + dt <= duracion_s:
                heapq.heappush(eventos, (t_actual + dt, "LLEGADA", next_id))
                next_id += 1

            if p["prob_abandono"] > 0 and rng.random() < p["prob_abandono"]:
                abandonos += 1
            elif ocupados < p["servidores"]:
                ocupados += 1
                atendidos += 1
                dur = rng.lognormal(mean=mu, sigma=sig)
                en_servicio[cid] = (t_actual, 0.0, dur)
                heapq.heappush(eventos, (t_actual + dur, "SALIDA", cid))
            else:
                fila.append((cid, t_actual))

        elif tipo == "SALIDA":
            t_lleg, esp, dur = en_servicio.pop(cid)
            esperas_s.append(esp)
            servicios_s.append(dur)
            totales_s.append(esp + dur)
            ocupados -= 1

            if fila:
                next_cid, t_lleg_next = fila.pop(0)
                ocupados += 1
                atendidos += 1
                esp_next = t_actual - t_lleg_next
                dur_next = rng.lognormal(mean=mu, sigma=sig)
                en_servicio[next_cid] = (t_lleg_next, esp_next, dur_next)
                heapq.heappush(eventos, (t_actual + dur_next, "SALIDA", next_cid))

    return {
        "atendidos": atendidos,
        "abandonos": abandonos,
        "espera_min": (np.mean(esperas_s) / 60.0) if esperas_s else 0.0,
        "servicio_min": (np.mean(servicios_s) / 60.0) if servicios_s else 0.0,
        "sistema_min": (np.mean(totales_s) / 60.0) if totales_s else 0.0,
        "ocupacion_pct": (area_ocupacion / (p["servidores"] * duracion_s)) * 100.0,
    }


# ==============================================================================
# 3. EJECUCIÓN, TABLA DE RESULTADOS Y GRÁFICOS
# ==============================================================================
def ejecutar():
    rng = np.random.default_rng(SEMILLA)
    duracion_s = DURACION_MIN * 60.0
    t_crit = stats.t.ppf(0.975, df=N_REPLICAS - 1)
    resumen = []

    for nombre, params in ESCENARIOS.items():
        reps = [simular_replica(duracion_s, params, rng) for _ in range(N_REPLICAS)]
        df_r = pd.DataFrame(reps)

        esp_m = df_r["espera_min"].mean()
        esp_err = t_crit * df_r["espera_min"].std(ddof=1) / np.sqrt(N_REPLICAS)
        oc_m = df_r["ocupacion_pct"].mean()
        oc_err = t_crit * df_r["ocupacion_pct"].std(ddof=1) / np.sqrt(N_REPLICAS)

        resumen.append({
            "Escenario": nombre,
            "Servidores": params["servidores"],
            "Atendidos": round(df_r["atendidos"].mean(), 2),
            "Abandonos": round(df_r["abandonos"].mean(), 2),
            "Espera_Fila(min)": round(esp_m, 2),
            "IC95_Espera": f"[{max(0, esp_m - esp_err):.2f}, {esp_m + esp_err:.2f}]",
            "Servicio(min)": round(df_r["servicio_min"].mean(), 2),
            "Total_Sistema(min)": round(df_r["sistema_min"].mean(), 2),
            "Ocupacion(%)": round(oc_m, 1),
            "IC95_Ocupacion": f"[{oc_m - oc_err:.1f}%, {oc_m + oc_err:.1f}%]",
            "_esp_err": esp_err,
            "_oc_err": oc_err,
        })

    df_res = pd.DataFrame(resumen)
    cols_mostrar = [c for c in df_res.columns if not c.startswith("_")]
    print("\n=== RESULTADOS DE LA SIMULACIÓN (PROMEDIO DE 30 RÉPLICAS) ===")
    print(df_res[cols_mostrar].to_string(index=False))
    df_res[cols_mostrar].to_excel("resultados_simulacion.xlsx", index=False)

    # --- Generación de gráficos ---
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9))
    fig.suptitle(f"Resultados de Simulación de Colas ({N_REPLICAS} réplicas × {DURACION_MIN} min)",
                 fontsize=13, fontweight="bold")

    etiquetas = [e.split(". ", 1)[1].replace(" ", "\n", 1) for e in df_res["Escenario"]]
    x = np.arange(len(etiquetas))
    colores = ["#2b5c8f", "#4a89dc", "#37bc9b", "#d9534f", "#f0ad4e", "#5bc0de"]

    # 1. Espera en fila
    ax = axes[0, 0]
    b = ax.bar(x, df_res["Espera_Fila(min)"], yerr=df_res["_esp_err"], capsize=4, color=colores, edgecolor="black", alpha=0.9)
    ax.set_title("Tiempo Promedio de Espera en Fila", fontweight="bold")
    ax.set_ylabel("Minutos")
    ax.set_xticks(x); ax.set_xticklabels(etiquetas, fontsize=8.5)
    ax.set_ylim(0, (df_res["Espera_Fila(min)"] + df_res["_esp_err"]).max() * 1.18)
    ax.grid(axis="y", alpha=0.3)
    for bar, err in zip(b, df_res["_esp_err"]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + err + 0.15, f"{bar.get_height():.2f}",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # 2. Ocupación de servidores
    ax = axes[0, 1]
    b = ax.bar(x, df_res["Ocupacion(%)"], yerr=df_res["_oc_err"], capsize=4, color=colores, edgecolor="black", alpha=0.9)
    ax.axhline(85, color="red", linestyle="--", linewidth=1.2, label="Umbral congestión (85%)")
    ax.set_title("Ocupación Promedio de Servidores", fontweight="bold")
    ax.set_ylabel("Porcentaje (%)")
    ax.set_xticks(x); ax.set_xticklabels(etiquetas, fontsize=8.5)
    ax.set_ylim(0, 122)
    ax.grid(axis="y", alpha=0.3); ax.legend(loc="upper right", fontsize=8.5)
    for bar, err in zip(b, df_res["_oc_err"]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + err + 1.8, f"{bar.get_height():.1f}%",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # 3. Clientes atendidos vs abandonos
    ax = axes[1, 0]
    ax.bar(x, df_res["Atendidos"], color="#2e8b57", edgecolor="black", label="Atendidos")
    ax.bar(x, df_res["Abandonos"], bottom=df_res["Atendidos"], color="#d9534f", edgecolor="black", label="Abandonos")
    ax.set_title("Flujo de Clientes (Atendidos vs. Abandonos)", fontweight="bold")
    ax.set_ylabel("Cantidad de Clientes")
    ax.set_xticks(x); ax.set_xticklabels(etiquetas, fontsize=8.5)
    ax.set_ylim(0, (df_res["Atendidos"] + df_res["Abandonos"]).max() * 1.26)
    ax.grid(axis="y", alpha=0.3); ax.legend(loc="upper right", ncol=2, fontsize=8.5)
    for i in range(len(x)):
        tot = df_res["Atendidos"].iloc[i] + df_res["Abandonos"].iloc[i]
        ax.text(x[i], tot + 0.9, f"{df_res['Atendidos'].iloc[i]:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # 4. Tiempo total en el sistema
    ax = axes[1, 1]
    b = ax.bar(x, df_res["Total_Sistema(min)"], color=colores, edgecolor="black", alpha=0.9)
    ax.set_title("Tiempo Total en el Sistema (Fila + Atención)", fontweight="bold")
    ax.set_ylabel("Minutos")
    ax.set_xticks(x); ax.set_xticklabels(etiquetas, fontsize=8.5)
    ax.set_ylim(0, df_res["Total_Sistema(min)"].max() * 1.18)
    ax.grid(axis="y", alpha=0.3)
    for bar in b:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.14, f"{bar.get_height():.2f}",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig("graficos_simulacion.png", dpi=300)
    plt.close()


if __name__ == "__main__":
    ejecutar()