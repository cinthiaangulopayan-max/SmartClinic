import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def asegurar_carpeta_salida(carpeta="salidas_smart_clinic"):
    os.makedirs(carpeta, exist_ok=True)
    return carpeta


def exportar_tablas_csv(datos_lineales, datos_no_lineales, datos_ajuste, carpeta="salidas_smart_clinic", etiqueta_escenario=None):
    """Exporta tablas CSV; separa los resultados dependientes de escenario."""
    carpeta = asegurar_carpeta_salida(carpeta)
    sufijo = f"_{str(etiqueta_escenario).lower()}" if etiqueta_escenario else ""

    # 1. Tabla comparativa de métodos lineales
    filas_lin = []
    for metodo, info in datos_lineales["resultados"].items():
        sol = info["solucion"]
        filas_lin.append({
            "metodo": metodo,
            "x1_recepcion": round(float(sol[0]), 6),
            "x2_triage": round(float(sol[1]), 6),
            "x3_consulta": round(float(sol[2]), 6),
            "iteraciones": info["iteraciones"] if info["iteraciones"] is not None else "Directo",
            "error_absoluto": f"{info['error_abs']:.2e}",
            "error_relativo": f"{info['error_rel']:.2e}",
            "tiempo_ms": round(float(info["tiempo_ms"]), 4),
        })
    df_lin = pd.DataFrame(filas_lin)
    ruta_lin = os.path.join(carpeta, "tabla_metodos_lineales.csv")
    df_lin.to_csv(ruta_lin, index=False)

    # 2. Tabla comparativa de métodos no lineales
    filas_nl = []
    for clave, etiqueta in [("biseccion", "Bisección"), ("newton_raphson", "Newton-Raphson")]:
        d = datos_no_lineales[clave]
        filas_nl.append({
            "metodo": etiqueta,
            "mu_critica_pac_h_func": round(float(d["raiz_mu"]), 6),
            "capacidad_total_pac_h": round(float(d["capacidad_total"]), 4),
            "iteraciones": d["iteraciones"],
            "error_cambio_iteracion": f"{d['error_final']:.2e}",
            "residuo_funcion": f"{d.get('residuo', float('nan')):.2e}",
            "tiempo_ms": round(float(d["tiempo_ms"]), 4),
        })
    df_nl = pd.DataFrame(filas_nl)
    ruta_nl = os.path.join(carpeta, f"tabla_metodos_no_lineales{sufijo}.csv")
    df_nl.to_csv(ruta_nl, index=False)

    # 3. Resumen de ajuste e integración
    df_int = pd.DataFrame([{
        "r2_ajuste": round(float(datos_ajuste["r2"]), 6),
        "rmse_pac_h": round(float(datos_ajuste["rmse"]), 6),
        "total_trapecio": round(float(datos_ajuste["trapecio"]), 4),
        "total_simpson_13": round(float(datos_ajuste["simpson_13"]), 4),
        "suma_franjas_8h": round(float(datos_ajuste["acumulado_datos_ref"]), 4),
        "diferencia_trap_simp": f"{datos_ajuste['diferencia_trap_simp']:.2e}",
    }])
    ruta_int = os.path.join(carpeta, f"tabla_ajuste_integracion{sufijo}.csv")
    df_int.to_csv(ruta_int, index=False)

    return {
        "lineales_csv": ruta_lin,
        "no_lineales_csv": ruta_nl,
        "integracion_csv": ruta_int,
    }


def generar_graficas_reporte(
    datos_lineales,
    datos_ajuste,
    datos_edos,
    datos_mc,
    etiqueta_escenario="Variable",
    carpeta="salidas_smart_clinic",
):
    """Genera y guarda las gráficas principales del proyecto."""
    carpeta = asegurar_carpeta_salida(carpeta)
    rutas_graficas = {}

    # 1. Convergencia de métodos iterativos (Jacobi vs Gauss-Seidel)
    hist_jac = datos_lineales["resultados"]["Jacobi"].get("historial_error", [])
    hist_gs = datos_lineales["resultados"]["Gauss-Seidel"].get("historial_error", [])
    if hist_jac or hist_gs:
        plt.figure(figsize=(8, 5))
        if hist_jac:
            plt.semilogy(range(1, len(hist_jac) + 1), hist_jac, marker="o", label="Jacobi")
        if hist_gs:
            plt.semilogy(range(1, len(hist_gs) + 1), hist_gs, marker="s", label="Gauss-Seidel")
        plt.title("Convergencia de Métodos Iterativos (Error vs. Iteración)")
        plt.xlabel("Iteración")
        plt.ylabel("Error absoluto (escala log)")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend()
        ruta = os.path.join(carpeta, "01_convergencia_iterativos.png")
        plt.tight_layout()
        plt.savefig(ruta, dpi=150)
        plt.close()
        rutas_graficas["convergencia_iterativos"] = ruta

    # 2. Ajuste de lambda(t) por mínimos cuadrados
    horas = datos_ajuste["horas"]
    tasas = datos_ajuste["tasas_observadas"]
    t_fino = np.linspace(float(np.min(horas)), float(np.max(horas)), 200)
    y_ajus = datos_ajuste["lambda_func"](t_fino)

    plt.figure(figsize=(8, 5))
    plt.scatter(horas, tasas, zorder=5, label="Tasa media observada (punto medio de franja)")
    bordes = np.arange(len(tasas) + 1, dtype=float)
    plt.stairs(tasas, bordes, label="Tasa horaria usada en el flujo")
    plt.plot(t_fino, y_ajus, linewidth=2, label=f"Ajuste cuadrático (R²={datos_ajuste['r2']:.3f})")
    plt.fill_between(t_fino, 0, y_ajus, color="navy", alpha=0.12, label=f"Área ≈ {datos_ajuste['simpson_13']:.1f} pac (Simpson)")
    plt.title(f"Demanda λ(t) e Integración Acumulada — Escenario {etiqueta_escenario}")
    plt.xlabel("Hora de la jornada")
    plt.ylabel("Tasa de llegada λ(t) [pac/h]")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    ruta = os.path.join(carpeta, f"02_ajuste_lambda_{etiqueta_escenario.lower()}.png")
    plt.tight_layout()
    plt.savefig(ruta, dpi=150)
    plt.close()
    rutas_graficas["ajuste_lambda"] = ruta

    # 3. EDOs: Euler vs RK4
    plt.figure(figsize=(8, 5))
    plt.plot(datos_edos["t"], datos_edos["p_euler"], linestyle="--", marker="x", label="Euler explícito")
    plt.plot(datos_edos["t"], datos_edos["p_rk4"], linewidth=2, marker="o", label="RK4")
    plt.title(f"Evolución de Pacientes en Espera P(t): Euler vs. RK4 ({etiqueta_escenario})")
    plt.xlabel("Tiempo (horas)")
    plt.ylabel("Pacientes en espera P(t)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    ruta = os.path.join(carpeta, f"03_edos_euler_rk4_{etiqueta_escenario.lower()}.png")
    plt.tight_layout()
    plt.savefig(ruta, dpi=150)
    plt.close()
    rutas_graficas["edos_comparacion"] = ruta

    # 4. Monte Carlo con IC 95% y prioridades
    h_mc = datos_mc["horas"]
    plt.figure(figsize=(8, 5))
    plt.plot(h_mc, datos_mc["media_total"], marker="o", linewidth=2, label="Media total en fila")
    plt.fill_between(
        h_mc,
        datos_mc["ic_inferior"],
        datos_mc["ic_superior"],
        alpha=0.22,
        label="IC 95% fila total",
    )
    plt.plot(h_mc, datos_mc["media_prioritarios"], linestyle="--", marker="^", label="Media prioritarios (20%)")
    plt.plot(h_mc, datos_mc["media_regulares"], linestyle=":", marker="s", label="Media regulares (80%)")
    plt.title(f"Monte Carlo con prioridades (5.000 jornadas) — Escenario {etiqueta_escenario}")
    plt.xlabel("Hora de la jornada")
    plt.ylabel("Pacientes en espera")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    ruta = os.path.join(carpeta, f"04_monte_carlo_{etiqueta_escenario.lower()}.png")
    plt.tight_layout()
    plt.savefig(ruta, dpi=150)
    plt.close()
    rutas_graficas["monte_carlo"] = ruta

    return rutas_graficas