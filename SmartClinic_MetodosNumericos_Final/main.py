import numpy as np

from metodos_lineales import ejecutar_modulo_lineal
from metodos_no_lineales import ejecutar_modulo_no_lineal
from ajuste_integracion import ejecutar_modulo_ajuste_integracion
from edos_simulacion import ejecutar_modulo_edos, simular_monte_carlo_prioridades
from validacion_graficas import exportar_tablas_csv, generar_graficas_reporte


ESCENARIOS = {
    "1": {
        "nombre": "Bajo",
        "horas": [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5],
        "tasas": [5.0, 6.0, 7.0, 8.0, 8.0, 7.0, 6.0, 5.0],
        "puestos": 3,
        "mu_por_puesto": 5.0,
    },
    "2": {
        "nombre": "Variable",
        "horas": [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5],
        "tasas": [8.0, 8.0, 12.0, 12.0, 18.0, 18.0, 10.0, 10.0],
        "puestos": 3,
        "mu_por_puesto": 5.0,
    },
    "3": {
        "nombre": "Alto",
        "horas": [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5],
        "tasas": [16.0, 17.0, 18.0, 19.0, 20.0, 19.0, 18.0, 17.0],
        "puestos": 3,
        "mu_por_puesto": 5.0,
    },
}


def correr_flujo_completo(clave_escenario="2", generar_archivos=True):
    esc = ESCENARIOS.get(clave_escenario, ESCENARIOS["2"])
    capacidad_total = esc["puestos"] * esc["mu_por_puesto"]
    lambda_pico = max(esc["tasas"])

    print("\n" + "=" * 80)
    print(f"   SMART CLINIC — EJECUCIÓN INTEGRADA | ESCENARIO: {esc['nombre'].upper()}")
    print("=" * 80)

    # 1. Sistemas lineales
    d_lin = ejecutar_modulo_lineal()
    print("\n[1] SISTEMAS LINEALES (Directos e Iterativos)")
    for metodo, info in d_lin["resultados"].items():
        sol_txt = np.array2string(info["solucion"], precision=3, suppress_small=True)
        it_txt = str(info["iteraciones"]) if info["iteraciones"] is not None else "Directo"
        print(f"    - {metodo:<16}: x = {sol_txt} | Iter: {it_txt:<7} | Err: {info['error_abs']:.2e}")

    # 2. Ecuaciones no lineales
    d_nl = ejecutar_modulo_no_lineal(lambda_pico=lambda_pico, puestos=esc["puestos"], w_max_min=20.0)
    print("\n[2] ECUACIONES NO LINEALES (Capacidad crítica para W_max = 20 min)")
    for clave, etiq in [("biseccion", "Bisección"), ("newton_raphson", "Newton-Raphson")]:
        info = d_nl[clave]
        print(
            f"    - {etiq:<16}: μ* = {info['raiz_mu']:.4f} pac/h/func "
            f"(Cap. {info['capacidad_total']:.2f} pac/h) | Iter: {info['iteraciones']} | Err: {info['error_final']:.2e}"
        )

    # 3. Ajuste e integración
    d_aj = ejecutar_modulo_ajuste_integracion(horas=esc["horas"], tasas=esc["tasas"], grado=2, n_sub=80)
    print("\n[3] MÍNIMOS CUADRADOS E INTEGRACIÓN NUMÉRICA")
    print(f"    - Ajuste cuadrático λ(t): R² = {d_aj['r2']:.4f}, RMSE = {d_aj['rmse']:.4f} pac/h")
    print(
        f"    - Pacientes estimados (8h): Trapecio = {d_aj['trapecio']:.2f} | "
        f"Simpson 1/3 = {d_aj['simpson_13']:.2f} | Ref. discreta = {d_aj['acumulado_datos_ref']:.2f}"
    )

    # 4. EDOs y Monte Carlo
    d_ed = ejecutar_modulo_edos(
        d_aj["lambda_func_piecewise"],
        capacidad_total=capacidad_total,
        t_span=(0.0, 8.0),
        p0=0.0,
        h=0.25,
    )
    d_mc = simular_monte_carlo_prioridades(
        tasas_promedio=esc["tasas"],
        capacidad=int(capacidad_total),
        n_sim=5000,
        p0=0,
        prop_prioritarios=0.20,
        seed=42,
    )
    print("\n[4] EDOs (EULER vs. RK4) Y SIMULACIÓN MONTE CARLO")
    print(f"    - Fila máxima Euler: {float(np.max(d_ed['p_euler'])):.2f} pac | Fila final: {d_ed['p_final_euler']:.2f} | Err ref.: {d_ed['error_max_euler']:.4f}")
    print(f"    - Fila máxima RK4  : {float(np.max(d_ed['p_rk4'])):.2f} pac | Fila final: {d_ed['p_final_rk4']:.2f} | Err ref.: {d_ed['error_max_rk4']:.2e}")
    print(f"    - Espera máxima aprox. W=P/lambda (Little): {d_ed['w_max_min']:.2f} min")
    print(f"    - Fila promedio Monte Carlo (5.000 jornadas), hora 8: {d_mc['media_total'][-1]:.2f} pac")

    if generar_archivos:
        csvs = exportar_tablas_csv(d_lin, d_nl, d_aj, etiqueta_escenario=esc["nombre"])
        imgs = generar_graficas_reporte(d_lin, d_aj, d_ed, d_mc, etiqueta_escenario=esc["nombre"])
        print("\n[5] ARCHIVOS GENERADOS EN 'salidas_smart_clinic/'")
        for k, v in {**csvs, **imgs}.items():
            print(f"    - {k}: {v}")

    print("=" * 80 + "\n")


def mostrar_menu():
    print("=== SMART CLINIC — MENÚ PRINCIPAL (CORTE 3 / ENTREGA FINAL) ===")
    print("1. Ejecutar simulación completa — Escenario BAJO")
    print("2. Ejecutar simulación completa — Escenario VARIABLE (SIMULADO)")
    print("3. Ejecutar simulación completa — Escenario ALTO (Sobrecarga)")
    print("4. Probar solo Sistemas Lineales")
    print("5. Probar solo Ecuaciones No Lineales")
    print("6. Probar solo Ajuste e Integración")
    print("7. Abrir interfaz gráfica (ventana de resumen y gráficas)")
    print("8. Ejecutar pruebas de validación y convergencia")
    print("9. Salir")


def menu_principal():
    while True:
        mostrar_menu()
        opcion = input("Selecciona una opción: ").strip()

        if opcion in ("1", "2", "3"):
            correr_flujo_completo(opcion, generar_archivos=True)
        elif opcion == "4":
            d = ejecutar_modulo_lineal()
            for m, info in d["resultados"].items():
                print(m, "->", np.round(info["solucion"], 4), "| Err:", f"{info['error_abs']:.2e}")
            print()
        elif opcion == "5":
            d = ejecutar_modulo_no_lineal()
            print("Bisección mu*:", d["biseccion"]["raiz_mu"], "| Iter:", d["biseccion"]["iteraciones"])
            print("Newton mu*   :", d["newton_raphson"]["raiz_mu"], "| Iter:", d["newton_raphson"]["iteraciones"])
            print()
        elif opcion == "6":
            d = ejecutar_modulo_ajuste_integracion()
            print("R²:", round(d["r2"], 4), "| Trapecio:", round(d["trapecio"], 2), "| Simpson:", round(d["simpson_13"], 2))
            print()
        elif opcion == "7":
            from ventana_smart_clinic import abrir_ventana
            abrir_ventana()
        elif opcion == "8":
            from pruebas_validacion import imprimir_reporte_validacion
            imprimir_reporte_validacion()
        elif opcion == "9":
            print("Muchas gracias por hacer las pruebas")
            break
        else:
            print("Opción no válida. Intenta de nuevo.\n")


if __name__ == "__main__":
    menu_principal()