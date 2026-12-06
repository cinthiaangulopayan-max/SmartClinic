import numpy as np

from metodos_lineales import eliminacion_gauss


def ajuste_minimos_cuadrados(t_datos, y_datos, grado=2):
    """Ajuste polinómico por ecuaciones normales resueltas con Gauss propio.

    Se centra y escala el eje temporal para mejorar el condicionamiento.
    Los coeficientes se devuelven en la base original [1, t, t^2, ...].
    """
    t = np.asarray(t_datos, dtype=float)
    y = np.asarray(y_datos, dtype=float)
    if t.ndim != 1 or y.ndim != 1 or len(t) != len(y) or len(t) <= grado:
        raise ValueError("Datos insuficientes o dimensiones incompatibles.")
    if grado < 1:
        raise ValueError("El grado debe ser al menos 1.")

    centro = float(np.mean(t))
    escala = float(np.max(np.abs(t - centro))) or 1.0
    z = (t - centro) / escala
    X = np.vstack([z**k for k in range(grado + 1)]).T
    XtX = X.T @ X
    Xty = X.T @ y
    coef_z = eliminacion_gauss(XtX, Xty)

    # Conversión de la base escalada a la base monomial original.
    if grado == 2:
        c0, c1, c2 = [float(v) for v in coef_z]
        a2 = c2 / (escala**2)
        a1 = c1 / escala - 2.0 * centro * c2 / (escala**2)
        a0 = c0 - centro * c1 / escala + (centro**2) * c2 / (escala**2)
        coef = np.array([a0, a1, a2], dtype=float)
        def poly_func(x_val):
            x_arr = np.asarray(x_val, dtype=float)
            return a0 + a1 * x_arr + a2 * x_arr**2
    else:
        # La aplicación usa grado 2; se conserva una expresión general evaluada
        # en la variable escalada para otros grados.
        coef = coef_z.copy()
        def poly_func(x_val):
            x_arr = (np.asarray(x_val, dtype=float) - centro) / escala
            return sum(coef[k] * x_arr**k for k in range(len(coef)))

    y_pred = np.asarray(poly_func(t), dtype=float)
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    rmse = float(np.sqrt(np.mean((y - y_pred) ** 2)))
    return coef, poly_func, float(r2), rmse


def regla_trapecio_compuesta(f, a, b, n=100):
    """Regla compuesta del trapecio con n subintervalos."""
    if n < 1:
        raise ValueError("n debe ser al menos 1.")
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = np.asarray([f(xi) for xi in x], dtype=float)
    integral = (h / 2.0) * (y[0] + 2.0 * np.sum(y[1:-1]) + y[-1])
    return float(integral), x, y


def regla_simpson_13_compuesta(f, a, b, n=100):
    """Regla compuesta de Simpson 1/3; fuerza n par."""
    if n < 2:
        n = 2
    if n % 2:
        n += 1
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = np.asarray([f(xi) for xi in x], dtype=float)
    integral = (h / 3.0) * (y[0] + 4.0 * np.sum(y[1:-1:2]) + 2.0 * np.sum(y[2:-2:2]) + y[-1])
    return float(integral), x, y


def construir_lambda_lineal_por_franjas(horas_medias, tasas, inicio=0.0, fin=8.0):
    """Tasa por tramos constantes: cada tasa representa una franja de una hora."""
    tasas_arr = np.asarray(tasas, dtype=float)
    n = len(tasas_arr)
    if n < 1 or not np.all(np.isfinite(tasas_arr)):
        raise ValueError("Se requieren tasas horarias finitas.")
    duracion = (float(fin) - float(inicio)) / n
    if duracion <= 0:
        raise ValueError("El intervalo temporal debe tener longitud positiva.")
    def funcion(t_val):
        valores = np.asarray(t_val, dtype=float)
        indices = np.floor((valores - float(inicio)) / duracion).astype(int)
        indices = np.clip(indices, 0, n - 1)
        resultado = tasas_arr[indices]
        return float(resultado) if np.ndim(resultado) == 0 else resultado
    return funcion


def ejecutar_modulo_ajuste_integracion(horas=None, tasas=None, grado=2, n_sub=80, intervalo=(0.0, 8.0)):
    """Ajusta tasas por mínimos cuadrados e integra la demanda en ocho franjas de 1 h."""
    if horas is None:
        horas = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5]
    if tasas is None:
        tasas = [8.0, 8.0, 12.0, 12.0, 18.0, 18.0, 10.0, 10.0]
    coef, lambda_ajustada, r2, rmse = ajuste_minimos_cuadrados(horas, tasas, grado=grado)
    a, b = map(float, intervalo)
    trap_val, _, _ = regla_trapecio_compuesta(lambda_ajustada, a, b, n=n_sub)
    simp_val, _, _ = regla_simpson_13_compuesta(lambda_ajustada, a, b, n=n_sub)
    # Para ocho franjas de una hora, la suma de las tasas medias es el total
    # esperado discreto de pacientes: sum(lambda_k * 1 h).
    ref_franjas = float(np.sum(tasas_arr := np.asarray(tasas, dtype=float)))
    lambda_piecewise = construir_lambda_lineal_por_franjas(horas, tasas, a, b)
    return {
        "horas": np.asarray(horas, dtype=float), "tasas_observadas": np.asarray(tasas, dtype=float),
        "coeficientes": coef, "lambda_func": lambda_ajustada,
        "lambda_func_piecewise": lambda_piecewise,
        "r2": r2, "rmse": rmse, "trapecio": trap_val,
        "simpson_13": simp_val, "acumulado_datos_ref": ref_franjas,
        "diferencia_trap_simp": abs(trap_val - simp_val),
        "intervalo_integracion": (a, b),
    }


if __name__ == "__main__":
    res = ejecutar_modulo_ajuste_integracion()
    print(f"R² = {res['r2']:.4f} | RMSE = {res['rmse']:.4f} pac/h")
    print(f"Pacientes estimados en 8 h: Trapecio = {res['trapecio']:.2f} | Simpson 1/3 = {res['simpson_13']:.2f} | Suma por franjas = {res['acumulado_datos_ref']:.2f}")
