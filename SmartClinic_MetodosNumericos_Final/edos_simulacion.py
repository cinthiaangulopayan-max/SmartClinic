import numpy as np
import random
import math


def resolver_euler(f_edo, t_span, p0, h=0.25):
    """
    Método de Euler explícito para dP/dt = f_edo(t, P).
    Retorna: t_vals, p_vals
    """
    t0, tf = float(t_span[0]), float(t_span[1])
    n_pasos = max(1, int(round((tf - t0) / h)))
    h_real = (tf - t0) / n_pasos

    t_vals = np.zeros(n_pasos + 1)
    p_vals = np.zeros(n_pasos + 1)
    t_vals[0] = t0
    p_vals[0] = max(0.0, float(p0))

    for i in range(n_pasos):
        t_i = t_vals[i]
        p_i = p_vals[i]
        eps_t = min(1e-10, h_real * 1e-8)
        p_sig = p_i + h_real * f_edo(t_i + eps_t, p_i)
        # Evita filas negativas si no hay pacientes acumulados
        p_vals[i + 1] = max(0.0, p_sig)
        t_vals[i + 1] = t_i + h_real

    return t_vals, p_vals


def resolver_rk4(f_edo, t_span, p0, h=0.25):
    """
    Método de Runge-Kutta de 4.º orden (RK4) para dP/dt = f_edo(t, P).
    Retorna: t_vals, p_vals
    """
    t0, tf = float(t_span[0]), float(t_span[1])
    n_pasos = max(1, int(round((tf - t0) / h)))
    h_real = (tf - t0) / n_pasos

    t_vals = np.zeros(n_pasos + 1)
    p_vals = np.zeros(n_pasos + 1)
    t_vals[0] = t0
    p_vals[0] = max(0.0, float(p0))

    for i in range(n_pasos):
        t_i = t_vals[i]
        p_i = p_vals[i]

        eps_t = min(1e-10, h_real * 1e-8)
        # k1 usa el lado derecho del intervalo y k4 el lado izquierdo. Esto
        # evita mezclar dos tasas horarias cuando un paso termina en una frontera.
        k1 = f_edo(t_i + eps_t, p_i)
        k2 = f_edo(t_i + 0.5 * h_real, max(0.0, p_i + 0.5 * h_real * k1))
        k3 = f_edo(t_i + 0.5 * h_real, max(0.0, p_i + 0.5 * h_real * k2))
        k4 = f_edo(t_i + h_real - eps_t, max(0.0, p_i + h_real * k3))

        # Si la cola se vacía dentro del paso y la demanda no supera la
        # capacidad, se trata el evento P=0 de manera explícita.
        if k1 < 0.0 and p_i + h_real * k1 <= 0.0 and f_edo(t_i + eps_t, 0.0) == 0.0:
            p_sig = 0.0
        else:
            p_sig = p_i + (h_real / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        p_vals[i + 1] = max(0.0, p_sig)
        t_vals[i + 1] = t_i + h_real

    return t_vals, p_vals


def construir_edo_fila(lambda_func, capacidad_total):
    """
    Construye dP/dt para la fila de pacientes:
    - Si P(t) == 0 y lambda(t) <= capacidad_total, la fila no se vuelve negativa (dP/dt = 0).
    - En caso contrario, dP/dt = lambda(t) - capacidad_total.
    """
    def dP_dt(t, p):
        tasa_llegada = max(0.0, float(lambda_func(t)))
        if p <= 1e-9 and tasa_llegada <= capacidad_total:
            return 0.0
        return tasa_llegada - capacidad_total

    return dP_dt


def estimar_tiempo_espera_minutos(p_vals, lambda_vals, mu_total):
    """
    Estima el tiempo promedio de espera W(t) en minutos.
    Si hay fila, combina espera por acumulación frente a capacidad y Ley de Little operativa.
    """
    p_arr = np.maximum(0.0, np.array(p_vals, dtype=float))
    l_arr = np.maximum(0.5, np.array(lambda_vals, dtype=float))
    cap = max(0.1, float(mu_total))

    # Aproximación de Little para la espera en cola: Wq = Lq / lambda.
    # P(t) se interpreta como número medio en fila y lambda como tasa media
    # de llegada. Si lambda=0, el tiempo de espera de nuevas llegadas no se define.
    w_min = np.full_like(p_arr, np.nan, dtype=float)
    validos = l_arr > 0.0
    w_min[validos] = 60.0 * p_arr[validos] / l_arr[validos]
    return w_min


def simular_monte_carlo_prioridades(
    tasas_promedio,
    capacidad=15,
    n_sim=100,
    p0=0,
    prop_prioritarios=0.20,
    seed=42,
):
    """
    Simula N_sim jornadas agregadas por hora con llegadas Poisson y capacidad limitada.
    Se atiende al cierre de cada franja, primero la fila prioritaria y luego la regular.
    """
    rng = random.Random(seed)
    horas = len(tasas_promedio)
    matriz_total = np.zeros((n_sim, horas))
    matriz_prio = np.zeros((n_sim, horas))
    matriz_reg = np.zeros((n_sim, horas))

    def poisson_knuth(lam):
        """Generador Poisson por el algoritmo multiplicativo de Knuth."""
        lam = max(0.0, float(lam))
        if lam == 0.0:
            return 0
        limite = math.exp(-lam)
        producto = 1.0
        k = 0
        while producto > limite:
            k += 1
            producto *= rng.random()
        return k - 1

    def binomial_bernoulli(n, prob):
        """Muestreo Binomial como suma de ensayos Bernoulli independientes."""
        return sum(1 for _ in range(int(n)) if rng.random() < float(prob))

    p0_prio = int(round(p0 * prop_prioritarios))
    p0_reg = max(0, int(p0) - p0_prio)

    for sim in range(n_sim):
        fila_prio = p0_prio
        fila_reg = p0_reg

        for h_idx, l_t in enumerate(tasas_promedio):
            llegadas = poisson_knuth(max(0.0, float(l_t)))
            lleg_prio = binomial_bernoulli(llegadas, prop_prioritarios)
            lleg_reg = llegadas - lleg_prio

            fila_prio += lleg_prio
            fila_reg += lleg_reg

            # Atención no apropiativa: primero prioritarios, luego regulares
            atendidos_prio = min(capacidad, fila_prio)
            fila_prio -= atendidos_prio

            cupo_restante = capacidad - atendidos_prio
            atendidos_reg = min(cupo_restante, fila_reg)
            fila_reg -= atendidos_reg

            matriz_prio[sim, h_idx] = fila_prio
            matriz_reg[sim, h_idx] = fila_reg
            matriz_total[sim, h_idx] = fila_prio + fila_reg

    media_total = np.mean(matriz_total, axis=0)
    std_total = np.std(matriz_total, axis=0)
    err_est = 1.96 * (std_total / np.sqrt(n_sim))
    ic_inf = np.maximum(0.0, media_total - err_est)
    ic_sup = media_total + err_est

    return {
        "horas": np.arange(1, horas + 1),
        "media_total": media_total,
        "ic_inferior": ic_inf,
        "ic_superior": ic_sup,
        "media_prioritarios": np.mean(matriz_prio, axis=0),
        "media_regulares": np.mean(matriz_reg, axis=0),
    }


def ejecutar_modulo_edos(lambda_func, capacidad_total=15.0, t_span=(0.0, 8.0), p0=0.0, h=0.25):
    """Compara Euler y RK4 para la evolución de la fila. La referencia es RK4 fino."""
    edo = construir_edo_fila(lambda_func, capacidad_total)

    t_euler, p_euler = resolver_euler(edo, t_span, p0, h=h)
    t_rk4, p_rk4 = resolver_rk4(edo, t_span, p0, h=h)
    t_ref, p_ref = resolver_rk4(edo, t_span, p0, h=0.01)

    # Interpolar p_ref en los tiempos de p_rk4 para medir error frente a referencia fina
    p_ref_interp = np.interp(t_rk4, t_ref, p_ref)
    error_euler_vs_ref = float(np.max(np.abs(p_euler - p_ref_interp)))
    error_rk4_vs_ref = float(np.max(np.abs(p_rk4 - p_ref_interp)))

    w_rk4_min = estimar_tiempo_espera_minutos(p_rk4, lambda_func(t_rk4), capacidad_total)

    return {
        "t": t_rk4,
        "p_euler": p_euler,
        "p_rk4": p_rk4,
        "p_ref_fina": p_ref_interp,
        "w_rk4_min": w_rk4_min,
        "error_max_euler": error_euler_vs_ref,
        "error_max_rk4": error_rk4_vs_ref,
        "p_final_euler": float(p_euler[-1]),
        "p_final_rk4": float(p_rk4[-1]),
        "w_max_min": float(np.max(w_rk4_min)),
    }


if __name__ == "__main__":
    # Prueba rápida con lambda(t) escalonada o cuadrática
    lambda_prueba = lambda t: np.where(t <= 2, 8.0, np.where(t <= 4, 12.0, np.where(t <= 6, 18.0, 10.0)))
    res = ejecutar_modulo_edos(lambda_prueba, capacidad_total=15.0, t_span=(1.0, 8.0), p0=0.0, h=0.25)

    print("=" * 75)
    print("   SMART CLINIC: MÓDULO DE EDOs (EULER vs. RK4) Y TIEMPO DE ESPERA")
    print("=" * 75)
    print(f"Fila final (Euler, h=0.25) : {res['p_final_euler']:.4f} pacientes | Err máx: {res['error_max_euler']:.4f}")
    print(f"Fila final (RK4,   h=0.25) : {res['p_final_rk4']:.4f} pacientes | Err máx: {res['error_max_rk4']:.2e}")
    print(f"Tiempo máximo estimado W(t): {res['w_max_min']:.2f} minutos")
    print("=" * 75)