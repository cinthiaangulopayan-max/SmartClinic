import math
import time


def biseccion(f, a, b, tol=1e-7, max_iter=200):
    """Método de bisección con control de intervalo y residuo."""
    fa, fb = f(a), f(b)
    if abs(fa) < tol: return float(a), 0, []
    if abs(fb) < tol: return float(b), 0, []
    if not math.isfinite(fa) or not math.isfinite(fb) or fa * fb > 0:
        raise ValueError("El intervalo debe contener un cambio de signo finito.")
    historial = []
    for it in range(1, max_iter + 1):
        c = 0.5 * (a + b)
        fc = f(c)
        error = 0.5 * abs(b - a)
        historial.append({"iter": it, "a": a, "b": b, "x": c, "fx": fc, "error": error})
        if abs(fc) < tol or error < tol:
            return float(c), it, historial
        if fa * fc < 0:
            b, fb = c, fc
        else:
            a, fa = c, fc
    return float(0.5 * (a + b)), max_iter, historial


def newton_raphson(f, df, x0, tol=1e-8, max_iter=100):
    """Newton-Raphson con protección ante derivada pequeña y paso no finito."""
    x = float(x0); historial = []
    for it in range(1, max_iter + 1):
        fx, dfx = f(x), df(x)
        if not math.isfinite(fx) or not math.isfinite(dfx) or abs(dfx) < 1e-12:
            raise ArithmeticError("Newton-Raphson encontró una derivada o evaluación no válida.")
        x_new = x - fx / dfx
        if not math.isfinite(x_new):
            raise ArithmeticError("Newton-Raphson produjo un valor no finito.")
        error = abs(x_new - x); f_new = f(x_new)
        historial.append({"iter": it, "x": x_new, "fx": f_new, "dfx": dfx, "error": error})
        if error < tol and abs(f_new) < max(tol, 1e-10):
            return float(x_new), it, historial
        x = x_new
    return float(x), max_iter, historial


def probabilidad_espera_erlang_c(lam, puestos, mu):
    """Probabilidad de que una llegada espere en una cola M/M/s (Erlang C)."""
    s = int(puestos); lam=float(lam); mu=float(mu)
    if s < 1 or lam < 0 or mu <= 0:
        raise ValueError("Parámetros de cola no válidos.")
    a = lam / mu
    rho = lam / (s * mu)
    if rho >= 1.0:
        return 1.0
    suma = sum((a**n) / math.factorial(n) for n in range(s))
    termino_cola = (a**s) / (math.factorial(s) * (1.0 - rho))
    p0 = 1.0 / (suma + termino_cola)
    return termino_cola * p0


def espera_m_m_s_minutos(lam, puestos, mu):
    """Espera media en cola Wq en minutos para M/M/s estable, con Erlang C."""
    lam=float(lam); s=int(puestos); mu=float(mu)
    if lam == 0: return 0.0
    if s < 1 or mu <= 0 or lam >= s*mu:
        return float("inf")
    p_espera = probabilidad_espera_erlang_c(lam, s, mu)
    wq_h = p_espera / (s*mu - lam)
    return 60.0*wq_h


def crear_funcion_capacidad_critica(lambda_pico=18.0, puestos=3.0, w_max_min=20.0):
    """f(mu)=Wq(M/M/s)-Wmax usando la fórmula Erlang C completa."""
    estabilidad = float(lambda_pico) / float(puestos)
    def f(mu):
        if mu <= estabilidad: return float("inf")
        return espera_m_m_s_minutos(lambda_pico, puestos, mu) - float(w_max_min)
    def df(mu):
        h = 1e-5 * max(1.0, abs(float(mu)))
        return (f(mu+h)-f(mu-h))/(2*h)
    return f, df


def ejecutar_modulo_no_lineal(lambda_pico=18.0, puestos=3.0, w_max_min=20.0):
    """Estima mu crítica con Bisección y Newton-Raphson para una cola M/M/s."""
    f, df = crear_funcion_capacidad_critica(lambda_pico, puestos, w_max_min)
    mu_estable = float(lambda_pico)/float(puestos)
    a = mu_estable + 1e-4
    b = mu_estable + max(20.0, 2.0*mu_estable)
    x0 = mu_estable + 0.5
    t0=time.perf_counter(); root_b, it_b, hist_b = biseccion(f,a,b,tol=1e-8,max_iter=200); tb=(time.perf_counter()-t0)*1000
    t0=time.perf_counter(); root_n, it_n, hist_n = newton_raphson(f,df,x0,tol=1e-9,max_iter=100); tn=(time.perf_counter()-t0)*1000
    return {
        "lambda_pico":float(lambda_pico), "puestos":float(puestos), "w_max_min":float(w_max_min),
        "biseccion":{"raiz_mu":root_b,"capacidad_total":puestos*root_b,"iteraciones":it_b,"error_final":hist_b[-1]["error"] if hist_b else 0.0,"residuo":abs(f(root_b)),"tiempo_ms":tb,"historial":hist_b},
        "newton_raphson":{"raiz_mu":root_n,"capacidad_total":puestos*root_n,"iteraciones":it_n,"error_final":hist_n[-1]["error"] if hist_n else 0.0,"residuo":abs(f(root_n)),"tiempo_ms":tn,"historial":hist_n},
    }


if __name__ == "__main__":
    for lam in (8,12,18,20):
        r=ejecutar_modulo_no_lineal(lam,3,20)
        print(f"lambda={lam}: Bisección mu={r['biseccion']['raiz_mu']:.6f}; Newton mu={r['newton_raphson']['raiz_mu']:.6f}; Wq={espera_m_m_s_minutos(lam,3,r['newton_raphson']['raiz_mu']):.4f} min")
