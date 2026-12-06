"""Pruebas reproducibles de validación y convergencia de SmartClinic.

NumPy se utiliza para métricas, referencias y análisis; los algoritmos evaluados
(Gauss, Jacobi, Gauss-Seidel, Bisección, Newton, trapecio, Simpson, Euler y RK4)
son implementaciones del proyecto.
"""
import math
import numpy as np

from metodos_lineales import ejecutar_modulo_lineal, jacobi, gauss_seidel
from metodos_no_lineales import ejecutar_modulo_no_lineal, espera_m_m_s_minutos
from ajuste_integracion import regla_trapecio_compuesta, regla_simpson_13_compuesta, ejecutar_modulo_ajuste_integracion
from edos_simulacion import resolver_euler, resolver_rk4, simular_monte_carlo_prioridades
from main import ESCENARIOS


def validacion_lineales():
    base = ejecutar_modulo_lineal()
    A, b, xref = base["A"], base["b"], base["referencia"]
    salida=[]
    D = np.diag(np.diag(A))
    L = np.tril(A, -1)
    U = np.triu(A, 1)
    B_j = -np.linalg.solve(D, L + U)
    B_gs = -np.linalg.solve(D + L, U)
    radios = (float(np.max(np.abs(np.linalg.eigvals(B_j)))),
              float(np.max(np.abs(np.linalg.eigvals(B_gs)))))
    for tol in (1e-4,1e-6,1e-8,1e-10):
        for nombre, fn in (("Jacobi",jacobi),("Gauss-Seidel",gauss_seidel)):
            x,it,_=fn(A,b,tol=tol,max_iter=1000)
            ea=float(np.linalg.norm(x-xref))
            er=ea/float(np.linalg.norm(xref))
            resid=float(np.linalg.norm(A@x-b))
            salida.append((tol,nombre,it,ea,er,resid))
    return base,salida,radios


def validacion_no_lineal():
    salida=[]
    for clave,esc in ESCENARIOS.items():
        lam=max(esc["tasas"])
        r=ejecutar_modulo_no_lineal(lam,esc["puestos"],20.0)
        for nombre in ("biseccion","newton_raphson"):
            d=r[nombre]
            salida.append((esc["nombre"],nombre,d["raiz_mu"],d["capacidad_total"],
                           d["iteraciones"],d["residuo"],
                           espera_m_m_s_minutos(lam,esc["puestos"],d["raiz_mu"])))
    return salida


def validacion_ajuste():
    filas=[]
    for clave,esc in ESCENARIOS.items():
        t=np.asarray(esc["horas"],dtype=float)
        y=np.asarray(esc["tasas"],dtype=float)
        ajuste=ejecutar_modulo_ajuste_integracion(esc["horas"],esc["tasas"],grado=2)
        centro=float(np.mean(t)); escala=float(np.max(np.abs(t-centro))) or 1.0
        z=(t-centro)/escala
        X=np.vstack([z**k for k in range(3)]).T
        coef_ref=np.linalg.lstsq(X,y,rcond=None)[0]
        pred_ref=X@coef_ref
        pred_prop=np.asarray(ajuste["lambda_func"](t),dtype=float)
        max_diff=float(np.max(np.abs(pred_prop-pred_ref)))
        filas.append((esc["nombre"],ajuste["r2"],ajuste["rmse"],max_diff))
    return filas


def validacion_integracion():
    exact=8.0/3.0
    filas=[]
    f=lambda x:x*x
    for n in (4,8,16,32):
        trap,_,_=regla_trapecio_compuesta(f,0.0,2.0,n)
        simp,_,_=regla_simpson_13_compuesta(f,0.0,2.0,n)
        filas.append((n,trap,abs(trap-exact),simp,abs(simp-exact)))
    return exact,filas


def validacion_edo():
    # Caso de solución conocida: y'=-2y, y(0)=1, y(1)=exp(-2).
    f=lambda t,y:-2.0*y
    exact=math.exp(-2.0)
    filas=[]
    for h in (0.2,0.1,0.05,0.025):
        te,ye=resolver_euler(f,(0.0,1.0),1.0,h=h)
        tr,yr=resolver_rk4(f,(0.0,1.0),1.0,h=h)
        ee=abs(float(ye[-1])-exact)
        er=abs(float(yr[-1])-exact)
        filas.append((h,float(ye[-1]),ee,float(yr[-1]),er))
    return exact,filas


def sensibilidad_monte_carlo():
    tasas=ESCENARIOS["2"]["tasas"]
    filas=[]
    for n in (100,200,1000,5000):
        r=simular_monte_carlo_prioridades(tasas,capacidad=15,n_sim=n,p0=0,
                                          prop_prioritarios=0.20,seed=42)
        idx=5 # sexta franja: pico acumulado
        ancho=float(r["ic_superior"][idx]-r["ic_inferior"][idx])
        filas.append((n,float(r["media_total"][idx]),ancho,
                      float(r["media_total"][-1])))
    return filas


def imprimir_reporte_validacion():
    print("\n=== PRUEBAS DE VALIDACIÓN SMARTCLINIC ===")
    lineal,lin,radios=validacion_lineales()
    print("\n[1] SISTEMAS LINEALES: comparación contra NumPy (solo referencia)")
    print("Solución de referencia:",np.round(lineal["referencia"],9))
    print(f"Matriz estrictamente diagonalmente dominante: {lineal['diagonalmente_dominante']}")
    print(f"Radio espectral Jacobi={radios[0]:.6f}; Gauss-Seidel={radios[1]:.6f} (ambos < 1: convergen)")
    print("Tolerancia | Método | Iteraciones | Error absoluto | Error relativo | Residuo")
    for row in lin:
        tol,nombre,it,ea,er,res=row
        print(f"{tol:.0e} | {nombre} | {it} | {ea:.3e} | {er:.3e} | {res:.3e}")

    print("\n[2] ECUACIONES NO LINEALES: residuo y espera calculada con Erlang C")
    print("Escenario | Método | mu por puesto | Capacidad | Iter. | Residuo | Wq (min)")
    for row in validacion_no_lineal():
        esc,nombre,mu,cap,it,res,w=row
        print(f"{esc} | {nombre} | {mu:.8f} | {cap:.4f} | {it} | {res:.2e} | {w:.6f}")

    print("\n[3] MÍNIMOS CUADRADOS: comparación con numpy.linalg.lstsq (solo referencia)")
    print("Escenario | R² | RMSE | Diferencia máxima en predicciones")
    for esc,r2,rmse,diff in validacion_ajuste():
        print(f"{esc} | {r2:.6f} | {rmse:.6f} | {diff:.3e}")

    exact,integ=validacion_integracion()
    print("\n[4] INTEGRACIÓN: integral exacta de x^2 en [0,2] =",f"{exact:.12f}")
    print("n | Trapecio | Error T | Simpson 1/3 | Error S")
    for n,t,et,s,es in integ:
        print(f"{n} | {t:.12f} | {et:.3e} | {s:.12f} | {es:.3e}")

    exact,edos=validacion_edo()
    print("\n[5] EDO: y'=-2y, y(0)=1; valor exacto en t=1 =",f"{exact:.12f}")
    print("h | Euler | Error Euler | RK4 | Error RK4")
    for h,e,ee,r,er in edos:
        print(f"{h:.3f} | {e:.12f} | {ee:.3e} | {r:.12f} | {er:.3e}")
    print("Al reducir h a la mitad, Euler debe reducir el error aproximadamente por 2 y RK4 por 16 en este caso suave.")

    print("\n[6] MONTE CARLO: sensibilidad al número de jornadas simuladas")
    print("Corridas | Fila media hora 6 | Ancho IC aprox. 95% | Fila media hora 8")
    for n,m,w,last in sensibilidad_monte_carlo():
        print(f"{n} | {m:.4f} | {w:.4f} | {last:.4f}")
    print("\nNota: IC aproximado para la media de la fila; las medias no tienen que variar monótonamente.")


if __name__ == "__main__":
    imprimir_reporte_validacion()
