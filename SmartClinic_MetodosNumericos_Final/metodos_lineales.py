import time
import numpy as np


def es_diagonalmente_dominante(A):
    """Verifica si una matriz es estrictamente diagonalmente dominante por filas."""
    A = np.array(A, dtype=float)
    n = A.shape[0]
    for i in range(n):
        diag = abs(A[i, i])
        suma_fila = sum(abs(A[i, j]) for j in range(n) if j != i)
        if diag <= suma_fila:
            return False
    return True


def eliminacion_gauss(A, b):
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    n = len(b)

    for i in range(n):
        max_row = i + np.argmax(np.abs(A[i:, i]))
        if abs(A[max_row, i]) < 1e-12:
            raise ValueError("La matriz es singular o casi singular.")
        if max_row != i:
            A[[i, max_row]] = A[[max_row, i]]
            b[[i, max_row]] = b[[max_row, i]]

        for j in range(i + 1, n):
            factor = A[j, i] / A[i, i]
            A[j, i:] -= factor * A[i, i:]
            b[j] -= factor * b[i]

    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - np.dot(A[i, i + 1:], x[i + 1:])) / A[i, i]
    return x


def gauss_jordan(A, b):
    """Resuelve Ax = b llevando la matriz aumentada a su forma escalonada reducida."""
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float).reshape(-1, 1)
    n = len(b)
    M = np.hstack([A, b])

    for i in range(n):
        max_row = i + np.argmax(np.abs(M[i:, i]))
        if abs(M[max_row, i]) < 1e-12:
            raise ValueError("La matriz es singular o casi singular.")
        if max_row != i:
            M[[i, max_row]] = M[[max_row, i]]

        M[i] = M[i] / M[i, i]
        for j in range(n):
            if j != i:
                M[j] -= M[j, i] * M[i]

    return M[:, -1]


def factorizacion_lu(A, b):
    """Factorización LU (Doolittle) con verificación de pivotes."""
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    n = len(b)
    L = np.zeros((n, n))
    U = np.zeros((n, n))

    for i in range(n):
        L[i, i] = 1.0
        for j in range(i, n):
            U[i, j] = A[i, j] - sum(L[i, k] * U[k, j] for k in range(i))
        if abs(U[i, i]) < 1e-12:
            raise ValueError(f"Pivote nulo en U[{i},{i}]. Se requiere pivoteo para LU.")
        for j in range(i + 1, n):
            L[j, i] = (A[j, i] - sum(L[j, k] * U[k, i] for k in range(i))) / U[i, i]

    y = np.zeros(n)
    for i in range(n):
        y[i] = b[i] - sum(L[i, k] * y[k] for k in range(i))

    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - sum(U[i, k] * x[k] for k in range(i + 1, n))) / U[i, i]
    return x, L, U


def jacobi(A, b, x0=None, tol=1e-8, max_iter=500):
    """Método iterativo de Jacobi. Retorna solución, iteraciones e historial de errores."""
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    n = len(b)
    x = np.zeros(n) if x0 is None else np.array(x0, dtype=float)
    historial_error = []

    for it in range(1, max_iter + 1):
        x_nuevo = np.zeros(n)
        for i in range(n):
            if abs(A[i, i]) < 1e-12:
                raise ValueError(f"Elemento diagonal nulo en fila {i}.")
            suma = sum(A[i, j] * x[j] for j in range(n) if j != i)
            x_nuevo[i] = (b[i] - suma) / A[i, i]

        error = np.linalg.norm(x_nuevo - x, ord=np.inf)
        historial_error.append(error)
        x = x_nuevo

        if error < tol:
            return x, it, historial_error

    return x, max_iter, historial_error


def gauss_seidel(A, b, x0=None, tol=1e-8, max_iter=500):
    """Método iterativo de Gauss-Seidel. Retorna solución, iteraciones e historial de errores."""
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    n = len(b)
    x = np.zeros(n) if x0 is None else np.array(x0, dtype=float)
    historial_error = []

    for it in range(1, max_iter + 1):
        x_anterior = x.copy()
        for i in range(n):
            if abs(A[i, i]) < 1e-12:
                raise ValueError(f"Elemento diagonal nulo en fila {i}.")
            suma_antes = sum(A[i, j] * x[j] for j in range(i))
            suma_despues = sum(A[i, j] * x_anterior[j] for j in range(i + 1, n))
            x[i] = (b[i] - suma_antes - suma_despues) / A[i, i]

        error = np.linalg.norm(x - x_anterior, ord=np.inf)
        historial_error.append(error)

        if error < tol:
            return x, it, historial_error

    return x, max_iter, historial_error


def ejecutar_modulo_lineal(A=None, b=None):
    """Ejecuta todos los métodos lineales y devuelve un diccionario con resultados y métricas."""
    if A is None or b is None:
        # Sistema de balance de flujo entre Recepción (x1), Triage (x2) y Consulta (x3)
        # Sistema documentado en el avance del proyecto para los flujos de
        # Recepción, Triage y Consulta Médica.
        A = [
            [2.0, 1.0, -1.0],
            [1.0, 3.0,  1.0],
            [1.0, 1.0,  3.0]
        ]
        b = [15.0, 18.0, 15.0]

    sol_ref = np.linalg.solve(A, b)
    dominante = es_diagonalmente_dominante(A)

    resultados = {}

    t0 = time.perf_counter()
    sol_gauss = eliminacion_gauss(A, b)
    resultados["Gauss"] = {
        "solucion": sol_gauss,
        "error_abs": float(np.linalg.norm(sol_gauss - sol_ref)),
        "error_rel": float(np.linalg.norm(sol_gauss - sol_ref) / np.linalg.norm(sol_ref)),
        "iteraciones": None,
        "tiempo_ms": (time.perf_counter() - t0) * 1000,
    }

    t0 = time.perf_counter()
    sol_gj = gauss_jordan(A, b)
    resultados["Gauss-Jordan"] = {
        "solucion": sol_gj,
        "error_abs": float(np.linalg.norm(sol_gj - sol_ref)),
        "error_rel": float(np.linalg.norm(sol_gj - sol_ref) / np.linalg.norm(sol_ref)),
        "iteraciones": None,
        "tiempo_ms": (time.perf_counter() - t0) * 1000,
    }

    t0 = time.perf_counter()
    sol_lu, _, _ = factorizacion_lu(A, b)
    resultados["Factorización LU"] = {
        "solucion": sol_lu,
        "error_abs": float(np.linalg.norm(sol_lu - sol_ref)),
        "error_rel": float(np.linalg.norm(sol_lu - sol_ref) / np.linalg.norm(sol_ref)),
        "iteraciones": None,
        "tiempo_ms": (time.perf_counter() - t0) * 1000,
    }

    t0 = time.perf_counter()
    sol_jac, it_jac, hist_jac = jacobi(A, b)
    resultados["Jacobi"] = {
        "solucion": sol_jac,
        "error_abs": float(np.linalg.norm(sol_jac - sol_ref)),
        "error_rel": float(np.linalg.norm(sol_jac - sol_ref) / np.linalg.norm(sol_ref)),
        "iteraciones": it_jac,
        "historial_error": hist_jac,
        "tiempo_ms": (time.perf_counter() - t0) * 1000,
    }

    t0 = time.perf_counter()
    sol_gs, it_gs, hist_gs = gauss_seidel(A, b)
    resultados["Gauss-Seidel"] = {
        "solucion": sol_gs,
        "error_abs": float(np.linalg.norm(sol_gs - sol_ref)),
        "error_rel": float(np.linalg.norm(sol_gs - sol_ref) / np.linalg.norm(sol_ref)),
        "iteraciones": it_gs,
        "historial_error": hist_gs,
        "tiempo_ms": (time.perf_counter() - t0) * 1000,
    }

    return {
        "A": np.array(A, dtype=float),
        "b": np.array(b, dtype=float),
        "referencia": sol_ref,
        "diagonalmente_dominante": dominante,
        "resultados": resultados,
    }


if __name__ == "__main__":
    data = ejecutar_modulo_lineal()
    print("=" * 78)
    print("   SMART CLINIC: MÓDULO DE SISTEMAS LINEALES (DIRECTOS E ITERATIVOS)")
    print("=" * 78)
    print(f"¿Matriz estrictamente diagonalmente dominante?: {'Sí' if data['diagonalmente_dominante'] else 'No'}")
    print("-" * 78)
    print(f"{'Método':<18} | {'Solución [x1, x2, x3]':<28} | {'Iter.':<6} | {'Error Abs.':<10}")
    print("-" * 78)
    for nombre, info in data["resultados"].items():
        sol_str = np.array2string(info["solucion"], precision=4, suppress_small=True)
        it_str = str(info["iteraciones"]) if info["iteraciones"] is not None else "Directo"
        print(f"{nombre:<18} | {sol_str:<28} | {it_str:<6} | {info['error_abs']:.2e}")
    print("=" * 78)