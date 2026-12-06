# SmartClinic — Métodos Numéricos

Aplicación académica de escritorio en Python para estudiar un flujo simplificado de pacientes en una jornada de ocho horas.

## Requisitos

- Python 3.11 o superior.
- Dependencias: NumPy, Pandas, Matplotlib y Pillow.
- Tkinter (incluido en la mayoría de instalaciones de Python para Windows).

## Instalación y ejecución en Windows

Abra una terminal en la carpeta que contiene `main.py` y ejecute:

```bash
python -m pip install -r requirements.txt
python main.py
```

## Menú

1. Simulación integrada — escenario bajo.
2. Simulación integrada — escenario variable.
3. Simulación integrada — escenario alto.
4. Pruebas de sistemas lineales.
5. Pruebas de ecuaciones no lineales.
6. Pruebas de ajuste e integración.
7. Interfaz gráfica de escritorio.
8. Pruebas de validación y convergencia.
9. Salir.

Los CSV y PNG se guardan en `salidas_smart_clinic/`.

## Validación incluida

La opción 8 incluye:

- Jacobi y Gauss-Seidel frente a la solución de referencia calculada con NumPy; compara tolerancias, error absoluto, error relativo y residuo.
- Bisección y Newton-Raphson para la tasa crítica de servicio de una cola M/M/3 usando Erlang C; reporta residuo y espera resultante.
- Trapecio y Simpson 1/3 frente a la integral exacta de `x²` en `[0, 2]`.
- Euler y RK4 frente a la solución exacta de `y' = -2y`, `y(0)=1`.
- Sensibilidad de Monte Carlo al aumentar el número de jornadas simuladas. El muestreo Poisson se implementa con el algoritmo multiplicativo de Knuth y la clase prioritaria con ensayos Bernoulli, usando el generador estándar de Python.

## Alcance y límites

Todos los datos de llegada son escenarios sintéticos, no registros oficiales de Red Salud del Oriente. El modelo de capacidad M/M/3 supone llegadas Poisson, servicios exponenciales, servidores homogéneos y cola FIFO; el Monte Carlo incluye una regla prioritaria simplificada con 20% de llegadas prioritarias y atención agregada por hora. Las esperas calculadas con `W=P/lambda` son aproximaciones basadas en la Ley de Little, no mediciones individuales de pacientes.

La interfaz Tkinter debe probarse en el equipo Windows que se usará para la sustentación. La ejecución en este entorno validó los módulos de consola y pruebas numéricas, no la apariencia de la ventana en el computador de presentación.
