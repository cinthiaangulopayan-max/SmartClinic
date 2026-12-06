import os
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np

from main import ESCENARIOS
from metodos_lineales import ejecutar_modulo_lineal
from metodos_no_lineales import ejecutar_modulo_no_lineal
from ajuste_integracion import ejecutar_modulo_ajuste_integracion
from edos_simulacion import ejecutar_modulo_edos, simular_monte_carlo_prioridades
from validacion_graficas import exportar_tablas_csv, generar_graficas_reporte

try:
    from PIL import Image, ImageTk
    PIL_DISPONIBLE = True
except ImportError:
    PIL_DISPONIBLE = False


class VentanaSmartClinic:
    def __init__(self, root):
        self.root = root
        self.root.title("Smart Clinic — Simulación y Métodos Numéricos (Corte 3)")
        self.root.geometry("1120x720")
        self.root.minsize(960, 640)

        self.rutas_graficas = {}
        self.imagen_tk = None

        self._construir_interfaz()
        self.ejecutar_simulacion()

    def _construir_interfaz(self):
        # Barra superior de controles
        barra_sup = ttk.Frame(self.root, padding=10)
        barra_sup.pack(fill=tk.X)

        ttk.Label(barra_sup, text="Escenario:", font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT, padx=(0, 6))

        self.combo_escenario = ttk.Combobox(
            barra_sup,
            values=["1 - Bajo", "2 - Variable", "3 - Alto"],
            state="readonly",
            width=16,
        )
        self.combo_escenario.set("2 - Variable")
        self.combo_escenario.pack(side=tk.LEFT, padx=(0, 12))

        ttk.Label(barra_sup, text="W_max (min):").pack(side=tk.LEFT, padx=(0, 4))
        self.entry_wmax = ttk.Entry(barra_sup, width=6)
        self.entry_wmax.insert(0, "20")
        self.entry_wmax.pack(side=tk.LEFT, padx=(0, 12))

        btn_ejecutar = ttk.Button(barra_sup, text="Ejecutar Simulación", command=self.ejecutar_simulacion)
        btn_ejecutar.pack(side=tk.LEFT)

        self.lbl_estado = ttk.Label(barra_sup, text="Listo", foreground="#1b5e20")
        self.lbl_estado.pack(side=tk.RIGHT)

        # Panel principal dividido en izquierda (resumen) y derecha (visor de gráficas)
        panel_div = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        panel_div.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        # Izquierda: Resumen numérico
        marco_izq = ttk.LabelFrame(panel_div, text="Resultados por Módulo", padding=8)
        panel_div.add(marco_izq, weight=1)

        self.txt_resumen = tk.Text(
            marco_izq,
            wrap=tk.WORD,
            font=("Consolas", 9),
            bg="#111827",
            fg="#f9fafb",
            insertbackground="white",
        )
        scroll_txt = ttk.Scrollbar(marco_izq, orient=tk.VERTICAL, command=self.txt_resumen.yview)
        self.txt_resumen.configure(yscrollcommand=scroll_txt.set)
        scroll_txt.pack(side=tk.RIGHT, fill=tk.Y)
        self.txt_resumen.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Derecha: Selector y visor de gráficas
        marco_der = ttk.LabelFrame(panel_div, text="Gráficas Generadas", padding=8)
        panel_div.add(marco_der, weight=1)

        barra_graf = ttk.Frame(marco_der)
        barra_graf.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(barra_graf, text="Gráfica:").pack(side=tk.LEFT, padx=(0, 6))
        self.combo_grafica = ttk.Combobox(barra_graf, state="readonly", width=32)
        self.combo_grafica.pack(side=tk.LEFT)
        self.combo_grafica.bind("<<ComboboxSelected>>", lambda _e: self.mostrar_grafica_seleccionada())

        self.lbl_imagen = ttk.Label(marco_der, text="Aquí se mostrará la gráfica seleccionada", anchor=tk.CENTER)
        self.lbl_imagen.pack(fill=tk.BOTH, expand=True)

    def ejecutar_simulacion(self):
        try:
            w_max = float(self.entry_wmax.get().strip())
            if w_max <= 0:
                raise ValueError
        except ValueError:
            messagebox.showwarning("Valor inválido", "Ingresa un número mayor que 0 para W_max (minutos).")
            return

        clave = self.combo_escenario.get().split(" - ")[0].strip()
        esc = ESCENARIOS.get(clave, ESCENARIOS["2"])
        capacidad_total = esc["puestos"] * esc["mu_por_puesto"]
        lambda_pico = max(esc["tasas"])

        self.lbl_estado.config(text="Calculando...")
        self.root.update_idletasks()

        d_lin = ejecutar_modulo_lineal()
        d_nl = ejecutar_modulo_no_lineal(lambda_pico=lambda_pico, puestos=esc["puestos"], w_max_min=w_max)
        d_aj = ejecutar_modulo_ajuste_integracion(horas=esc["horas"], tasas=esc["tasas"], grado=2, n_sub=80)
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

        exportar_tablas_csv(d_lin, d_nl, d_aj, etiqueta_escenario=esc["nombre"])
        self.rutas_graficas = generar_graficas_reporte(
            d_lin, d_aj, d_ed, d_mc, etiqueta_escenario=esc["nombre"]
        )

        # Formatear resumen en el área de texto
        lineas = [
            f"ESCENARIO: {esc['nombre'].upper()} (Capacidad: {capacidad_total:.0f} pac/h)",
            "=" * 54,
            "[1] SISTEMAS LINEALES",
        ]
        for metodo, info in d_lin["resultados"].items():
            sol_str = np.array2string(info["solucion"], precision=2, suppress_small=True)
            it_str = str(info["iteraciones"]) if info["iteraciones"] is not None else "Directo"
            lineas.append(f"  - {metodo:<16} {sol_str} | It:{it_str:<7} | Err:{info['error_abs']:.1e}")

        lineas.append(f"\n[2] ECUACIONES NO LINEALES (W_max = {w_max:.0f} min)")
        for clave_nl, etiq in [("biseccion", "Bisección"), ("newton_raphson", "Newton-Raphson")]:
            info = d_nl[clave_nl]
            lineas.append(
                f"  - {etiq:<16} μ*={info['raiz_mu']:.4f} (Cap {info['capacidad_total']:.1f}) | It:{info['iteraciones']}"
            )

        lineas.extend([
            "\n[3] AJUSTE E INTEGRACIÓN",
            f"  - R² = {d_aj['r2']:.4f} | RMSE = {d_aj['rmse']:.3f} pac/h",
            f"  - Trapecio = {d_aj['trapecio']:.2f} | Simpson 1/3 = {d_aj['simpson_13']:.2f}",
            "\n[4] EDOs Y MONTE CARLO",
            f"  - Final Euler = {d_ed['p_final_euler']:.2f} (Err {d_ed['error_max_euler']:.3f})",
            f"  - Final RK4   = {d_ed['p_final_rk4']:.2f} (Err {d_ed['error_max_rk4']:.1e})",
            f"  - W máx aprox. (Little) = {np.nanmax(d_ed['w_rk4_min']):.2f} min",
            f"  - MC hora 8   = {d_mc['media_total'][-1]:.2f} pac en fila promedio",
        ])

        self.txt_resumen.delete("1.0", tk.END)
        self.txt_resumen.insert(tk.END, "\n".join(lineas))

        etiquetas = list(self.rutas_graficas.keys())
        self.combo_grafica["values"] = etiquetas
        if etiquetas:
            self.combo_grafica.set(etiquetas[-1])
            self.mostrar_grafica_seleccionada()

        self.lbl_estado.config(text="Actualizado")

    def mostrar_grafica_seleccionada(self):
        clave = self.combo_grafica.get()
        ruta = self.rutas_graficas.get(clave)
        if not ruta or not os.path.exists(ruta):
            return

        if not PIL_DISPONIBLE:
            self.lbl_imagen.config(
                text=f"Instala 'pillow' para ver la imagen aquí.\nArchivo guardado en:\n{ruta}",
                image="",
            )
            return

        img = Image.open(ruta)
        ancho_disp = max(320, self.lbl_imagen.winfo_width() - 20)
        alto_disp = max(240, self.lbl_imagen.winfo_height() - 20)
        img.thumbnail((ancho_disp, alto_disp), Image.Resampling.LANCZOS)
        self.imagen_tk = ImageTk.PhotoImage(img)
        self.lbl_imagen.config(image=self.imagen_tk, text="")


def abrir_ventana():
    root = tk.Tk()
    VentanaSmartClinic(root)
    root.mainloop()


if __name__ == "__main__":
    abrir_ventana()