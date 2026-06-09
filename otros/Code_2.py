
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import AutoMinorLocator

# Crea la carpeta 'outputs' en el directorio actual para evitar errores de ruta
output_dir = "outputs"
os.makedirs(output_dir, exist_ok=True)

# =============================================================================
# 1. PARÁMETROS GEOMÉTRICOS
# =============================================================================
# El ala se modela como una viga en voladizo de sección transversal rectangular

L = 5.00          # Longitud de la viga [m]
b = 0.25          # Ancho de la sección transversal [m]
h = 0.05          # Altura de la sección transversal [m]

A = b * h                   # Área de la sección transversal [m²]
I = (b * h**3) / 12.0       # Segundo momento de área (flexión respecto al eje horizontal) [m⁴]

print("=" * 60)
print("  VIGA EN VOLADIZO DE EULER-BERNOULLI — ANÁLISIS DE VIBRACIÓN LIBRE")
print("=" * 60)
print(f"\nPARÁMETROS GEOMÉTRICOS:")
print(f"  Longitud L          = {L:.3f} m")
print(f"  Ancho  b            = {b:.3f} m")
print(f"  Altura h            = {h:.4f} m")
print(f"  Área   A            = {A:.6f} m²")
print(f"  Momento de Inercia I= {I:.4e} m⁴")

# =============================================================================
# 2. DEFINICIÓN DE MATERIALES
# =============================================================================
materials = {
    "Aluminio 6061-T6": {
        "E":   69.0e9,      # Módulo de Young [Pa]
        "rho": 2700.0,      # Densidad [kg/m³]
        "color": "#4C72B0", # Color para el gráfico
        "linestyle": "-"
    },
    "Titanio Ti-6Al-4V": {
        "E":   114.0e9,
        "rho": 4430.0,
        "color": "#DD8452",
        "linestyle": "--"
    },
    "Fibra de Carbono": {
        "E":   140.0e9,
        "rho": 1600.0,
        "color": "#55A868",
        "linestyle": "-."
    }
}

# =============================================================================
# 3. VALORES PROPIOS (βₙL) — Raíces de la Ecuación Característica
# =============================================================================
beta_L = np.array([1.8751, 4.6941, 7.8548])   # Valores propios adimensionales
n_modes = len(beta_L)                           # Número de modos a calcular

print(f"\nVALORES PROPIOS (βₙL) — Ecuación Característica en Voladizo:")
for n, bl in enumerate(beta_L, start=1):
    print(f"  Modo {n}: βₙL = {bl:.4f}")

# =============================================================================
# 4. CÁLCULO DE FRECUENCIAS NATURALES
# =============================================================================
results = {}

for mat_name, mat_props in materials.items():
    E   = mat_props["E"]
    rho = mat_props["rho"]

    # Calcular el parámetro de rigidez: √(EI / ρA)  [m²/s]
    kappa = np.sqrt((E * I) / (rho * A))

    # Frecuencias naturales para cada modo
    omega_n = (beta_L / L)**2 * kappa   # Frecuencia angular [rad/s]
    freq_n  = omega_n / (2.0 * np.pi)   # Frecuencia cíclica [Hz]

    results[mat_name] = {
        "E": E, "rho": rho,
        "kappa": kappa,
        "omega": omega_n,
        "freq":  freq_n
    }

# =============================================================================
# 5. IMPRESIÓN DE TABLAS COMPARATIVAS DE FRECUENCIAS
# =============================================================================
print("\n" + "=" * 60)
print("  FRECUENCIAS NATURALES — TABLA COMPARATIVA")
print("=" * 60)
header = f"{'Material':<26}" + "".join([f"{'f' + str(n) + ' [Hz]':>14}" for n in range(1, n_modes+1)])
print(header)
print("-" * 60)
for mat_name, res in results.items():
    row = f"{mat_name:<26}" + "".join([f"{res['freq'][n]:>14.4f}" for n in range(n_modes)])
    print(row)

print("\nFrecuencias Angulares [rad/s]:")
print("-" * 60)
header_w = f"{'Material':<26}" + "".join([f"{'ω' + str(n) + ' [rad/s]':>14}" for n in range(1, n_modes+1)])
print(header_w)
print("-" * 60)
for mat_name, res in results.items():
    row = f"{mat_name:<26}" + "".join([f"{res['omega'][n]:>14.3f}" for n in range(n_modes)])
    print(row)

# =============================================================================
# 6. FUNCIÓN DE LA FORMA DE MODO (MODAL SHAPE)
# =============================================================================
def mode_shape(x, beta_n):
    """
    Calcula la forma de modo normalizada n-ésima de una viga en voladizo.
    """
    sigma = ((np.cosh(beta_n * L) + np.cos(beta_n * L)) /
             (np.sinh(beta_n * L) + np.sin(beta_n * L)))

    X = (np.cosh(beta_n * x) - np.cos(beta_n * x)
         - sigma * (np.sinh(beta_n * x) - np.sin(beta_n * x)))

    X_norm = X / np.max(np.abs(X))
    return X_norm

# Discretización de la viga (400 puntos para obtener curvas suaves)
x = np.linspace(0, L, 400)
beta = beta_L / L   # Parámetro espacial [1/m]

# Calcular las formas de onda para los modos definidos
modes = [mode_shape(x, beta[n]) for n in range(n_modes)]

# =============================================================================
# 7. RESPUESTA TEMPORAL — PRIMER MODO
# =============================================================================
x_tip_idx = -1   # Último índice del arreglo → representa el extremo libre (x = L)
T_periods = 3   # Número de períodos de oscilación a mostrar

# =============================================================================
# 8. GENERACIÓN DE GRÁFICOS (PLOTS)
# =============================================================================
plt.rcParams.update({
    "font.family":      "DejaVu Sans",
    "font.size":        11,
    "axes.titlesize":   13,
    "axes.labelsize":   11,
    "legend.fontsize":  9.5,
    "lines.linewidth":  2.0,
    "axes.grid":        True,
    "grid.alpha":       0.35,
    "grid.linestyle":   "--",
    "figure.dpi":       150,
})

# --------------------------------------------------------------------------
# Figura 1 — Formas de Modo (3 modos, distribuidos horizontalmente)
# --------------------------------------------------------------------------
fig1, axes1 = plt.subplots(1, 3, figsize=(14, 5), sharey=False)
fig1.suptitle("Viga en Voladizo de Euler-Bernoulli — Formas de Modo\n(Modelo de Ala, Desplazamiento Normalizado)",
              fontsize=14, fontweight="bold", y=1.01)

mode_colors  = ["#4C72B0", "#DD8452", "#55A868"]
mode_labels  = ["1er Modo", "2do Modo", "3er Modo"]

for idx, ax in enumerate(axes1):
    X_plot = modes[idx]
    bn_L   = beta_L[idx]

    ax.fill_betweenx(x / L, 0, X_plot, where=(X_plot >= 0),
                     alpha=0.18, color=mode_colors[idx])
    ax.fill_betweenx(x / L, 0, X_plot, where=(X_plot < 0),
                     alpha=0.18, color="gray")

    ax.plot(X_plot, x / L,
            color=mode_colors[idx], lw=2.4, label=mode_labels[idx])

    # Identificación visual de los nodos (puntos de desplazamiento cero)
    sign_changes = np.where(np.diff(np.sign(X_plot)))[0]
    for sc in sign_changes:
        x_node = (x[sc] + x[sc+1]) / 2
        ax.axhline(x_node / L, color="black", lw=0.8, ls=":", alpha=0.6)
        ax.plot(0, x_node / L, "ko", markersize=5, zorder=5)

    ax.axhline(0, color="black", lw=1.5, ls="-", alpha=0.5)
    ax.axhline(1, color="red",   lw=1.5, ls="-", alpha=0.4)

    ax.set_xlim(-1.4, 1.4)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Amplitud Normalizada X(x)", fontsize=10)
    ax.set_ylabel("x / L (Posición normalizada)", fontsize=10)
    ax.set_title(f"Modo {idx+1}  —  $\\beta_{{n}}L = {bn_L:.4f}$",
                 fontsize=12, fontweight="bold")
    ax.legend(loc="upper left", framealpha=0.85)
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.text(0.03, 0.03, "Empotrado (x=0)", transform=ax.transAxes,
            fontsize=8, color="black", alpha=0.6)
    ax.text(0.03, 0.95, "Libre (x=L)", transform=ax.transAxes,
            fontsize=8, color="red", alpha=0.7)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, "mode_shapes.png"), dpi=180, bbox_inches="tight")
plt.close()
print("\n[✓] Guardado: outputs/mode_shapes.png")

# --------------------------------------------------------------------------
# Figura 2 — Gráfico de Barras Comparativo: Frecuencia Fundamental (f₁)
# --------------------------------------------------------------------------
fig2, ax2 = plt.subplots(figsize=(8, 5))
fig2.suptitle("Frecuencia Natural Fundamental $f_1$ — Comparativa de Materiales",
              fontsize=13, fontweight="bold")

mat_names  = list(results.keys())
f1_values  = [results[m]["freq"][0] for m in mat_names]
colors_bar = [materials[m]["color"]  for m in mat_names]

bars = ax2.bar(mat_names, f1_values, color=colors_bar,
               edgecolor="black", linewidth=0.8, width=0.5,
               zorder=3)

for bar, val in zip(bars, f1_values):
    ax2.text(bar.get_x() + bar.get_width() / 2.0,
             bar.get_height() + 0.008,
             f"{val:.4f} Hz",
             ha="center", va="bottom", fontsize=11, fontweight="bold")

ax2.set_ylabel("Frecuencia $f_1$ [Hz]", fontsize=12)
ax2.set_xlabel("Material", fontsize=12)
ax2.set_ylim(0, max(f1_values) * 1.25)
ax2.grid(axis="y", alpha=0.4, linestyle="--")
ax2.set_axisbelow(True)

for i, (mat, bar) in enumerate(zip(mat_names, bars)):
    E   = materials[mat]["E"]
    rho = materials[mat]["rho"]
    ax2.text(bar.get_x() + bar.get_width() / 2.0,
             0.02,
             f"E/ρ = {E/rho/1e6:.1f} MJ/kg",
             ha="center", va="bottom", fontsize=8.5, color="white",
             fontweight="bold")

plt.tight_layout()
plt.savefig(os.path.join(output_dir, "fundamental_freq_comparison.png"), dpi=180, bbox_inches="tight")
plt.close()
print("[✓] Guardado: outputs/fundamental_freq_comparison.png")

# --------------------------------------------------------------------------
# Figura 3 — Simulación Temporal del Modo 1 para todos los materiales
# --------------------------------------------------------------------------
fig3, axes3 = plt.subplots(3, 1, figsize=(12, 9), sharex=False)
fig3.suptitle("Respuesta Temporal — 1er Modo, Desplazamiento en el Extremo Libre\n"
              r"$w(L,\,t) = X_1(L)\cdot A_1\cos(\omega_1 t)$",
              fontsize=13, fontweight="bold")

for idx, (mat_name, mat_props) in enumerate(materials.items()):
    ax   = axes3[idx]
    res  = results[mat_name]
    omega_1 = res["omega"][0]
    f_1     = res["freq"][0]

    T_period = 1.0 / f_1
    t = np.linspace(0, T_periods * T_period, 2000)

    h_t = np.cos(omega_1 * t)
    w_tip = modes[0][x_tip_idx] * h_t

    ax.plot(t * 1000, w_tip,
            color=mat_props["color"],
            lw=1.8, label=f"{mat_name}")
    ax.axhline(0, color="black", lw=0.8, ls="--", alpha=0.5)
    ax.fill_between(t * 1000, w_tip, 0,
                    where=(w_tip >= 0), alpha=0.10, color=mat_props["color"])
    ax.fill_between(t * 1000, w_tip, 0,
                    where=(w_tip < 0), alpha=0.10, color="gray")

    ax.set_ylabel("Despl. Norm.", fontsize=10)
    ax.set_ylim(-1.4, 1.4)
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.legend(loc="upper right", framealpha=0.85)

    ax.text(0.01, 0.88,
            f"$f_1$ = {f_1:.4f} Hz  |  $\\omega_1$ = {omega_1:.3f} rad/s  |  $T$ = {T_period*1000:.2f} ms",
            transform=ax.transAxes, fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))

axes3[-1].set_xlabel("Tiempo [ms]", fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "temporal_response_mode1.png"), dpi=180, bbox_inches="tight")
plt.close()
print("[✓] Guardado: outputs/temporal_response_mode1.png")

# --------------------------------------------------------------------------
# Figura 4 — Panel de Control Combinado (Dashboard General)
# --------------------------------------------------------------------------
fig4 = plt.figure(figsize=(16, 12))
gs   = gridspec.GridSpec(3, 3, figure=fig4, hspace=0.48, wspace=0.38)
fig4.suptitle("Ala en Voladizo de Euler-Bernoulli — Panel Completo de Análisis de Vibraciones",
              fontsize=15, fontweight="bold", y=0.98)

# Fila superior: Formas de modo
for col in range(3):
    ax = fig4.add_subplot(gs[0, col])
    X_plot = modes[col]
    clr    = mode_colors[col]

    ax.fill_betweenx(x / L, 0, X_plot, where=(X_plot >= 0), alpha=0.18, color=clr)
    ax.fill_betweenx(x / L, 0, X_plot, where=(X_plot < 0),  alpha=0.18, color="gray")
    ax.plot(X_plot, x / L, color=clr, lw=2.2)
    ax.axhline(0, color="black", lw=1.2, ls="-", alpha=0.4)
    ax.axhline(1, color="red",   lw=1.2, ls="-", alpha=0.3)
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(0, 1)
    ax.set_title(f"Modo {col+1}  ($\\beta_n L={beta_L[col]:.3f}$)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Amplitud Normalizada", fontsize=9)
    if col == 0:
        ax.set_ylabel("x / L", fontsize=9)

# Fila del medio: Simulación de respuesta en el tiempo
for row_idx, (mat_name, mat_props) in enumerate(materials.items()):
    ax  = fig4.add_subplot(gs[1, row_idx])
    res = results[mat_name]
    omega_1 = res["omega"][0]
    f_1     = res["freq"][0]
    T_period = 1.0 / f_1
    t  = np.linspace(0, 3 * T_period, 2000)
    h_t = np.cos(omega_1 * t)
    ax.plot(t * 1000, h_t, color=mat_props["color"], lw=1.8)
    ax.axhline(0, color="black", lw=0.6, ls="--", alpha=0.4)
    ax.set_title(f"{mat_name}\n$f_1$={f_1:.3f} Hz", fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Tiempo [ms]", fontsize=8.5)
    ax.set_ylabel("Despl. Norm.", fontsize=8.5)
    ax.set_ylim(-1.4, 1.4)
    ax.yaxis.set_minor_locator(AutoMinorLocator())

# Fila inferior: Gráfico de barras múltiple de frecuencias comparadas
ax_freq = fig4.add_subplot(gs[2, :])

mode_positions = np.arange(n_modes)
bar_width      = 0.25
offsets        = np.linspace(-bar_width, bar_width, len(materials))

for i, (mat_name, mat_props) in enumerate(materials.items()):
    freqs = results[mat_name]["freq"]
    bars  = ax_freq.bar(mode_positions + offsets[i], freqs,
                        bar_width * 0.9,
                        label=mat_name,
                        color=mat_props["color"],
                        edgecolor="black", lw=0.7,
                        zorder=3)
    for bar, val in zip(bars, freqs):
        ax_freq.text(bar.get_x() + bar.get_width() / 2.0,
                     bar.get_height() + 0.3,
                     f"{val:.2f}",
                     ha="center", va="bottom", fontsize=7.5,
                     fontweight="bold")

ax_freq.set_xticks(mode_positions)
ax_freq.set_xticklabels([f"Modo {n+1}  (βₙL={beta_L[n]:.3f})" for n in range(n_modes)], fontsize=10)
ax_freq.set_ylabel("Frecuencia Natural [Hz]", fontsize=11)
ax_freq.set_title("Frecuencias Naturales — Todos los Modos y Materiales", fontsize=12, fontweight="bold")
ax_freq.legend(loc="upper left", framealpha=0.9, fontsize=9.5)
ax_freq.set_axisbelow(True)
ax_freq.grid(axis="y", alpha=0.4, linestyle="--")

plt.savefig(os.path.join(output_dir, "full_dashboard.png"), dpi=180, bbox_inches="tight")
plt.close()
print("[✓] Guardado: outputs/full_dashboard.png")

# =============================================================================
# 9. RESUMEN FINAL EN CONSOLA
# =============================================================================
print("\n" + "=" * 60)
print("  RIGIDEZ ESPECÍFICA (E/ρ) — PARÁMETRO CLAVE DE DISEÑO")
print("=" * 60)
print(f"{'Material':<26}  {'E/ρ [MJ/kg]':>14}  {'Nota'}")
print("-" * 60)
for mat_name, mat_props in materials.items():
    E   = mat_props["E"]
    rho = mat_props["rho"]
    spec_stiff = E / rho / 1e6
    note = "→ Frecuencia f₁ más alta" if mat_name == "Fibra de Carbono" else ""
    print(f"{mat_name:<26}  {spec_stiff:>14.2f}  {note}")

print("\n" + "=" * 60)
print("  ANÁLISIS COMPLETADO — 4 figuras guardadas con éxito en outputs/")
print("=" * 60)
