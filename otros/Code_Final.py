import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import AutoMinorLocator

# Creamos la carpeta 'outputs' en el directorio actual para evitar errores de ruta
output_dir = "outputs"
os.makedirs(output_dir, exist_ok=True)


# 1. PARÁMETROS GEOMÉTRICOS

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



#  EXTENSION: ADVANCED VISUAL SIMULATIONS


import matplotlib
matplotlib.use("Agg")                          # Headless backend (no display needed)
import matplotlib.animation as animation
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import warnings
warnings.filterwarnings("ignore")

print("\n" + "=" * 60)
print("  SECCIÓN 10 — ANIMACIONES Y VISUALIZACIONES AVANZADAS")
print("=" * 60)

# ---------------------------------------------------------------------------
# SHARED ANIMATION PARAMETERS
# All three animations use the same time base so comparisons are valid.
# We base the time window on the SLOWEST material (lowest ω₁) so that
# every animation shows exactly N_DISPLAY_PERIODS full cycles for it,
# giving fast materials more visible cycles within the same window.
# ---------------------------------------------------------------------------

N_DISPLAY_PERIODS = 4          # Number of periods of the slowest material to show
N_FRAMES          = 120        # Total animation frames (smoothness vs file-size)
AMPLITUDE         = 1.0        # Normalised tip amplitude (same for all materials)

# Extract first-mode data for each material in insertion order
mat_list   = list(materials.keys())           # ['Aluminio 6061-T6', 'Titanio Ti-6Al-4V', 'Fibra de Carbono']
omega1     = [results[m]["omega"][0] for m in mat_list]   # ω₁ [rad/s]
freq1      = [results[m]["freq"][0]  for m in mat_list]   # f₁ [Hz]
colors_mat = [materials[m]["color"]  for m in mat_list]   # hex colours

# Slowest period (longest) drives the time window
T_max   = N_DISPLAY_PERIODS / min(freq1)     # total simulation time [s]
t_anim  = np.linspace(0, T_max, N_FRAMES)   # discrete time steps for animation

# First mode shape (already computed; normalised, tip ≈ 1)
X1 = modes[0]    # shape over x ∈ [0, L], 400 points

# =============================================================================
# 10. ANIMATION 1 — COMPARATIVE WING VIBRATION
# =============================================================================
# Shows three subplots stacked vertically, one per material.
# Each subplot renders the deformed beam shape w(x,t) = X₁(x)·cos(ω₁t)
# at the current animation frame, updating in real time.
# A dashed horizontal line marks the equilibrium position w = 0.
# ---------------------------------------------------------------------------

print("\n[→] Generando Animación 1: Comparación Dinámica de Materiales...")

fig_a1, axes_a1 = plt.subplots(3, 1, figsize=(11, 9))
fig_a1.patch.set_facecolor("#0D0D0D")          # Dark background for aerospace feel
fig_a1.suptitle(
    "Comparación Dinámica de Vibraciones Libres en Materiales Aeronáuticos\n"
    r"$w(x,t) = X_1(x)\cdot\cos(\omega_1 t)$   —   Modo 1 (Voladizo Euler-Bernoulli)",
    fontsize=12, fontweight="bold", color="white", y=0.99
)

# Visual scale identical across all subplots (fair comparison)
Y_LIM = 1.35 * AMPLITUDE

# --- Initialise each subplot ---
beam_lines  = []     # animated beam-deformation curves
tip_dots    = []     # animated tip marker
info_texts  = []     # static annotation boxes
time_texts  = []     # dynamic time / phase readout

for idx, ax in enumerate(axes_a1):
    mat    = mat_list[idx]
    color  = colors_mat[idx]
    E_val  = materials[mat]["E"]
    rho_val= materials[mat]["rho"]
    spec_s = E_val / rho_val / 1e6     # specific stiffness [MJ/kg]
    f1_val = freq1[idx]
    w1_val = omega1[idx]

    # Subplot background
    ax.set_facecolor("#1A1A2E")

    # Equilibrium line
    ax.axhline(0, color="white", lw=0.8, ls="--", alpha=0.45, zorder=1)

    # Beam baseline (wing root at x=0)
    ax.axvline(0, color="#AAAAAA", lw=2.5, alpha=0.6, zorder=2)

    # Initial beam shape (t=0 → cos(0)=1 → full positive deflection)
    line, = ax.plot(x, X1 * AMPLITUDE, color=color, lw=2.8, zorder=4)
    beam_lines.append(line)

    # Tip marker
    dot, = ax.plot([L], [X1[-1] * AMPLITUDE], "o",
                   color=color, ms=8, zorder=5,
                   markeredgecolor="white", markeredgewidth=0.8)
    tip_dots.append(dot)

    # Fill under curve (initial frame)
    # We will redraw fill in update(); here just set axis limits
    ax.set_xlim(-0.05 * L, 1.08 * L)
    ax.set_ylim(-Y_LIM, Y_LIM)
    ax.set_ylabel("w(x,t) [norm.]", color="white", fontsize=9)
    ax.tick_params(colors="white", labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#444444")

    # Material info box (static — drawn once)
    info_str = (f"{mat}\n"
                f"$f_1$ = {f1_val:.4f} Hz    "
                f"$\\omega_1$ = {w1_val:.3f} rad/s    "
                f"$E/\\rho$ = {spec_s:.1f} MJ/kg")
    txt = ax.text(0.01, 0.91, info_str,
                  transform=ax.transAxes, fontsize=8.5, color="white",
                  bbox=dict(boxstyle="round,pad=0.35", fc="#111133",
                            ec=color, lw=1.2, alpha=0.88),
                  verticalalignment="top", zorder=6)
    info_texts.append(txt)

    # Dynamic time counter
    t_txt = ax.text(0.78, 0.06, "t = 0.000 s",
                    transform=ax.transAxes, fontsize=8, color="#CCCCCC",
                    bbox=dict(boxstyle="round,pad=0.25", fc="#111111", alpha=0.7),
                    zorder=6)
    time_texts.append(t_txt)

# x-axis label only on bottom subplot
axes_a1[-1].set_xlabel("Posición a lo largo del ala  x [m]", color="white", fontsize=10)

# Filled regions are redrawn per frame; store collection references per subplot
fill_collections = [None, None, None]

def update_a1(frame):
    """Update function for Animation 1. Called once per frame."""
    t_now = t_anim[frame]

    for idx in range(3):
        # Compute instantaneous deflection shape
        h_t = np.cos(omega1[idx] * t_now)
        w   = X1 * AMPLITUDE * h_t

        # Update beam line and tip dot
        beam_lines[idx].set_ydata(w)
        tip_dots[idx].set_data([L], [w[-1]])

        # Remove previous fill and redraw
        if fill_collections[idx] is not None:
            fill_collections[idx].remove()
        fill_collections[idx] = axes_a1[idx].fill_between(
            x, w, 0,
            where=(w >= 0), alpha=0.20, color=colors_mat[idx], zorder=3
        )
        # Negative lobe fill
        axes_a1[idx].fill_between(
            x, w, 0,
            where=(w < 0), alpha=0.12, color="gray", zorder=3
        )

        # Update time text
        time_texts[idx].set_text(f"t = {t_now*1000:.1f} ms")

    return beam_lines + tip_dots + time_texts

plt.tight_layout(rect=[0, 0, 1, 0.97])

anim_a1 = animation.FuncAnimation(
    fig_a1, update_a1,
    frames=N_FRAMES, interval=40, blit=False
)

# Save GIF
gif_path_a1 = os.path.join(output_dir, "material_comparison_animation.gif")
anim_a1.save(gif_path_a1, writer="pillow", fps=24, dpi=110)
print(f"  [✓] Guardado: {gif_path_a1}")

# Save MP4
mp4_path_a1 = os.path.join(output_dir, "material_comparison_animation.mp4")
anim_a1.save(mp4_path_a1, writer="ffmpeg", fps=24, dpi=110,
             extra_args=["-vcodec", "libx264", "-pix_fmt", "yuv420p"])
print(f"  [✓] Guardado: {mp4_path_a1}")
plt.close(fig_a1)


# =============================================================================
# 11. ANIMATION 2 — VIBRATION RACE
# =============================================================================
# All three tip-displacement responses are plotted on the SAME axes,
# superimposed, so the different oscillation rates are immediately visible.
# A vertical "now" cursor sweeps from left to right as the animation runs.
# A legend with live frequency labels is shown in the corner.
# Carbon Fiber is visually emphasised (thicker line + glow effect).
# ---------------------------------------------------------------------------

print("\n[→] Generando Animación 2: Carrera de Vibraciones...")

fig_a2, ax_race = plt.subplots(figsize=(12, 5))
fig_a2.patch.set_facecolor("#0D0D0D")
ax_race.set_facecolor("#111122")

ax_race.set_title(
    "🏁  Carrera de Vibraciones — ¿Cuál material vibra más rápido?\n"
    r"Respuesta temporal superpuesta $w(L,\,t) = \cos(\omega_1 t)$",
    fontsize=12, fontweight="bold", color="white", pad=10
)
ax_race.set_xlabel("Tiempo [ms]", color="white", fontsize=11)
ax_race.set_ylabel("Desplazamiento normalizado w(L,t)", color="white", fontsize=11)
ax_race.tick_params(colors="white", labelsize=9)
for spine in ax_race.spines.values():
    spine.set_edgecolor("#444444")
ax_race.axhline(0, color="white", lw=0.7, ls="--", alpha=0.35)
ax_race.set_ylim(-1.55, 1.55)
ax_race.set_xlim(0, T_max * 1000)   # ms units

# Pre-compute complete time-series for each material (full time array)
t_full    = t_anim                   # [s], length = N_FRAMES
t_full_ms = t_full * 1000            # [ms]

# Build animated lines — one per material
# Carbon Fiber gets extra visual weight ("glow": a wider semi-transparent copy)
race_lines    = []     # thin sharp lines (drawn on top)
glow_lines    = []     # fat transparent underlays (for carbon fibre highlight)
race_histories = [[] for _ in range(3)]   # growing x,y data per material

for idx, mat in enumerate(mat_list):
    color = colors_mat[idx]
    lw    = 3.5 if mat == "Fibra de Carbono" else 2.0

    # Glow layer (only for Carbon Fiber — drawn below)
    if mat == "Fibra de Carbono":
        glow, = ax_race.plot([], [], color=color, lw=10, alpha=0.20, zorder=2)
        glow_lines.append(glow)
    else:
        glow_lines.append(None)

    line, = ax_race.plot([], [], color=color, lw=lw, zorder=4,
                         label=f"{mat}  —  $f_1$ = {freq1[idx]:.4f} Hz")
    race_lines.append(line)

# Vertical "time cursor" that sweeps right
cursor_line = ax_race.axvline(0, color="#FFDD00", lw=1.5, ls="-", alpha=0.7, zorder=5)

# Dynamic time label above cursor
cursor_label = ax_race.text(0, 1.42, "t = 0 ms",
                             fontsize=9, color="#FFDD00",
                             ha="center", va="top", zorder=6,
                             bbox=dict(boxstyle="round,pad=0.2", fc="#111111", alpha=0.7))

# Carbon Fiber highlight annotation (static)
ax_race.annotate(
    "⚡  Fibra de Carbono\n    vibra ~1.85× más\n    rápido",
    xy=(T_max * 1000 * 0.85, 1.22),
    fontsize=9, color=colors_mat[2],
    bbox=dict(boxstyle="round,pad=0.4", fc="#001100", ec=colors_mat[2], lw=1.2, alpha=0.9)
)

# Legend
legend = ax_race.legend(loc="upper left", fontsize=9,
                         framealpha=0.85, facecolor="#111133",
                         edgecolor="#555555", labelcolor="white")

def update_a2(frame):
    """Update function for Animation 2 — Vibration Race."""
    t_now    = t_full[frame]
    t_now_ms = t_now * 1000

    for idx in range(3):
        # Extend history up to current frame
        h_vals = np.cos(omega1[idx] * t_full[:frame+1])   # tip response
        x_vals = t_full_ms[:frame+1]

        race_lines[idx].set_data(x_vals, h_vals)
        if glow_lines[idx] is not None:
            glow_lines[idx].set_data(x_vals, h_vals)

    # Advance cursor
    cursor_line.set_xdata([t_now_ms, t_now_ms])
    cursor_label.set_position((t_now_ms, 1.42))
    cursor_label.set_text(f"t = {t_now_ms:.1f} ms")

    return race_lines + [cursor_line, cursor_label]

plt.tight_layout()

anim_a2 = animation.FuncAnimation(
    fig_a2, update_a2,
    frames=N_FRAMES, interval=40, blit=False
)

gif_path_a2 = os.path.join(output_dir, "vibration_race.gif")
anim_a2.save(gif_path_a2, writer="pillow", fps=24, dpi=110)
print(f"  [✓] Guardado: {gif_path_a2}")

mp4_path_a2 = os.path.join(output_dir, "vibration_race.mp4")
anim_a2.save(mp4_path_a2, writer="ffmpeg", fps=24, dpi=110,
             extra_args=["-vcodec", "libx264", "-pix_fmt", "yuv420p"])
print(f"  [✓] Guardado: {mp4_path_a2}")
plt.close(fig_a2)


# =============================================================================
# 12. STATIC FIGURE — AEROSPACE PERFORMANCE MAP
# =============================================================================
# Ashby-inspired chart: E [GPa] vs ρ [kg/m³].
# Marker size is proportional to the fundamental natural frequency f₁,
# so materials with high f₁ stand out visually.
# A shaded polygon marks the "high-performance aerospace" zone
# (low density, high stiffness).
# ---------------------------------------------------------------------------

print("\n[→] Generando Figura Estática: Mapa de Desempeño Aeronáutico...")

fig_map, ax_map = plt.subplots(figsize=(9, 7))
fig_map.patch.set_facecolor("#F7F7F7")
ax_map.set_facecolor("#FAFAFA")

# --- Highlight favourable region (low ρ, high E) ---
# Defined as a polygon in (ρ, E) space
region_rho = [1000, 2800, 2800, 1000]    # kg/m³ boundaries
region_E   = [50,   50,   180,  180]     # GPa  boundaries
ax_map.fill(region_rho, region_E,
            color="#C8F7C5", alpha=0.45, zorder=1,
            label="Zona favorable (baja ρ, alto E)")
ax_map.plot(region_rho + [region_rho[0]],
            region_E   + [region_E[0]],
            color="#27AE60", lw=1.5, ls="--", alpha=0.7, zorder=2)

# Annotation explaining the region
ax_map.text(1450, 155,
            "Mayor $E$ y menor densidad\ngeneran frecuencias\nnaturales más elevadas.",
            fontsize=9.5, color="#1A5C2A", style="italic",
            bbox=dict(boxstyle="round,pad=0.5", fc="white",
                      ec="#27AE60", lw=1.2, alpha=0.90),
            zorder=8)

# --- Plot each material ---
# Scale marker area proportional to f₁ (normalised so largest marker ~600 pt²)
f1_arr     = np.array(freq1)
f1_norm    = f1_arr / f1_arr.max()          # 0–1
marker_sizes = (f1_norm * 520 + 80)        # min ~80, max ~600 pt²

for idx, mat in enumerate(mat_list):
    rho_val = materials[mat]["rho"]
    E_GPa   = materials[mat]["E"] / 1e9
    color   = colors_mat[idx]
    f_val   = freq1[idx]
    sz      = marker_sizes[idx]

    # Drop-shadow effect
    ax_map.scatter(rho_val, E_GPa, s=sz * 1.35,
                   color="black", alpha=0.15, zorder=3, linewidths=0)

    # Main marker
    sc = ax_map.scatter(rho_val, E_GPa, s=sz,
                        color=color, edgecolors="black", linewidths=1.2,
                        zorder=5, label=mat)

    # Label with material name and f₁
    offset_x = 130 if idx != 1 else -400    # avoid label overlap
    offset_y = 4   if idx != 2 else -10
    ax_map.annotate(
        f"{mat}\n$f_1$ = {f_val:.4f} Hz",
        xy=(rho_val, E_GPa),
        xytext=(rho_val + offset_x, E_GPa + offset_y),
        fontsize=9, fontweight="bold", color=color,
        arrowprops=dict(arrowstyle="-|>", color=color,
                        lw=1.1, mutation_scale=12),
        bbox=dict(boxstyle="round,pad=0.35", fc="white",
                  ec=color, lw=1.1, alpha=0.92),
        zorder=7
    )

# Marker-size legend (explains that size ∝ f₁)
legend_elements = [
    Line2D([0], [0], marker="o", color="w", markerfacecolor="#888888",
           markersize=np.sqrt(marker_sizes[i]), label=f"{mat_list[i]}  (f₁={f1_arr[i]:.3f} Hz)",
           markeredgecolor="black")
    for i in range(3)
]
legend_elements.append(
    mpatches.Patch(facecolor="#C8F7C5", edgecolor="#27AE60",
                   linestyle="--", label="Zona favorable aeronáutica")
)
ax_map.legend(handles=legend_elements, loc="lower right",
              fontsize=9, framealpha=0.92, title="Tamaño ∝ frecuencia f₁",
              title_fontsize=8.5)

ax_map.set_xlabel("Densidad  $\\rho$  [kg/m³]", fontsize=12)
ax_map.set_ylabel("Módulo de Young  $E$  [GPa]",  fontsize=12)
ax_map.set_title("Mapa de Desempeño Aeronáutico\n"
                 "Módulo de Young vs. Densidad — Modelo de Ala Euler-Bernoulli",
                 fontsize=13, fontweight="bold", pad=12)

# Axis ranges with comfortable margins
ax_map.set_xlim(900,  5200)
ax_map.set_ylim(30,   190)
ax_map.grid(alpha=0.30, linestyle="--")
ax_map.set_axisbelow(True)

plt.tight_layout()
map_path = os.path.join(output_dir, "aerospace_material_map.png")
plt.savefig(map_path, dpi=180, bbox_inches="tight")
plt.close(fig_map)
print(f" Guardado: {map_path}")


# =============================================================================
# 13. AUTOMATIC SUMMARY — VIBRATION PERFORMANCE REPORT
# =============================================================================
# Identifies best/worst materials by fundamental frequency and specific stiffness.
# ---------------------------------------------------------------------------

print("\n" + "=" * 60)
print("  RESUMEN AUTOMÁTICO DE DESEMPEÑO VIBRACIONAL")
print("=" * 60)

# Material with highest and lowest f₁
idx_max = int(np.argmax(f1_arr))
idx_min = int(np.argmin(f1_arr))

mat_max = mat_list[idx_max]
mat_min = mat_list[idx_min]
f1_max  = f1_arr[idx_max]
f1_min  = f1_arr[idx_min]

pct_diff = (f1_max - f1_min) / f1_min * 100.0   # percentage difference

# Best specific stiffness
spec_stiff_vals = {m: materials[m]["E"] / materials[m]["rho"] for m in mat_list}
mat_best_spec   = max(spec_stiff_vals, key=spec_stiff_vals.get)

print(f"\n  {'Material con MAYOR frecuencia natural:':<42} {mat_max}")
print(f"  {'→ f₁ =':<42} {f1_max:.4f} Hz  ({results[mat_max]['omega'][0]:.3f} rad/s)")

print(f"\n  {'Material con MENOR frecuencia natural:':<42} {mat_min}")
print(f"  {'→ f₁ =':<42} {f1_min:.4f} Hz  ({results[mat_min]['omega'][0]:.3f} rad/s)")

print(f"\n  {'Diferencia porcentual (mayor vs menor):':<42} {pct_diff:.2f} %")

print(f"\n  {'Material más favorable (mayor E/ρ):':<42} {mat_best_spec}")
print(f"  {'→ E/ρ =':<42} {spec_stiff_vals[mat_best_spec]/1e6:.2f} MJ/kg")
print(f"  {'→ Razón:':<42} Mayor rigidez específica → mayores ωₙ")
print(f"  {'           → Menor tendencia a resonancia'}")

print("\n" + "=" * 60)
print("  EXTENSIÓN COMPLETADA — 6 archivos adicionales guardados")
print("=" * 60)
print(f"    • {os.path.join(output_dir, 'material_comparison_animation.gif')}")
print(f"    • {os.path.join(output_dir, 'material_comparison_animation.mp4')}")
print(f"    • {os.path.join(output_dir, 'vibration_race.gif')}")
print(f"    • {os.path.join(output_dir, 'vibration_race.mp4')}")
print(f"    • {os.path.join(output_dir, 'aerospace_material_map.png')}")
print("=" * 60)