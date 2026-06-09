import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# =============================================================================
# 0. CONFIGURACIÓN DEL ENTORNO Y ESTILO GRÁFICO
# =============================================================================
output_dir = "outputs"
os.makedirs(output_dir, exist_ok=True)

# Estilo profesional para artículos científicos
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "axes.grid": True,
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
    "legend.fontsize": 10,
    "figure.dpi": 300,
    "savefig.dpi": 300
})

# =============================================================================
# 1. PARÁMETROS FÍSICOS Y GEOMÉTRICOS (Del Informe)
# =============================================================================
L = 1.00          # Longitud [m]
c = 0.20          # Cuerda [m]
A = 3.29e-3       # Área transversal [m²]
I = 2.30e-7       # Inercia [m⁴]

beta_L = np.array([1.875104, 4.694091, 7.854757])
beta = beta_L / L

materials = {
    "Aluminio 6061-T6": {"E": 69.0e9,  "rho": 2700.0, "color": "#4C72B0"},
    "Fibra de Carbono": {"E": 140.0e9, "rho": 1600.0, "color": "#55A868"}
}

# Parámetros de Fuerza
me = 0.02         # Masa desbalanceada [kg]
r = 0.005         # Excentricidad [m]
Omega = 80.0      # Velocidad angular [rad/s]
F0 = 50.0         # Amplitud ráfaga [N]
Tg = 0.30         # Duración ráfaga [s]
t_max = 5.0       # Tiempo de simulación [s]

# =============================================================================
# 2. CÁLCULOS MATEMÁTICOS Y SIMULACIÓN MODAL
# =============================================================================
resultados = {}
frecuencias_3modos = {m: [] for m in materials}

for mat, props in materials.items():
    E, rho = props["E"], props["rho"]
    m_p = rho * A
    EI = E * I
    
    # Cálculo de las 3 primeras frecuencias naturales
    omegas_n = (beta**2) * np.sqrt(EI / m_p)
    frecuencias_3modos[mat] = omegas_n / (2 * np.pi)
    
    # Propiedades del Modo Fundamental (Modo 1)
    w1 = omegas_n[0]
    
    # Integral de masa modal (Aproximación por cuadratura sobre X1)
    def X1(x):
        sigma = (np.cosh(beta_L[0]) + np.cos(beta_L[0])) / (np.sinh(beta_L[0]) + np.sin(beta_L[0]))
        X = (np.cosh(beta[0]*x) - np.cos(beta[0]*x)) - sigma*(np.sinh(beta[0]*x) - np.sin(beta[0]*x))
        return X / X[-1] # Normalizado en la punta
    
    x_int = np.linspace(0, L, 500)
    M1 = np.trapz(m_p * X1(x_int)**2, x_int)
    K1 = M1 * (w1**2)
    
    # Fuerzas
    def Q_total(t, Om=Omega):
        F_mot = me * r * (Om**2) * np.sin(Om * t)
        F_raf = F0 * (1.0 - np.cos(np.pi * t / Tg)) if t <= Tg else 0.0
        return F_mot + F_raf
    
    # Ecuación de estado (Modo 1)
    def modal_ode(t, y, Om=Omega):
        return [y[1], (Q_total(t, Om) - K1 * y[0]) / M1]
    
    # Simulación Temporal Combinada
    t_eval = np.linspace(0, t_max, 1000)
    sol = solve_ivp(modal_ode, [0, t_max], [0, 0], t_eval=t_eval, args=(Omega,), method='RK45')
    
    # Barrido de Resonancia (Solo excitacion armónica)
    Omega_sweep = np.linspace(0.5 * w1, 1.5 * w1, 100)
    amp_peak = []
    for Om in Omega_sweep:
        sol_res = solve_ivp(modal_ode, [0, 3.0], [0, 0], args=(Om,), max_step=0.01)
        amp_peak.append(np.max(np.abs(sol_res.y[0][-300:]))) # Max en estado casi estacionario
        
    resultados[mat] = {
        "t": sol.t,
        "w_t": sol.y[0], # Desplazamiento en metros
        "max_amp": np.max(np.abs(sol.y[0])),
        "w1": w1,
        "sweep_w": Omega_sweep,
        "sweep_amp": np.array(amp_peak)
    }

# =============================================================================
# 3. GENERACIÓN DE FIGURAS CIENTÍFICAS
# =============================================================================

mat_names = list(materials.keys())
color_alu = materials[mat_names[0]]["color"]
color_cf  = materials[mat_names[1]]["color"]

# --- FIGURA 1: COMPARACIÓN DE FRECUENCIAS NATURALES ---
fig1, ax1 = plt.subplots(figsize=(8, 6))
modos = np.arange(3)
width = 0.35

f_alu = frecuencias_3modos[mat_names[0]]
f_cf  = frecuencias_3modos[mat_names[1]]

bar1 = ax1.bar(modos - width/2, f_alu, width, label=mat_names[0], color=color_alu, edgecolor='black')
bar2 = ax1.bar(modos + width/2, f_cf,  width, label=mat_names[1], color=color_cf, edgecolor='black')

ax1.set_title("Comparación de Frecuencias Naturales", fontweight='bold')
ax1.set_xlabel("Modo de vibración")
ax1.set_ylabel("Frecuencia [Hz]")
ax1.set_xticks(modos)
ax1.set_xticklabels(['Modo 1', 'Modo 2', 'Modo 3'])
ax1.legend()

# Etiquetas numéricas
for bars in [bar1, bar2]:
    for rect in bars:
        height = rect.get_height()
        ax1.annotate(f'{height:.1f}',
                     xy=(rect.get_x() + rect.get_width() / 2, height),
                     xytext=(0, 3), textcoords="offset points",
                     ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.savefig(os.path.join(output_dir, "natural_frequencies_comparison.png"), bbox_inches="tight")
plt.close(fig1)

# --- FIGURA 2: RESPUESTA TEMPORAL ---
fig2, ax2 = plt.subplots(figsize=(10, 5))
ax2.plot(resultados[mat_names[0]]["t"], resultados[mat_names[0]]["w_t"], label=mat_names[0], color=color_alu, lw=1.5)
ax2.plot(resultados[mat_names[1]]["t"], resultados[mat_names[1]]["w_t"], label=mat_names[1], color=color_cf, lw=1.5)

ax2.set_title("Respuesta Dinámica del Ala", fontweight='bold')
ax2.set_xlabel("Tiempo [s]")
ax2.set_ylabel("Desplazamiento [m]")
ax2.legend(loc="upper right")
plt.savefig(os.path.join(output_dir, "dynamic_response_comparison.png"), bbox_inches="tight")
plt.close(fig2)

# --- FIGURA 3: CURVAS DE RESONANCIA ---
fig3, ax3 = plt.subplots(figsize=(10, 6))

for mat in mat_names:
    color = materials[mat]["color"]
    Ow = resultados[mat]["sweep_w"]
    Amps = resultados[mat]["sweep_amp"]
    w1 = resultados[mat]["w1"]
    
    # Graficar curva
    ax3.plot(Ow, Amps, label=f"{mat}", color=color, lw=2)
    
    # Marcar pico de resonancia y frecuencia natural
    idx_max = np.argmax(Amps)
    ax3.plot(Ow[idx_max], Amps[idx_max], marker='o', color='red', markersize=6, zorder=5)
    ax3.axvline(w1, color=color, linestyle='--', alpha=0.6)
    
    # Anotar el pico
    ax3.annotate(f'Pico: {Amps[idx_max]:.2e} m\n$\\omega_1$={w1:.1f} rad/s', 
                 xy=(Ow[idx_max], Amps[idx_max]), 
                 xytext=(15, 0), textcoords="offset points",
                 fontsize=9, color=color, fontweight='bold',
                 bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=color, alpha=0.8))

ax3.set_title("Curvas de Resonancia", fontweight='bold')
ax3.set_xlabel("Frecuencia de excitación $\\Omega$ [rad/s]")
ax3.set_ylabel("Amplitud máxima [m]")
ax3.legend()
plt.savefig(os.path.join(output_dir, "resonance_curves.png"), bbox_inches="tight")
plt.close(fig3)

# --- FIGURA 4: AMPLITUD MÁXIMA ---
fig4, ax4 = plt.subplots(figsize=(6, 5))
max_amps = [resultados[mat_names[0]]["max_amp"], resultados[mat_names[1]]["max_amp"]]

bars4 = ax4.bar(mat_names, max_amps, color=[color_alu, color_cf], edgecolor='black', width=0.5)
ax4.set_title("Comparación de Amplitud Máxima", fontweight='bold')
ax4.set_ylabel("Desplazamiento máximo [m]")

for rect in bars4:
    height = rect.get_height()
    ax4.annotate(f'{height:.3e} m',
                 xy=(rect.get_x() + rect.get_width() / 2, height),
                 xytext=(0, 5), textcoords="offset points",
                 ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.savefig(os.path.join(output_dir, "maximum_amplitude_comparison.png"), bbox_inches="tight")
plt.close(fig4)

# --- FIGURA 5: RIGIDEZ ESPECÍFICA ---
fig5, ax5 = plt.subplots(figsize=(6, 5))
stiffness = [materials[mat_names[0]]["E"] / materials[mat_names[0]]["rho"],
             materials[mat_names[1]]["E"] / materials[mat_names[1]]["rho"]]

bars5 = ax5.bar(mat_names, stiffness, color=[color_alu, color_cf], edgecolor='black', width=0.5)
ax5.set_title("Comparación de Rigidez Específica", fontweight='bold')
ax5.set_ylabel("E / $\\rho$ [m²/s²]")

for rect in bars5:
    height = rect.get_height()
    ax5.annotate(f'{height:.2e}',
                 xy=(rect.get_x() + rect.get_width() / 2, height),
                 xytext=(0, 5), textcoords="offset points",
                 ha='center', va='bottom', fontsize=10, fontweight='bold')

# Anotación explicativa obligatoria
ax5.text(0.5, 0.05, "Una mayor rigidez específica implica una\nestructura más rígida por unidad de masa.",
         transform=ax5.transAxes, ha='center', va='bottom',
         fontsize=9, style='italic', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

plt.savefig(os.path.join(output_dir, "specific_stiffness_comparison.png"), bbox_inches="tight")
plt.close(fig5)

print("\n[✓] Figuras generadas exitosamente en la carpeta 'outputs':")
print("  1. natural_frequencies_comparison.png")
print("  2. dynamic_response_comparison.png")
print("  3. resonance_curves.png")
print("  4. maximum_amplitude_comparison.png")
print("  5. specific_stiffness_comparison.png")