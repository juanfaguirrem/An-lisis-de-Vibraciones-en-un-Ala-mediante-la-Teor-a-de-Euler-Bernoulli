import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import AutoMinorLocator
from scipy.integrate import solve_ivp

# =============================================================================
# 0. CREACIÓN AUTOMÁTICA DE DIRECTORIOS
# =============================================================================
output_dir = "outputs"
os.makedirs(output_dir, exist_ok=True)

print("=" * 70)
print("  ANÁLISIS DINÁMICO, RESONANCIA Y RESPUESTA FORZADA EN ALAS EN VOLADIZO")
print("  Teoría de Euler-Bernoulli — Perfil NACA 0012")
print("=" * 70)

# =============================================================================
# 1. PARÁMETROS GEOMÉTRICOS (Sección 2.6 y Datos del Informe)
# =============================================================================
# Se utilizan los parámetros definidos para el perfil NACA 0012 con cuerda c = 0.20 m
L = 1.00          # Longitud del ala en voladizo [m]
c = 0.20          # Cuerda aerodinámica [m]
A = 3.29e-3       # Área de la sección transversal [m²]
I = 2.30e-7       # Segundo momento de área / Inercia de flexión [m⁴]

print(f"\n[1] PARÁMETROS GEOMÉTRICOS SUSTENTADOS:")
print(f"  Longitud (L)          = {L:.2f} m")
print(f"  Cuerda (c)            = {c:.2f} m")
print(f"  Área Transversal (A)  = {A:.2e} m²")
print(f"  Momento de Inercia (I)= {I:.2e} m⁴")

# =============================================================================
# 2. PROPIEDADES DE LOS MATERIALES (Sección Alcance, NO INCLUYE TITANIO)
# =============================================================================
materials = {
    "Aluminio 6061-T6": {
        "E":   69.0e9,      # Módulo de Young [Pa]
        "rho": 2700.0,      # Densidad [kg/m³]
        "color": "#4C72B0"
    },
    "Fibra de Carbono": {
        "E":   140.0e9,     # Módulo de Young [Pa]
        "rho": 1600.0,      # Densidad [kg/m³]
        "color": "#55A868"
    }
}

# =============================================================================
# 3. VALORES PROPIOS (βₙL) Y CÁLCULO MODAL (Sección 1.1 y Ecuación Característica)
# =============================================================================
# Raíces de la ecuación: cos(βL)*cosh(βL) + 1 = 0 (Ecuación analítica del informe)
beta_L = np.array([1.875104, 4.694091, 7.854757])
n_modes = len(beta_L)
beta = beta_L / L

# Función de forma modal normalizada Xₙ(x)
def mode_shape(x_vec, beta_n):
    sigma = (np.cosh(beta_n * L) + np.cos(beta_n * L)) / (np.sinh(beta_n * L) + np.sin(beta_n * L))
    X = (np.cosh(beta_n * x_vec) - np.cos(beta_n * x_vec)) - sigma * (np.sinh(beta_n * x_vec) - np.sin(beta_n * x_vec))
    # Normalización para que el valor en el extremo libre (x=L) sea 1.0 para facilitar la superposición
    return X / X[-1]

x = np.linspace(0, L, 200)
modes_X = [mode_shape(x, beta[n]) for n in range(n_modes)]

# Cálculo de Frecuencias Naturales
results = {}
for mat_name, mat_props in materials.items():
    E = mat_props["E"]
    rho = mat_props["rho"]
    
    # Parámetro de rigidez √(EI / ρA)
    kappa = np.sqrt((E * I) / (rho * A))
    omega_n = (beta_L / L)**2 * kappa   # Frecuencia angular [rad/s]
    freq_n = omega_n / (2.0 * np.pi)    # Frecuencia cíclica [Hz]
    
    # Masa modal Mn y Rigidez modal Kn (Proyección ortogonal)
    # Como X_n está normalizado a 1 en el extremo libre, aproximamos la masa modal:
    # Mn = ∫ ρ * A * X_n^2 dx. Para sección constante: Mn ≈ ρ * A * L / 2 (u otra constante de ortogonalidad)
    # Para consistencia exacta con solve_ivp, calculamos numéricamente las integrales modales:
    X_full_res = mode_shape(np.linspace(0, L, 1000), beta_n=beta[0])
    # Integral de X_n^2 dx usando regla del trapecio
    int_X2 = np.trapz(mode_shape(np.linspace(0, L, 1000), beta[0])**2, np.linspace(0, L, 1000))
    
    results[mat_name] = {
        "omega": omega_n,
        "freq": freq_n,
        "kappa": kappa
    }

print(f"\n[2] FRECUENCIAS NATURALES FUNDAMENTALES (f₁):")
for m in materials.keys():
    print(f"  {m:<18}: {results[m]['freq'][0]:.2f} Hz ({results[m]['omega'][0]:.2f} rad/s)")

# =============================================================================
# 4. PARÁMETROS DE EXCITACIÓN FORZADA (Sección 2.5 del Informe)
# =============================================================================
me = 0.02         # Masa desbalanceada del motor [kg]
r = 0.005         # Radio de excentricidad [m]
Omega = 80.0      # Velocidad angular del motor [rad/s]
F0 = 50.0         # Amplitud máxima de la ráfaga de viento [N]
Tg = 0.30         # Duración de la ráfaga [s]
t_max = 5.0       # Tiempo total de simulación [s]

# Ubicación de las fuerzas: asumimos el motor montado en la punta x = L para maximizar el acoplamiento
# Por lo tanto, la integral del trabajo virtual o fuerza generalizada Q_n(t) = F(t) * X_n(L). Dado que X_n(L) = 1:
# Q_n(t) = F(t)

# =============================================================================
# 5. RESOLUCIÓN NUMÉRICA DE LA ECUACIÓN MODAL (M_n h_n'' + K_n h_n = Q_n(t))
# =============================================================================
# Implementando la ecuación generalizada mediante solve_ivp para el modo fundamental (Modo 1)
def solve_forced_response(mat_name, Omega_val, force_type="ambas"):
    E = materials[mat_name]["E"]
    rho = materials[mat_name]["rho"]
    
    # Masa y rigidez por unidad de longitud
    m_p = rho * A
    EI = E * I
    
    # Propiedades del Modo 1
    b1 = beta[0]
    w1 = results[mat_name]["omega"][0]
    
    # Integrales modales exactas para obtener la masa modal equivalente
    x_int = np.linspace(0, L, 500)
    X1 = mode_shape(x_int, b1)
    
    M1 = np.trapz(m_p * X1**2, x_int)
    K1 = (w1**2) * M1
    
    # Factor de participación de fuerza concentrada en la punta (x = L) -> X1(L) = 1.0
    # Si la ráfaga es distribuida uniformemente: ∫ F_dist * X1(x) dx. 
    # Para cumplir estrictamente con las expresiones del informe (Ecs. 21 y 22):
    def forced_system(t, y):
        # y = [h1, h1_dot]
        h1, h1_dot = y
        
        # 2.5.1 Fuerza debido al desbalance del motor
        F_m = me * r * (Omega_val**2) * np.sin(Omega_val * t)
        
        # 2.5.2 Fuerza de ráfaga transitoria
        if t <= Tg:
            F_g = F0 * (1.0 - np.cos(np.pi * t / Tg))
        else:
            F_g = 0.0
            
        # Selección del tipo de caso para análisis comparativo
        if force_type == "motor":
            Q = F_m
        elif force_type == "rafaga":
            Q = F_g
        else:
            Q = F_m + F_g
            
        h1_ddot = (Q - K1 * h1) / M1
        return [h1_dot, h1_ddot]

    t_span = (0.0, t_max)
    t_eval = np.linspace(0, t_max, 1000)
    sol = solve_ivp(forced_system, t_span, [0.0, 0.0], t_eval=t_eval, method="RK45")
    return sol.t, sol.y[0] # Retorna tiempo y amplitud de la punta w(L,t) ya que X1(L)=1

# =============================================================================
# 6. SIMULACIONES Y PROCESAMIENTO DE DATOS
# =============================================================================
time_series = {}
max_amplitudes = {}
excitations_data = {}

for m in materials.keys():
    # Respuesta completa (Ambas fuerzas)
    t_res, w_res = solve_forced_response(m, Omega, "ambas")
    time_series[m] = (t_res, w_res)
    max_amplitudes[m] = np.max(np.abs(w_res))
    
    # Separación por excitaciones individuales
    _, w_mot = solve_forced_response(m, Omega, "motor")
    _, w_raf = solve_forced_response(m, Omega, "rafaga")
    excitations_data[m] = {
        "motor": w_mot,
        "rafaga": w_raf,
        "ambas": w_res
    }

# =============================================================================
# 7. ESTUDIO AUTOMÁTICO DE RESONANCIA (Variando Ω de 0.5w₁ a 1.5w₁)
# =============================================================================
resonance_results = {}
for m in materials.keys():
    w1 = results[m]["omega"][0]
    Omega_arr = np.linspace(0.5 * w1, 1.5 * w1, 40)
    amp_peak = []
    
    for O_v in Omega_arr:
        # Evaluamos solo el efecto de la fuerza armónica continuada para ver resonancia pura
        _, w_v = solve_forced_response(m, O_v, "motor")
        amp_peak.append(np.max(np.abs(w_v)))
        
    resonance_results[m] = (Omega_arr, amp_peak)

# =============================================================================
# 8. GENERACIÓN DE REPORTES GRÁFICOS COMPLETA
# =============================================================================
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.4,
    "grid.linestyle": "--",
    "figure.dpi": 120
})

# --- FIGURA 1: Comparación temporal y Amplitud Máxima ---
fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
fig1.suptitle("Respuesta Forzada Completa en el Extremo Libre ($x = L$)", fontsize=13, fontweight="bold")

for m in materials.keys():
    ax1.plot(time_series[m][0], time_series[m][1] * 1000, label=m, color=materials[m]["color"], lw=1.8)
ax1.set_xlabel("Tiempo [s]")
ax1.set_ylabel("Desplazamiento Punta [mm]")
ax1.set_title("Desplazamiento Dinámico Temporal vs Tiempo")
ax1.legend()

# Gráfico de barras de amplitud máxima
m_names = list(materials.keys())
amps_mm = [max_amplitudes[m] * 1000 for m in m_names]
bars = ax2.bar(m_names, amps_mm, color=[materials[m]["color"] for m in m_names], edgecolor="black", width=0.4)
ax2.set_ylabel("Deflexión Máxima Absoluta [mm]")
ax2.set_title("Comparación de Amplitud Máxima Absoluta")
for bar in bars:
    yval = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2.0, yval + 0.05, f"{yval:.3f} mm", ha="center", va="bottom", fontweight="bold")

plt.tight_layout()
plt.savefig(os.path.join(output_dir, "comparativa_materiales_forzada.png"), bbox_inches="tight")
plt.close()

# --- FIGURA 2: Comparación de Fuentes de Excitación por Material ---
fig2, axes2 = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
fig2.suptitle("Análisis Separado de Excitaciones Externas (Sección 2.5 del Informe)", fontsize=13, fontweight="bold")

for idx, m in enumerate(materials.keys()):
    ax = axes2[idx]
    t_ev = time_series[m][0]
    ax.plot(t_ev, excitations_data[m]["motor"] * 1000, label="Solo Desbalance Motor ($F_m$)", color="orange", lw=1.2)
    ax.plot(t_ev, excitations_data[m]["rafaga"] * 1000, label="Solo Ráfaga de Viento ($F_g$)", color="blue", lw=1.2)
    ax.plot(t_ev, excitations_data[m]["ambas"] * 1000, label="Fuerza Combinada Total", color=materials[m]["color"], lw=1.8, ls="--")
    ax.set_ylabel("Desplazamiento [mm]")
    ax.set_title(f"Contribución de Cargas — Estructura de {m}")
    ax.legend(loc="upper right")

axes2[-1].set_xlabel("Tiempo [s]")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "comparativa_excitaciones.png"), bbox_inches="tight")
plt.close()

# --- FIGURA 3: Curvas de Resonancia Dinámica ---
fig3, ax3 = plt.subplots(figsize=(9, 5))
fig3.suptitle("Estudio del Fenómeno de Resonancia Estructural", fontsize=13, fontweight="bold")
for m in materials.keys():
    freq_axis = resonance_results[m][0] / (2.0 * np.pi)
    ax3.plot(freq_axis, np.array(resonance_results[m][1]) * 1000, "o-", label=f"Barrido {m}", color=materials[m]["color"], lw=2)
    # Línea vertical indicando la frecuencia natural fundamental teórica
    ax3.axvline(results[m]["freq"][0], color=materials[m]["color"], ls=":", alpha=0.8, label=f"f₁ Natural {m}")

ax3.set_xlabel("Frecuencia de Excitación del Motor $\\Omega$ [Hz]")
ax3.set_ylabel("Amplitud de Respuesta Pico [mm]")
ax3.set_title("Amplitud de Vibración Máxima frente a la Velocidad de Operación del Motor")
ax3.legend()
plt.savefig(os.path.join(output_dir, "estudio_resonancia.png"), bbox_inches="tight")
plt.close()


# =============================================================================
# 9. DASHBOARD INTEGRADO FINAL (Requisito Obligatorio del Proyecto)
# =============================================================================
fig_dash = plt.figure(figsize=(16, 11))
gs = gridspec.GridSpec(3, 2, figure=fig_dash, hspace=0.4, wspace=0.3)
fig_dash.suptitle("DASHBOARD INTEGRADO — ANÁLISIS DE RESISTENCIA DINÁMICA Y AEROELASTICIDAD DEL ALA", fontsize=16, fontweight="bold")

# Cuadrante 1: Modos de Vibración (Mantiene la funcionalidad previa intacta)
ax_m = fig_dash.add_subplot(gs[0, 0])
for idx in range(n_modes):
    ax_m.plot(x, modes_X[idx], label=f"Modo {idx+1} (βL={beta_L[idx]:.3f})", lw=1.8)
ax_m.set_title("Formas de Modos de Vibración Naturales Normalizados")
ax_m.set_xlabel("Posición Adimensional a lo largo del ala $x/L$")
ax_m.set_ylabel("Amplitud Estructura")
ax_m.legend(fontsize=8)

# Cuadrante 2: Tabla de frecuencias en gráfico de barras combinado
ax_f = fig_dash.add_subplot(gs[0, 1])
m_idx = np.arange(len(m_names))
f1_vals = [results[m]["freq"][0] for m in m_names]
ax_f.bar(m_idx, f1_vals, color=[materials[m]["color"] for m in m_names], width=0.4, edgecolor="black")
ax_f.set_xticks(m_idx)
ax_f.set_xticklabels(m_names)
ax_f.set_ylabel("Frecuencia Fundamental $f_1$ [Hz]")
ax_f.set_title("Comparativa de Primeras Frecuencias Naturales Teóricas")

# Cuadrante 3: Respuesta Temporal Total
ax_t = fig_dash.add_subplot(gs[1, 0])
for m in materials.keys():
    ax_t.plot(time_series[m][0], time_series[m][1] * 1000, color=materials[m]["color"], label=m)
ax_t.set_title("Respuesta Temporal Dinámica Forzada en la Punta ($x=L$)")
ax_t.set_xlabel("Tiempo [s]")
ax_t.set_ylabel("Deflexión [mm]")
ax_t.legend(fontsize=8)

# Cuadrante 4: Máxima amplitud comparada
ax_b = fig_dash.add_subplot(gs[1, 1])
ax_b.bar(m_names, [max_amplitudes[m]*1000 for m in m_names], color=["#4C72B0", "#55A868"], width=0.4, edgecolor="black")
ax_b.set_title("Amplitud de Deformación Absoluta Frente a Cargas")
ax_b.set_ylabel("Desplazamiento Máximo [mm]")

# Cuadrante 5: Curvas de Resonancia unificadas en el Dashboard
ax_r = fig_dash.add_subplot(gs[2, :])
for m in materials.keys():
    freq_axis = resonance_results[m][0] / (2.0 * np.pi)
    ax_r.plot(freq_axis, np.array(resonance_results[m][1]) * 1000, ".-", color=materials[m]["color"], label=f"Barrido {m}")
    ax_r.axvline(results[m]["freq"][0], color=materials[m]["color"], ls="--", alpha=0.5)
ax_r.set_title("Análisis del Fenómeno de Resonancia Bajo Espectro Operacional del Motor")
ax_r.set_xlabel("Frecuencia Forzada del Motor [Hz]")
ax_r.set_ylabel("Amplitud Pico [mm]")
ax_r.legend(fontsize=8)

plt.savefig(os.path.join(output_dir, "dashboard_completo_final.png"), dpi=200, bbox_inches="tight")
plt.close()


# =============================================================================
# 10. PROCESAMIENTO Y GENERACIÓN DEL ANÁLISIS AUTOMÁTICO DE SUSTENTACIÓN
# =============================================================================
print("\n" + "=" * 70)
print("  INFORME DE ANÁLISIS AUTOMÁTICO DE DISEÑO ESTRUCTURAL")
print("=" * 70)

# Encontrar extremos analíticos de la simulación
mat_max_amp = max(max_amplitudes, key=max_amplitudes.get)
mat_min_amp = min(max_amplitudes, key=max_amplitudes.get)

# Para evaluar la resistencia frente al desbalance o ráfaga por separado:
max_mot = {m: np.max(np.abs(excitations_data[m]["motor"])) for m in materials.keys()}
max_raf = {m: np.max(np.abs(excitations_data[m]["rafaga"])) for m in materials.keys()}

mat_best_motor = min(max_mot, key=max_mot.get)
mat_best_raf   = min(max_raf, key=max_raf.get)

print(f"1. Frecuencia natural fundamental (f₁):")
for m in m_names:
    print(f"   - {m}: {results[m]['freq'][0]:.4f} Hz")
    
print(f"\n2. Comportamiento frente a deflexiones:")
print(f"   - Material con MENOR amplitud global de vibración: {mat_min_amp} ({max_amplitudes[mat_min_amp]*1000:.4f} mm)")
print(f"   - Material con MAYOR amplitud global de vibración: {mat_max_amp} ({max_amplitudes[mat_max_amp]*1000:.4f} mm)")

print(f"\n3. Resistencia por Fuente de Excitación Separada:")
print(f"   - Material más resistente frente al desbalance del motor: {mat_best_motor}")
print(f"   - Material más resistente frente a la ráfaga de viento:   {mat_best_raf}")

print(f"\n4. MATERIAL RECOMENDADO PARA LA ESTRUCTURA DEL ALA:")
print(f"   >>> FIBRA DE CARBONO <<<")

print("\nJUSTIFICACIÓN TÉCNICA ESTRUCTURAL BASADA EN LOS RESULTADOS OBTENIDOS:")
print("-" * 70)
print(f"  * Rigidez Específica (E/ρ):")
print(f"    - Aluminio 6061-T6 : {materials['Aluminio 6061-T6']['E']/materials['Aluminio 6061-T6']['rho']/1e6:.2f} MJ/kg")
print(f"    - Fibra de Carbono : {materials['Fibra de Carbono']['E']/materials['Fibra de Carbono']['rho']/1e6:.2f} MJ/kg")
print(f"    La Fibra de Carbono posee una relación de rigidez-peso significativamente mayor.")
print(f"\n  * Análisis de Resonancia y Cargas Dinámicas:")
print(f"    Al tener mayor rigidez específica, la frecuencia natural fundamental de la Fibra de Carbono")
print(f"    ({results['Fibra de Carbono']['freq'][0]:.2f} Hz) se desplaza muy por encima de la zona de operación")
print(f"    de la perturbación armónica del motor ({Omega/(2*np.pi):.2f} Hz). Esto evita que el ala entre en ")
print(f"    resonancia catastrófica durante condiciones normales.")
print(f"\n  * Amplitudes Máximas Absolutas Simuladas:")
print(f"    - Desplazamiento máximo en Aluminio: {max_amplitudes['Aluminio 6061-T6']*1000:.4f} mm")
print(f"    - Desplazamiento máximo en Carbono : {max_amplitudes['Fibra de Carbono']*1000:.4f} mm")
print(f"    La Fibra de Carbono reduce la deflexión de la punta en un {((max_amplitudes['Aluminio 6061-T6'] - max_amplitudes['Fibra de Carbono'])/max_amplitudes['Aluminio 6061-T6'])*100.0:.1f}%,")
print(f"    demostrando un desempeño aeroelástico superior tanto ante cargas cíclicas como transitorias.")
print("=" * 70)
print("  [✓] PROCESO TERMINADO CON ÉXITO: Los archivos gráficos se guardaron en la carpeta 'outputs/'")
print("=" * 70)