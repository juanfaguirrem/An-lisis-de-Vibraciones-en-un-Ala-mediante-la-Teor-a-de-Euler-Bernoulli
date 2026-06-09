import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.integrate import solve_ivp


output_dir = "outputs"
os.makedirs(output_dir, exist_ok=True)

print("=" * 75)
print("  ANÁLISIS DINÁMICO Y AEROELÁSTICO DE ALA EN VOLADIZO (EULER-BERNOULLI)")
print("  Cálculo de Respuesta Forzada y Resonancia - Base Matemática Estricta")
print("=" * 75)

#Parametros geométricos y estructurales
L = 1.00          # Longitud del ala [m]
c = 0.20          # Cuerda aerodinámica [m]
A = 3.29e-3       # Área transversal [m²]
I = 2.30e-7       # Segundo momento de área [m⁴]

# Raíz fundamental para viga en voladizo: cos(βL)cosh(βL) + 1 = 0
beta1_L = 1.875104
beta1 = beta1_L / L

#Diccionario con propiedades de materiales (E: módulo de elasticidad, rho: densidad, color: para gráficas)
materials = {
    "Aluminio 6061-T6": {"E": 69.0e9,  "rho": 2700.0, "color": "#4C72B0"},
    "Fibra de Carbono": {"E": 140.0e9, "rho": 1600.0, "color": "#55A868"}
}

#Forma modal espacial
# Ecuación: Xn(x) = cosh(βn x) - cos(βn x) - σn [sinh(βn x) - sin(βn x)]

def mode_shape_1(x_val):
    sigma1 = (np.cosh(beta1_L) + np.cos(beta1_L)) / (np.sinh(beta1_L) + np.sin(beta1_L))
    X = (np.cosh(beta1 * x_val) - np.cos(beta1 * x_val)) - sigma1 * (np.sinh(beta1 * x_val) - np.sin(beta1 * x_val))
    return X / X[-1] # Normalizado a 1.0 en la punta (x=L)

x_space = np.linspace(0, L, 100)
X1_space = mode_shape_1(x_space)

#Parametros de fuerzas externas

me = 0.02         # Masa desbalanceada [kg]
r = 0.005         # Radio de excentricidad [m]
Omega = 80.0      # Velocidad angular del motor [rad/s]
F0 = 50.0         # Amplitud de la ráfaga [N]
Tg = 0.30         # Duración de la ráfaga [s]

# Funciones de Fuerza (Dependientes del tiempo)
def F_motor(t, W=Omega):
    return me * r * (W**2) * np.sin(W * t)

def F_rafaga(t):
    # Condición transitoria: ráfaga activa solo para 0 <= t <= Tg
    return np.where(t <= Tg, F0 * (1.0 - np.cos(np.pi * t / Tg)), 0.0)
#Integración de la ecuación modal de respuesta forzada
# Ecuación: Mn * h_ddot + Kn * h = Qn(t)

modal_results = {}
t_sim = 2.0       
t_eval = np.linspace(0, t_sim, 600) # Alta resolución para animación suave

print("\nIntegrando ecuaciones diferenciales de respuesta forzada...")

for mat, props in materials.items():
    E = props["E"]
    rho = props["rho"]
    
    # Propiedades distribuidas
    m_p = rho * A
    EI = E * I
    
    # Integral de masa modal: Mn = ∫ ρA * X1(x)² dx
    M1 = np.trapezoid(m_p * X1_space**2, x_space)
    
    # Frecuencia natural teórica: ω1 = β1² * √(EI / ρA)
    omega1 = (beta1**2) * np.sqrt(EI / m_p)
    f1 = omega1 / (2 * np.pi)
    
    # Rigidez modal: Kn = Mn * ω1²
    K1 = M1 * (omega1**2)
    
    # Sistema de EDOs para solve_ivp
    def modal_ode(t, y):
        h, h_dot = y
        # La fuerza Qn(t) asume carga en la punta, donde X1(L) = 1.0
        Q_t = F_motor(t) + F_rafaga(t)
        h_ddot = (Q_t - K1 * h) / M1
        return [h_dot, h_ddot]
    
    # Condiciones iniciales: h(0)=0, h'(0)=0
    sol = solve_ivp(modal_ode, [0, t_sim], [0.0, 0.0], t_eval=t_eval, method='RK45')
    
    # Almacenar solución (h(t) representa el desplazamiento directo en la punta)
    modal_results[mat] = {
        "omega1": omega1, "f1": f1, "M1": M1, "K1": K1,
        "t": sol.t, "h_t": sol.y[0]
    }

# Amplitudes máximas para escalar gráficas
max_amp_global = max([np.max(np.abs(res["h_t"])) for res in modal_results.values()])
Y_LIM = max_amp_global * 1.2 * 1000  # Convertir a milímetros

#Comparación dinámica bajao excitación real (motor + ráfaga)
# Separación de variables: w(x,t) = X1(x) * h1(t)
print("Generando Animación 1 (Comparación Física )...")

fig1, (ax_alu, ax_cf, ax_time) = plt.subplots(3, 1, figsize=(10, 8), gridspec_kw={'height_ratios': [1, 1, 1.5]})
fig1.suptitle("Comparación Dinámica del Ala Bajo Excitación Real\nSolución Modal $w(x,t) = X_1(x)h_1(t)$", fontweight="bold")
fig1.subplots_adjust(hspace=0.4)

mat_keys = list(materials.keys())

# Configurar Ejes Espaciales 
for ax, mat in zip([ax_alu, ax_cf], mat_keys):
    ax.set_xlim(0, L * 1.05)
    ax.set_ylim(-Y_LIM, Y_LIM)
    ax.axhline(0, color='gray', linestyle='--', lw=0.8)
    ax.set_ylabel("Deflexión [mm]")
    ax.set_title(f"Material: {mat} ($f_1 = {modal_results[mat]['f1']:.2f}$ Hz)", fontsize=10)

ax_cf.set_xlabel("Posición en la envergadura $x$ [m]")

# Líneas animadas de deformación
line_alu, = ax_alu.plot([], [], color=materials[mat_keys[0]]["color"], lw=3)
line_cf,  = ax_cf.plot([], [], color=materials[mat_keys[1]]["color"], lw=3)

# Cajas de texto de telemetría instantánea
txt_alu = ax_alu.text(0.02, 0.85, "", transform=ax_alu.transAxes, fontsize=9)
txt_cf  = ax_cf.text(0.02, 0.85, "", transform=ax_cf.transAxes, fontsize=9)

# Configurar Eje Temporal (Construcción progresiva)
ax_time.set_xlim(0, t_sim)
ax_time.set_ylim(-Y_LIM, Y_LIM)
ax_time.axhline(0, color='gray', linestyle='--', lw=0.8)
ax_time.set_xlabel("Tiempo $t$ [s]")
ax_time.set_ylabel("Desplazamiento Punta [mm]")
ax_time.set_title("Evolución Temporal: Desplazamiento del Extremo Libre $w(L,t)$", fontsize=10)

line_time_alu, = ax_time.plot([], [], label=mat_keys[0], color=materials[mat_keys[0]]["color"], lw=1.5)
line_time_cf,  = ax_time.plot([], [], label=mat_keys[1], color=materials[mat_keys[1]]["color"], lw=1.5)
ax_time.legend(loc="upper right")

# Dibujar la ventana de la ráfaga (0 a Tg)
ax_time.axvspan(0, Tg, color='yellow', alpha=0.1, label="Duración de la Ráfaga ($T_g$)")

def update_anim1(frame):
    t_current = t_eval[frame]
    
    # Extraer h(t) para este cuadro
    h_alu = modal_results[mat_keys[0]]["h_t"][frame]
    h_cf  = modal_results[mat_keys[1]]["h_t"][frame]
    
    # Calcular deformación espacial completa w(x,t) = X(x)*h(t) (Convertido a mm)
    w_alu_x = X1_space * h_alu * 1000
    w_cf_x  = X1_space * h_cf * 1000
    
    line_alu.set_data(x_space, w_alu_x)
    line_cf.set_data(x_space, w_cf_x)
    
    txt_alu.set_text(f"Máximo instantáneo: {abs(h_alu*1000):.2f} mm")
    txt_cf.set_text(f"Máximo instantáneo: {abs(h_cf*1000):.2f} mm")
    
    # Actualizar gráfica de tiempo progresiva
    line_time_alu.set_data(t_eval[:frame], modal_results[mat_keys[0]]["h_t"][:frame] * 1000)
    line_time_cf.set_data(t_eval[:frame], modal_results[mat_keys[1]]["h_t"][:frame] * 1000)
    
    return line_alu, line_cf, txt_alu, txt_cf, line_time_alu, line_time_cf

ani1 = animation.FuncAnimation(fig1, update_anim1, frames=len(t_eval), interval=20, blit=True)
ani1.save(os.path.join(output_dir, "comparacion_dinamica.gif"), writer="pillow", fps=30)
plt.close(fig1)

#Animación de resonancia
# Variación de excitación armónica Ω entre 0.5ω1 y 1.5ω1

print("Calculando barrido de resonancia modal y generando Animación 2...")

# Tomamos el Aluminio como referencia para demostrar la resonancia
mat_res = "Aluminio 6061-T6"
w1_res = modal_results[mat_res]["omega1"]
M1_res = modal_results[mat_res]["M1"]
K1_res = modal_results[mat_res]["K1"]

# Vector de barrido Ω
Omega_sweep = np.linspace(0.5 * w1_res, 1.5 * w1_res, 60)
max_amps_res = []

# Calcular amplitud en estado estacionario para cada Ω (solo con fuerza del motor)
for Om in Omega_sweep:
    def ode_res(t, y):
        h, h_dot = y
        # Solo excitacion del motor para ver resonancia armónica pura
        Q_t = F_motor(t, W=Om) 
        return [h_dot, (Q_t - K1_res * h) / M1_res]
    

    sol_r = solve_ivp(ode_res, [0, 4.0], [0, 0], max_step=0.01)
    # Amplitud máxima estacionaria (mm)
    amp_peak = np.max(np.abs(sol_r.y[0][-200:])) * 1000 
    max_amps_res.append(amp_peak)

# Preparar figura de animación de resonancia
fig2, (ax_curve, ax_beam) = plt.subplots(1, 2, figsize=(12, 5))
fig2.suptitle(f"Respuesta en Resonancia - Estructura de {mat_res}", fontweight="bold")

# Eje Izquierdo: Curva de Resonancia
ax_curve.plot(Omega_sweep, max_amps_res, color='gray', lw=2)
ax_curve.axvline(w1_res, color='red', linestyle='--', label=r'Frecuencia Natural ($\omega_1$)')
ax_curve.set_xlabel(r"Velocidad Angular del Motor $\Omega$ [rad/s]")
ax_curve.set_ylabel("Amplitud de Vibración [mm]")
ax_curve.set_title("Amplitud vs $\Omega$")
ax_curve.legend()

# Marcador móvil
marker_dot, = ax_curve.plot([], [], 'ro', markersize=8)

# Eje Derecho: Viga Vibrando
ax_beam.set_xlim(0, L)
limit_beam = max(max_amps_res) * 1.1
ax_beam.set_ylim(-limit_beam, limit_beam)
ax_beam.axhline(0, color='gray', ls='--')
ax_beam.set_xlabel("Envergadura [m]")
ax_beam.set_title("Vibración del Ala a frecuencia $\Omega$")
beam_line_res, = ax_beam.plot([], [], color=materials[mat_res]["color"], lw=3)
beam_txt = ax_beam.text(0.05, 0.9, "", transform=ax_beam.transAxes)

# Eje de tiempo para la animación del ala derecha (oscilación estacionaria sintética a la frec dada)
t_steady = np.linspace(0, 1, 60)

def update_anim2(frame):
    # La animación recorre el barrido de Omega
    Om_current = Omega_sweep[frame]
    Amp_current = max_amps_res[frame]
    
    # Mover el punto rojo en la curva
    marker_dot.set_data([Om_current], [Amp_current])
    
    # Dibujar la vibración estacionaria w(x,t) = X(x) * Amp * sin(Omega * t)
    # Utilizando un tiempo 'rápido' simulado para el movimiento visual continuo
    t_phase = (frame % 10) / 10.0 * 2 * np.pi  # Fase que rota
    w_beam = X1_space * Amp_current * np.sin(t_phase)
    beam_line_res.set_data(x_space, w_beam)
    
    beam_txt.set_text(f"$\Omega$: {Om_current:.1f} rad/s\nAmplitud: {Amp_current:.2f} mm")
    
    return marker_dot, beam_line_res, beam_txt

ani2 = animation.FuncAnimation(fig2, update_anim2, frames=len(Omega_sweep), interval=80, blit=True)
ani2.save(os.path.join(output_dir, "resonancia_matematica.gif"), writer="pillow", fps=15)
plt.close(fig2)

#Análisis automatico de sustentación
print("\n" + "=" * 70)
print("  Reporte tecnico automatico de desisión aeroelástica basado en resultados numéricos y físicos.")
print("=" * 70)

mat1, mat2 = mat_keys[0], mat_keys[1]

# Resolver aislando fuerzas para el reporte numérico
max_motor = {}
max_rafaga = {}

for mat in mat_keys:
    def ode_iso(t, y, force_type):
        h, h_dot = y
        Q = F_motor(t) if force_type == 'motor' else F_rafaga(t)
        return [h_dot, (Q - modal_results[mat]["K1"] * h) / modal_results[mat]["M1"]]
    
    sol_m = solve_ivp(ode_iso, [0, t_sim], [0,0], args=('motor',), max_step=0.01)
    sol_r = solve_ivp(ode_iso, [0, t_sim], [0,0], args=('rafaga',), max_step=0.01)
    
    max_motor[mat] = np.max(np.abs(sol_m.y[0])) * 1000
    max_rafaga[mat] = np.max(np.abs(sol_r.y[0])) * 1000

max_comb_alu = np.max(np.abs(modal_results[mat1]["h_t"])) * 1000
max_comb_cf  = np.max(np.abs(modal_results[mat2]["h_t"])) * 1000

print(f"1. Frecuencias Naturales Fundamentales:")
print(f"   - {mat1}: ω1 = {modal_results[mat1]['omega1']:.1f} rad/s ({modal_results[mat1]['f1']:.1f} Hz)")
print(f"   - {mat2}: ω1 = {modal_results[mat2]['omega1']:.1f} rad/s ({modal_results[mat2]['f1']:.1f} Hz)")

print(f"\n2. Amplitudes Máximas de Desplazamiento ($x=L$):")
print(f"   - Bajo desbalance (Fm) : {mat1} = {max_motor[mat1]:.3f} mm | {mat2} = {max_motor[mat2]:.3f} mm")
print(f"   - Bajo ráfaga (Fg)     : {mat1} = {max_rafaga[mat1]:.3f} mm | {mat2} = {max_rafaga[mat2]:.3f} mm")
print(f"   - Excitación Combinada : {mat1} = {max_comb_alu:.3f} mm | {mat2} = {max_comb_cf:.3f} mm")

print(f"\n3. Diagnóstico de Resonancia:")
print(f"   - La frecuencia crítica de resonancia de la estructura base evaluada ocurre a {w1_res:.1f} rad/s.")
print(f"   - La perturbación del motor opera a {Omega} rad/s.")

print(f"\n4. Material Óptimo para el Ala:")
print(f"   Estructura Óptima: {mat2.upper()} ")

print("\n   Justificación Técnica:")
print(f"   El módulo de elasticidad (E) de la {mat2} es superior ({materials[mat2]['E']/1e9} GPa frente a {materials[mat1]['E']/1e9} GPa del aluminio),")
print(f"   mientras que su densidad (ρ) es drásticamente menor ({materials[mat2]['rho']} vs {materials[mat1]['rho']} kg/m³).")
print(f"   La relación Rigidez/Peso (E/ρ) rige el comportamiento vibratorio; la fibra de carbono")
print(f"   maximiza este cociente, elevando la frecuencia natural fundamental a {modal_results[mat2]['omega1']:.1f} rad/s.")
print(f"   Puesto que la perturbación armónica forzada ocurre a Ω = {Omega} rad/s, el uso de {mat2}")
print(f"   aleja significativamente el sistema de la resonancia (Ω << ω1), mitigando drásticamente")
print(f"   las amplitudes combinadas máximas a solo {max_comb_cf:.3f} mm, en contraste con los {max_comb_alu:.3f} mm del Aluminio.")
print("=" * 75)


print("\nGenerando figuras estáticas mejoradas...")

mat_names = list(materials.keys())
color_alu = materials[mat_names[0]]["color"]
color_cf  = materials[mat_names[1]]["color"]
COLORS    = [color_alu, color_cf]

# Estilo global académico
plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.25,
    "grid.linestyle":    "--",
    "figure.facecolor":  "white",
    "axes.facecolor":    "#F8F9FA",
    "xtick.labelsize":   10,
    "ytick.labelsize":   10,
})


# Calcular frecuencias naturales para los 3 primeros modos
# Raíces de la ecuación cos(βL)·cosh(βL) + 1 = 0

beta_L_roots = np.array([1.875104, 4.694091, 7.854757])   # Raíces exactas conocidas
frecuencias_3modos = {mat: [] for mat in mat_names}

for mat in mat_names:
    EI_mat  = materials[mat]["E"] * I
    m_p_mat = materials[mat]["rho"] * A
    for bL in beta_L_roots:
        b  = bL / L
        wn = (b**2) * np.sqrt(EI_mat / m_p_mat)
        frecuencias_3modos[mat].append(wn / (2 * np.pi))


# Barrido de resonancia para AMBOS materiales (Figura 3)
# Se replica el mismo procedimiento que el usado para el aluminio

resonance_sweep = {}
for mat in mat_names:
    w1_m  = modal_results[mat]["omega1"]
    M1_m  = modal_results[mat]["M1"]
    K1_m  = modal_results[mat]["K1"]
    Om_vec = np.linspace(0.3 * w1_m, 1.7 * w1_m, 80)
    amps_m = []
    for Om in Om_vec:
        def ode_sweep(t, y, _K=K1_m, _M=M1_m, _Om=Om):
            h, hdot = y
            Q = me * r * (_Om**2) * np.sin(_Om * t)
            return [hdot, (Q - _K * h) / _M]
        sol_sw = solve_ivp(ode_sweep, [0, 5.0], [0, 0], max_step=0.01)
        amps_m.append(np.max(np.abs(sol_sw.y[0][-200:])) * 1000)
    resonance_sweep[mat] = {"omega_vec": Om_vec, "amps": np.array(amps_m), "w1": w1_m}


# Figura 1 frecuencias naturales (3 modos, ambos materiales)

fig1, ax1 = plt.subplots(figsize=(9, 6))

modos  = np.arange(3)
width  = 0.32
labels = ['Modo 1', 'Modo 2', 'Modo 3']

f_alu = frecuencias_3modos[mat_names[0]]
f_cf  = frecuencias_3modos[mat_names[1]]

bar1 = ax1.bar(modos - width/2, f_alu, width,
               label=mat_names[0], color=color_alu, edgecolor='white', linewidth=0.8,
               alpha=0.92, zorder=3)
bar2 = ax1.bar(modos + width/2, f_cf,  width,
               label=mat_names[1], color=color_cf,  edgecolor='white', linewidth=0.8,
               alpha=0.92, zorder=3)

# Etiquetas con valor y ratio de mejora
for i, (h1, h2) in enumerate(zip(f_alu, f_cf)):
    ratio = h2 / h1
    ax1.text(modos[i] - width/2, h1 + max(f_cf)*0.015,
             f'{h1:.1f} Hz', ha='center', va='bottom', fontsize=9,
             fontweight='bold', color=color_alu)
    ax1.text(modos[i] + width/2, h2 + max(f_cf)*0.015,
             f'{h2:.1f} Hz', ha='center', va='bottom', fontsize=9,
             fontweight='bold', color=color_cf)
    # Flecha de comparación sobre cada par de barras
    ymax_pair = max(h1, h2) + max(f_cf) * 0.11
    ax1.annotate("", xy=(modos[i] + width/2, ymax_pair),
                 xytext=(modos[i] - width/2, ymax_pair),
                 arrowprops=dict(arrowstyle="<->", color='#555555', lw=1.2))
    ax1.text(modos[i], ymax_pair + max(f_cf)*0.015,
             f'×{ratio:.2f}', ha='center', va='bottom',
             fontsize=8.5, color='#333333', style='italic')

ax1.set_title("Frecuencias Naturales — Comparación por Material y Modo",
              fontsize=13, fontweight='bold', pad=14)
ax1.set_subtitle = None
ax1.text(0.5, -0.13,
         "La Fibra de Carbono (mayor E/ρ) desplaza todas las frecuencias hacia arriba,\n"
         "alejando la estructura de la frecuencia de excitación del motor (Ω = 80 rad/s ≈ 12.7 Hz).",
         ha='center', transform=ax1.transAxes, fontsize=9, style='italic', color='#444444')
ax1.set_ylabel("Frecuencia natural  $f_n$  [Hz]", fontsize=11)
ax1.set_xticks(modos)
ax1.set_xticklabels(labels, fontsize=11)
ax1.set_ylim(0, max(f_cf) * 1.30)
ax1.legend(fontsize=10, framealpha=0.9)
fig1.subplots_adjust(bottom=0.20)
fig1.savefig(os.path.join(output_dir, "natural_frequencies_comparison.png"),
             dpi=150, bbox_inches="tight")
plt.close(fig1)
print(" natural_frequencies_comparison.png")


# Figura 2 respuesta din'amica temporal(datos reales de modal_results)

t_vec = modal_results[mat_names[0]]["t"]
h_alu_mm = modal_results[mat_names[0]]["h_t"] * 1000
h_cf_mm  = modal_results[mat_names[1]]["h_t"] * 1000

fig2, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(11, 7),
                                       sharex=True, gridspec_kw={'hspace': 0.08})

for ax, h_mm, mat, color in [
    (ax_top, h_alu_mm, mat_names[0], color_alu),
    (ax_bot, h_cf_mm,  mat_names[1], color_cf)
]:
    # Zona de ráfaga
    ax.axvspan(0, Tg, color='#FFD700', alpha=0.18, label='Duración de la ráfaga $T_g$')
    # Señal
    ax.plot(t_vec, h_mm, color=color, lw=1.6, zorder=4)
    ax.axhline(0, color='#888888', lw=0.8, ls='--')
    # Amplitud máxima
    idx_pk = np.argmax(np.abs(h_mm))
    ax.annotate(f'Máx = {np.abs(h_mm[idx_pk]):.3f} mm',
                xy=(t_vec[idx_pk], h_mm[idx_pk]),
                xytext=(t_vec[idx_pk] + 0.08, h_mm[idx_pk] * 0.80),
                fontsize=9, fontweight='bold', color=color,
                arrowprops=dict(arrowstyle='->', color=color, lw=1.2),
                bbox=dict(boxstyle='round,pad=0.25', fc='white', ec=color, alpha=0.85))
    # Etiqueta de material
    ax.text(0.01, 0.88, mat, transform=ax.transAxes,
            fontsize=10, fontweight='bold', color=color,
            bbox=dict(boxstyle='round,pad=0.3', fc='white', ec=color, alpha=0.85))
    ax.set_ylabel("$w(L,t)$  [mm]", fontsize=10)
    y_lim = max(np.abs(h_mm)) * 1.45
    ax.set_ylim(-y_lim, y_lim)
    ax.legend(loc='upper right', fontsize=8.5, framealpha=0.85)

ax_bot.set_xlabel("Tiempo  $t$  [s]", fontsize=11)
fig2.suptitle("Respuesta Dinámica del Ala bajo Excitación Combinada\n"
              r"Motor ($F_m$) + Ráfaga ($F_g$)  —  Desplazamiento en la punta $x = L$",
              fontsize=12, fontweight='bold', y=1.01)
fig2.text(0.5, -0.04,
          "La zona amarilla indica la duración de la ráfaga ($T_g = 0.30$ s). "
          "La Fibra de Carbono oscila con mayor frecuencia y menor amplitud.",
          ha='center', fontsize=9, style='italic', color='#444444')
fig2.savefig(os.path.join(output_dir, "dynamic_response_comparison.png"),
             dpi=150, bbox_inches="tight")
plt.close(fig2)
print(" dynamic_response_comparison.png")

# Figura 3 curvas de resonancia (ambos materiales, eje normalizado Ω/ω₁)

fig3, ax3 = plt.subplots(figsize=(11, 6))

# Zona de peligro: 0.85 ≤ Ω/ω₁ ≤ 1.15
ax3.axvspan(0.85, 1.15, color='#FF4444', alpha=0.10, label='Zona de resonancia peligrosa')

for mat, color in zip(mat_names, COLORS):
    w1_m    = resonance_sweep[mat]["w1"]
    Om_norm = resonance_sweep[mat]["omega_vec"] / w1_m
    amps    = resonance_sweep[mat]["amps"]
    idx_pk  = np.argmax(amps)

    ax3.plot(Om_norm, amps, color=color, lw=2.2, label=mat, zorder=4)
    # Línea de la frecuencia natural
    ax3.axvline(1.0, color=color, lw=1.0, ls=':', alpha=0.6)
    # Punto de pico
    ax3.scatter(Om_norm[idx_pk], amps[idx_pk], color=color,
                s=80, zorder=6, edgecolors='black', linewidths=0.8)
    # Anotación del pico
    offset_x = 0.05 if Om_norm[idx_pk] < 1.4 else -0.25
    ax3.annotate(
        f'Pico: {amps[idx_pk]:.2f} mm\n$\\omega_1$={w1_m:.0f} rad/s',
        xy=(Om_norm[idx_pk], amps[idx_pk]),
        xytext=(Om_norm[idx_pk] + offset_x, amps[idx_pk] * 0.72),
        fontsize=9, fontweight='bold', color=color,
        arrowprops=dict(arrowstyle='->', color=color, lw=1.2),
        bbox=dict(boxstyle='round,pad=0.3', fc='white', ec=color, alpha=0.88))

# Marcar la frecuencia del motor normalizada para cada material
for mat, color, ls in zip(mat_names, COLORS, ['--', '-.']):
    w1_m = resonance_sweep[mat]["w1"]
    Omega_norm_motor = Omega / w1_m
    ax3.axvline(Omega_norm_motor, color=color, lw=1.3, ls=ls, alpha=0.75,
                label=f'$\\Omega_{{motor}}$ / $\\omega_{{1}}$ ({mat.split()[0]}) = {Omega_norm_motor:.2f}')

ax3.set_xlabel(r"Frecuencia de excitación normalizada  $\Omega / \omega_1$", fontsize=11)
ax3.set_ylabel("Amplitud máxima  [mm]", fontsize=11)
ax3.set_title("Curvas de Resonancia — Respuesta en Amplitud vs Frecuencia Normalizada",
              fontsize=13, fontweight='bold', pad=12)
ax3.text(0.5, -0.15,
         "El eje normalizado Ω/ω₁ permite comparar ambos materiales en la misma escala. "
         "Cuanto más lejos de 1.0, menor el riesgo de resonancia.",
         ha='center', transform=ax3.transAxes, fontsize=9, style='italic', color='#444444')
ax3.legend(fontsize=9, framealpha=0.92, loc='upper right')
ax3.set_xlim(0.28, 1.75)
fig3.subplots_adjust(bottom=0.22)
fig3.savefig(os.path.join(output_dir, "resonance_curves.png"),
             dpi=150, bbox_inches="tight")
plt.close(fig3)
print("  [✓] resonance_curves.png")


# Figura 4 — Amplitud Máxima (motor + ráfaga + combinada)

fig4, ax4 = plt.subplots(figsize=(9, 6))

categorias  = ['Desbalance\ndel motor $F_m$', 'Ráfaga\nde viento $F_g$', 'Excitación\nCombinada']
vals_alu    = [max_motor[mat_names[0]], max_rafaga[mat_names[0]], max_comb_alu]
vals_cf     = [max_motor[mat_names[1]], max_rafaga[mat_names[1]], max_comb_cf]

x4     = np.arange(len(categorias))
width4 = 0.32

bars_a = ax4.bar(x4 - width4/2, vals_alu, width4,
                 label=mat_names[0], color=color_alu, alpha=0.92,
                 edgecolor='white', zorder=3)
bars_c = ax4.bar(x4 + width4/2, vals_cf,  width4,
                 label=mat_names[1], color=color_cf,  alpha=0.92,
                 edgecolor='white', zorder=3)

y_max4 = max(vals_alu + vals_cf) * 1.35
for bars, vals, color in [(bars_a, vals_alu, color_alu), (bars_c, vals_cf, color_cf)]:
    for rect, val in zip(bars, vals):
        ax4.text(rect.get_x() + rect.get_width() / 2, val + y_max4 * 0.01,
                 f'{val:.3f}', ha='center', va='bottom',
                 fontsize=9, fontweight='bold', color=color)

# Reducción porcentual combinada
reduc = (max_comb_alu - max_comb_cf) / max_comb_alu * 100
ax4.annotate(
    f'−{reduc:.0f}%\nreducción',
    xy=(x4[-1] + width4/2, max_comb_cf),
    xytext=(x4[-1] + width4/2 + 0.38, max_comb_cf + y_max4 * 0.06),
    fontsize=10, fontweight='bold', color='#AA0000',
    arrowprops=dict(arrowstyle='->', color='#AA0000', lw=1.3),
    bbox=dict(boxstyle='round,pad=0.3', fc='#FFF0F0', ec='#AA0000', alpha=0.9))

ax4.set_xticks(x4)
ax4.set_xticklabels(categorias, fontsize=10)
ax4.set_ylabel("Desplazamiento máximo  [mm]", fontsize=11)
ax4.set_ylim(0, y_max4)
ax4.set_title("Comparación de Amplitud Máxima por Tipo de Excitación",
              fontsize=13, fontweight='bold', pad=12)
ax4.text(0.5, -0.13,
         "La Fibra de Carbono reduce la vibración combinada en la punta del ala. "
         "Menor amplitud = menor fatiga estructural.",
         ha='center', transform=ax4.transAxes, fontsize=9, style='italic', color='#444444')
ax4.legend(fontsize=10, framealpha=0.9)
fig4.subplots_adjust(bottom=0.20)
fig4.savefig(os.path.join(output_dir, "maximum_amplitude_comparison.png"),
             dpi=150, bbox_inches="tight")
plt.close(fig4)
print("  [✓] maximum_amplitude_comparison.png")


# Figura 5 — dashboard ejecutivo  (2×2 resumen visual)

fig5 = plt.figure(figsize=(14, 9))
fig5.patch.set_facecolor('white')

gs = fig5.add_gridspec(2, 2, hspace=0.42, wspace=0.38,
                        left=0.08, right=0.96, top=0.88, bottom=0.10)
ax_a = fig5.add_subplot(gs[0, 0])   # Frecuencias modo 1
ax_b = fig5.add_subplot(gs[0, 1])   # Rigidez específica E/ρ
ax_c = fig5.add_subplot(gs[1, 0])   # Amplitud combinada
ax_d = fig5.add_subplot(gs[1, 1])   # Margen de resonancia

fig5.suptitle("Dashboard Ejecutivo — Análisis Aeroelástico de Ala en Voladizo\n"
              "Euler-Bernoulli · NACA 0012 · L = 1 m",
              fontsize=14, fontweight='bold', y=0.96)

# — Panel A: Frecuencia natural modo 1 —
f1_vals = [modal_results[m]["f1"] for m in mat_names]
barsA = ax_a.bar(mat_names, f1_vals, color=COLORS, edgecolor='white', width=0.5, alpha=0.92)
for rect, val in zip(barsA, f1_vals):
    ax_a.text(rect.get_x() + rect.get_width()/2, val + max(f1_vals)*0.02,
              f'{val:.1f} Hz', ha='center', va='bottom', fontsize=10, fontweight='bold')
ax_a.set_title("Frecuencia Natural — Modo 1", fontsize=10, fontweight='bold')
ax_a.set_ylabel("$f_1$ [Hz]", fontsize=9)
ax_a.set_ylim(0, max(f1_vals) * 1.28)
ax_a.tick_params(axis='x', labelsize=9)

# — Panel B: Rigidez específica —
stiff = [materials[m]["E"] / materials[m]["rho"] / 1e6 for m in mat_names]   # MJ·m/kg
barsB = ax_b.bar(mat_names, stiff, color=COLORS, edgecolor='white', width=0.5, alpha=0.92)
for rect, val in zip(barsB, stiff):
    ax_b.text(rect.get_x() + rect.get_width()/2, val + max(stiff)*0.02,
              f'{val:.1f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
ax_b.set_title("Rigidez Específica  $E/\\rho$", fontsize=10, fontweight='bold')
ax_b.set_ylabel("$E/\\rho$  [MJ·m/kg]", fontsize=9)
ax_b.set_ylim(0, max(stiff) * 1.28)
ax_b.tick_params(axis='x', labelsize=9)

# — Panel C: Amplitud combinada —
amp_vals = [max_comb_alu, max_comb_cf]
barsC = ax_c.bar(mat_names, amp_vals, color=COLORS, edgecolor='white', width=0.5, alpha=0.92)
for rect, val in zip(barsC, amp_vals):
    ax_c.text(rect.get_x() + rect.get_width()/2, val + max(amp_vals)*0.02,
              f'{val:.3f} mm', ha='center', va='bottom', fontsize=10, fontweight='bold')
reduc_d = (amp_vals[0] - amp_vals[1]) / amp_vals[0] * 100
ax_c.text(0.98, 0.92, f'−{reduc_d:.0f}% vibración',
          transform=ax_c.transAxes, ha='right', fontsize=9,
          fontweight='bold', color='#AA0000',
          bbox=dict(boxstyle='round', fc='#FFF0F0', ec='#AA0000', alpha=0.9))
ax_c.set_title("Amplitud Máxima Combinada", fontsize=10, fontweight='bold')
ax_c.set_ylabel("$w(L,t)_{max}$  [mm]", fontsize=9)
ax_c.set_ylim(0, max(amp_vals) * 1.35)
ax_c.tick_params(axis='x', labelsize=9)

# — Panel D: Margen de resonancia Ω/ω₁ —
margins = [Omega / modal_results[m]["omega1"] for m in mat_names]
barsD = ax_d.bar(mat_names, margins, color=COLORS, edgecolor='white', width=0.5, alpha=0.92)
ax_d.axhline(1.0, color='#CC0000', lw=1.5, ls='--', label='Resonancia (Ω/ω₁ = 1)')
ax_d.axhspan(0.85, 1.15, color='#FF4444', alpha=0.10)
for rect, val in zip(barsD, margins):
    ax_d.text(rect.get_x() + rect.get_width()/2, val + 0.01,
              f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
ax_d.set_title("Margen de Resonancia  $\\Omega/\\omega_1$", fontsize=10, fontweight='bold')
ax_d.set_ylabel("$\\Omega_{motor}/\\omega_1$  [adim.]", fontsize=9)
ax_d.set_ylim(0, max(margins) * 1.35)
ax_d.legend(fontsize=8, framealpha=0.9)
ax_d.tick_params(axis='x', labelsize=9)
ax_d.text(0.5, -0.18,
          "Valores << 1 indican operación lejos de la resonancia (seguro).",
          ha='center', transform=ax_d.transAxes,
          fontsize=8, style='italic', color='#555555')

fig5.text(0.5, 0.02,
          " Material recomendado: FIBRA DE CARBONO  —  Justificación: "
          "Mayor rigidez específica · Menor amplitud · Mayor margen de resonancia",
          ha='center', fontsize=10, fontweight='bold', color='white',
          bbox=dict(boxstyle='round,pad=0.5', fc='#2E7D32', ec='#1B5E20', alpha=0.92))

fig5.savefig(os.path.join(output_dir, "executive_dashboard.png"),
             dpi=150, bbox_inches="tight")
plt.close(fig5)
print("executive_dashboard.png")

print("\nTodas las figuras estáticas generadas en la carpeta 'outputs':")
print("  1. natural_frequencies_comparison.png")
print("  2. dynamic_response_comparison.png")
print("  3. resonance_curves.png")
print("  4. maximum_amplitude_comparison.png")
print("  5. executive_dashboard.png")