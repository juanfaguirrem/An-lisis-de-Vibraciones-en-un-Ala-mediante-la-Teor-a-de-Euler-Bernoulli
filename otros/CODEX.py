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
# =============================================================================
print("Generando Animación 1 (Comparación Física Rigurosa)...")

fig1, (ax_alu, ax_cf, ax_time) = plt.subplots(3, 1, figsize=(10, 8), gridspec_kw={'height_ratios': [1, 1, 1.5]})
fig1.suptitle("Comparación Dinámica del Ala Bajo Excitación Real\nSolución Modal $w(x,t) = X_1(x)h_1(t)$", fontweight="bold")
fig1.subplots_adjust(hspace=0.4)

mat_keys = list(materials.keys())

# Configurar Ejes Espaciales (Escalas idénticas OBLIGATORIAS)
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

# =============================================================================
# 7. ANÁLISIS Y ANIMACIÓN 2: RESONANCIA MATEMÁTICA
# Variación de excitación armónica Ω entre 0.5ω1 y 1.5ω1
# =============================================================================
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
    
    # Resolvemos un tiempo más largo para asegurar que se estabilice el pico armónico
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

# =============================================================================
# 8. ANÁLISIS AUTOMÁTICO DE SUSTENTACIÓN Y JUSTIFICACIÓN
# =============================================================================
print("\n" + "=" * 70)
print("  REPORTE TÉCNICO AUTOMÁTICO DE DECISIÓN AEROELÁSTICA")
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

print(f"\n4. VEREDICTO DE MATERIAL RECOMENDADO:")
print(f"   >>> ESTRUCTURA ÓPTIMA: {mat2.upper()} <<<")

print("\n   [JUSTIFICACIÓN FISICOMATEMÁTICA]")
print(f"   El módulo de elasticidad (E) de la {mat2} es superior ({materials[mat2]['E']/1e9} GPa frente a {materials[mat1]['E']/1e9} GPa del aluminio),")
print(f"   mientras que su densidad (ρ) es drásticamente menor ({materials[mat2]['rho']} vs {materials[mat1]['rho']} kg/m³).")
print(f"   La relación Rigidez/Peso (E/ρ) rige el comportamiento vibratorio; la fibra de carbono")
print(f"   maximiza este cociente, elevando la frecuencia natural fundamental a {modal_results[mat2]['omega1']:.1f} rad/s.")
print(f"   Puesto que la perturbación armónica forzada ocurre a Ω = {Omega} rad/s, el uso de {mat2}")
print(f"   aleja significativamente el sistema de la resonancia (Ω << ω1), mitigando drásticamente")
print(f"   las amplitudes combinadas máximas a solo {max_comb_cf:.3f} mm, en contraste con los {max_comb_alu:.3f} mm del Aluminio.")
print("=" * 75)
