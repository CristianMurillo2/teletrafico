import heapq
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

from punto1 import calcular_ic95, resolver_ctmc


class SimuladorOrbita:
    def __init__(self, N, lam, mu, nu, theta=0.0, con_renuncia=False, T=1440.0, seed=None):
        self.N = N
        self.lam = lam
        self.mu = mu
        self.nu = nu
        self.theta = theta
        self.con_renuncia = con_renuncia
        self.T = T
        self.rng = np.random.default_rng(seed)

    def ejecutar(self):
        t = 0.0
        ultimo_t = 0.0
        servidores_ocupados = 0
        orbita = {}
        next_uid = 1

        SALIDA = 0
        REINTENTO = 1
        RENUNCIA = 2
        LLEGADA = 3
        eventos = []

        t_primera = self.rng.exponential(1.0 / self.lam)
        if t_primera <= self.T:
            heapq.heappush(eventos, (t_primera, LLEGADA, next_uid))
            next_uid += 1

        generadas = 0
        cursadas = 0
        enviadas_orbita = 0
        renunciaron = 0
        duracion_total_atenciones = 0.0
        tiempos_orbita = []
        tiempos_sistema = []

        area_servidores = 0.0
        area_orbita = 0.0
        tiempo_ocupado_total = 0.0
        tiempo_por_estado = {}

        hist_t = [0.0]
        hist_serv = [0]
        hist_orb = [0]

        def actualizar_estadisticas(nuevo_t):
            nonlocal area_servidores, area_orbita, tiempo_ocupado_total
            dt = nuevo_t - ultimo_t
            if dt > 0:
                estado_actual = (servidores_ocupados, len(orbita))
                tiempo_por_estado[estado_actual] = tiempo_por_estado.get(estado_actual, 0.0) + dt
                area_servidores += servidores_ocupados * dt
                area_orbita += len(orbita) * dt
                if servidores_ocupados == self.N:
                    tiempo_ocupado_total += dt

        while eventos:
            t_ev, tipo, uid = heapq.heappop(eventos)
            if t_ev > self.T:
                break

            actualizar_estadisticas(t_ev)
            t = t_ev
            ultimo_t = t

            if tipo == SALIDA:
                servidores_ocupados -= 1

            elif tipo == LLEGADA:
                generadas += 1
                dt_sig = self.rng.exponential(1.0 / self.lam)
                if t + dt_sig <= self.T:
                    heapq.heappush(eventos, (t + dt_sig, LLEGADA, next_uid))
                    next_uid += 1

                if servidores_ocupados < self.N:
                    servidores_ocupados += 1
                    cursadas += 1
                    t_serv = self.rng.exponential(1.0 / self.mu)
                    duracion_total_atenciones += t_serv
                    tiempos_orbita.append(0.0)
                    tiempos_sistema.append(t_serv)
                    heapq.heappush(eventos, (t + t_serv, SALIDA, uid))
                else:
                    enviadas_orbita += 1
                    orbita[uid] = t
                    dt_reint = self.rng.exponential(1.0 / self.nu)
                    if t + dt_reint <= self.T:
                        heapq.heappush(eventos, (t + dt_reint, REINTENTO, uid))
                    if self.con_renuncia and self.theta > 0:
                        dt_ren = self.rng.exponential(1.0 / self.theta)
                        if t + dt_ren <= self.T:
                            heapq.heappush(eventos, (t + dt_ren, RENUNCIA, uid))

            elif tipo == REINTENTO:
                if uid in orbita:
                    if servidores_ocupados < self.N:
                        t_llegada = orbita.pop(uid)
                        servidores_ocupados += 1
                        cursadas += 1
                        t_serv = self.rng.exponential(1.0 / self.mu)
                        duracion_total_atenciones += t_serv
                        t_en_orb = t - t_llegada
                        tiempos_orbita.append(t_en_orb)
                        tiempos_sistema.append(t_en_orb + t_serv)
                        heapq.heappush(eventos, (t + t_serv, SALIDA, uid))
                    else:
                        dt_reint = self.rng.exponential(1.0 / self.nu)
                        if t + dt_reint <= self.T:
                            heapq.heappush(eventos, (t + dt_reint, REINTENTO, uid))

            elif tipo == RENUNCIA:
                if uid in orbita:
                    t_llegada = orbita.pop(uid)
                    renunciaron += 1
                    t_en_orb = t - t_llegada
                    tiempos_orbita.append(t_en_orb)
                    tiempos_sistema.append(t_en_orb)

            hist_t.append(t)
            hist_serv.append(servidores_ocupados)
            hist_orb.append(len(orbita))

        actualizar_estadisticas(self.T)
        hist_t.append(self.T)
        hist_serv.append(servidores_ocupados)
        hist_orb.append(len(orbita))

        trafico_cursado = area_servidores / self.T
        t_serv_medio = (duracion_total_atenciones / cursadas) if cursadas > 0 else (1.0 / self.mu)
        trafico_ofrecido = (generadas * t_serv_medio) / self.T

        return {
            'generadas': generadas,
            'cursadas': cursadas,
            'enviadas_orbita': enviadas_orbita,
            'renunciaron': renunciaron,
            'orbita_final': len(orbita),
            'trafico_ofrecido': trafico_ofrecido,
            'trafico_cursado': trafico_cursado,
            'tiempo_ocupado_total': tiempo_ocupado_total,
            'prob_ocupado_total': tiempo_ocupado_total / self.T,
            'duracion_total_atenciones': duracion_total_atenciones,
            'usuarios_medios_orbita': area_orbita / self.T,
            'tiempo_medio_orbita': np.mean(tiempos_orbita) if tiempos_orbita else 0.0,
            'tiempo_medio_sistema': np.mean(tiempos_sistema) if tiempos_sistema else 0.0,
            'fraccion_renuncia': (renunciaron / generadas) if generadas > 0 else 0.0,
            'dist_estados': {k: v / self.T for k, v in tiempo_por_estado.items()},
            'historial': (hist_t, hist_serv, hist_orb)
        }


def resolver_ctmc_orbita(lam, mu, nu, N, M, theta=0.0, con_renuncia=False):
    estados = [(i, n) for i in range(N + 1) for n in range(M + 1)]
    idx_map = {est: idx for idx, est in enumerate(estados)}
    num_estados = len(estados)

    Q = np.zeros((num_estados, num_estados))
    tasa_ren = theta if con_renuncia else 0.0

    for idx, (i, n) in enumerate(estados):
        if i < N:
            j = idx_map[(i + 1, n)]
            Q[idx, j] += lam
        elif n < M:
            j = idx_map[(i, n + 1)]
            Q[idx, j] += lam

        if i > 0:
            j = idx_map[(i - 1, n)]
            Q[idx, j] += i * mu

        if n > 0 and i < N:
            j = idx_map[(i + 1, n - 1)]
            Q[idx, j] += n * nu

        if n > 0 and tasa_ren > 0:
            j = idx_map[(i, n - 1)]
            Q[idx, j] += n * tasa_ren

        Q[idx, idx] = -np.sum(Q[idx, :])

    A = Q.T.copy()
    A[-1, :] = 1.0
    b = np.zeros(num_estados)
    b[-1] = 1.0

    pi = np.linalg.solve(A, b)

    usuarios_medios_orbita = sum(n * pi[idx] for idx, (i, n) in enumerate(estados))
    prob_ocupado_total = sum(pi[idx] for idx, (i, n) in enumerate(estados) if i == N)
    tasa_efectiva_renuncia = sum(n * tasa_ren * pi[idx] for idx, (i, n) in enumerate(estados))
    fraccion_renuncia = tasa_efectiva_renuncia / lam
    prob_truncacion_M = sum(pi[idx] for idx, (i, n) in enumerate(estados) if n == M)

    return Q, pi, {
        'usuarios_medios_orbita': usuarios_medios_orbita,
        'prob_ocupado_total': prob_ocupado_total,
        'fraccion_renuncia': fraccion_renuncia,
        'prob_truncacion_M': prob_truncacion_M
    }


def formula_un_servidor_sin_renuncia(lam, mu, nu):
    rho = lam / mu
    return (rho ** 2) / (1.0 - rho) * (1.0 + mu / nu)


def generar_graficas_orbita(lam, mu, nu, theta, N, T=120.0):
    sim_sin = SimuladorOrbita(N, lam, mu, nu, con_renuncia=False, T=T, seed=42).ejecutar()
    sim_con = SimuladorOrbita(N, lam, mu, nu, theta=theta, con_renuncia=True, T=T, seed=42).ejecutar()

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))

    t1, s1, o1 = sim_sin['historial']
    axes[0].step(t1, s1, where='post', label='Servidores ocupados', color='#1f77b4')
    axes[0].step(t1, o1, where='post', label='Usuarios en órbita', color='#d62728')
    axes[0].set_title('Sistema con Órbita - Sin Renuncia')
    axes[0].set_xlabel('Tiempo (min)')
    axes[0].set_ylabel('Usuarios')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    t2, s2, o2 = sim_con['historial']
    axes[1].step(t2, s2, where='post', label='Servidores ocupados', color='#2ca02c')
    axes[1].step(t2, o2, where='post', label='Usuarios en órbita', color='#ff7f0e')
    axes[1].set_title(f'Sistema con Órbita - Con Renuncia (θ={theta})')
    axes[1].set_xlabel('Tiempo (min)')
    axes[1].set_ylabel('Usuarios')
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('graficas_evolucion_orbita.png', dpi=150)
    plt.close()
    print("[OK] Gráfica guardada: graficas_evolucion_orbita.png\n")


def experimento_efecto_reintento(lam, mu, N):
    print("=== 3. EFECTO DE LA TASA DE REINTENTO nu (0.1*mu a 10*mu) ===")
    factores = np.geomspace(0.1, 10.0, 10)
    nus = factores * mu

    orb_teo_sin = []
    orb_sim_sin = []
    ic_inf_sin = []
    ic_sup_sin = []

    for nu_val in nus:
        _, _, teo = resolver_ctmc_orbita(lam, mu, nu_val, N, M=60, con_renuncia=False)
        orb_teo_sin.append(teo['usuarios_medios_orbita'])

        muestras = [SimuladorOrbita(N, lam, mu, nu_val, con_renuncia=False, T=1440, seed=s).ejecutar()['usuarios_medios_orbita'] for s in range(30)]
        media = np.mean(muestras)
        sem = stats.sem(muestras)
        inf, sup = stats.t.interval(0.95, df=29, loc=media, scale=sem)
        orb_sim_sin.append(media)
        ic_inf_sin.append(inf)
        ic_sup_sin.append(sup)
        print(f"nu = {nu_val:.4f} ({nu_val/mu:5.2f}*mu) | Teórico L_orb = {teo['usuarios_medios_orbita']:.4f} | Simulado = {media:.4f} [{inf:.4f}, {sup:.4f}]")

    _, _, teo_erlang_c = resolver_ctmc(lam, mu, N, modo='erlang_c', K=60)
    lq_erlang_c = teo_erlang_c['longitud_media_cola']

    plt.figure(figsize=(8.5, 5))
    plt.plot(factores, orb_teo_sin, 'o-', label='Teórico CTMC (Órbita sin renuncia)', color='#1f77b4')
    plt.errorbar(factores, orb_sim_sin, yerr=[np.array(orb_sim_sin)-np.array(ic_inf_sin), np.array(ic_sup_sin)-np.array(orb_sim_sin)],
                 fmt='s', capsize=4, label='Simulado (30 corridas, IC 95%)', color='#e74c3c')
    plt.axhline(lq_erlang_c, color='#2ca02c', linestyle='--', label=f'Límite Erlang-C (ν → ∞): Lq = {lq_erlang_c:.2f}')
    plt.xscale('log')
    plt.title('Usuarios Medios en Órbita vs Tasa de Reintento (Grupo 10)')
    plt.xlabel('Relación ν / μ (escala logarítmica)')
    plt.ylabel('Número medio de usuarios en órbita')
    plt.legend()
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig('efecto_tasa_reintento.png', dpi=150)
    plt.close()
    print("[OK] Gráfica guardada: efecto_tasa_reintento.png")


if __name__ == "__main__":
    LAM = 0.60
    MU = 0.25
    N = 3
    NU = 0.60
    THETA = 0.05

    generar_graficas_orbita(LAM, MU, NU, THETA, N, T=120.0)

    print("=== 1. VALIDACIÓN CASO 1 SERVIDOR SIN RENUNCIA (N=1, lam=0.15, mu=0.25, nu=0.60) ===")
    l_teo_1srv = formula_un_servidor_sin_renuncia(0.15, MU, NU)
    sim_1srv = [SimuladorOrbita(1, 0.15, MU, NU, con_renuncia=False, T=2880, seed=s).ejecutar()['usuarios_medios_orbita'] for s in range(30)]
    calcular_ic95(sim_1srv, l_teo_1srv, "Usuarios medios en órbita (N=1, sin renuncia)")
    print()

    print("=== 2. MODELO CTMC BIDIMENSIONAL (i, n) VS SIMULACIÓN GRUPO 10 ===")
    _, _, teo_sin = resolver_ctmc_orbita(LAM, MU, NU, N, M=50, con_renuncia=False)
    res_sin = [SimuladorOrbita(N, LAM, MU, NU, con_renuncia=False, T=1440, seed=s).ejecutar() for s in range(30)]

    print("--- Caso A: Órbita sin renuncia ---")
    calcular_ic95([r['usuarios_medios_orbita'] for r in res_sin], teo_sin['usuarios_medios_orbita'], "Usuarios medios en órbita")
    calcular_ic95([r['prob_ocupado_total'] for r in res_sin], teo_sin['prob_ocupado_total'], "Probabilidad servidores ocupados")
    print(f"  (Justificación truncación M=50: P(n=50) = {teo_sin['prob_truncacion_M']:.2e})\n")

    _, _, teo_con = resolver_ctmc_orbita(LAM, MU, NU, N, M=40, theta=THETA, con_renuncia=True)
    res_con = [SimuladorOrbita(N, LAM, MU, NU, theta=THETA, con_renuncia=True, T=1440, seed=s).ejecutar() for s in range(30)]

    print(f"--- Caso B: Órbita con renuncia (theta = {THETA}) ---")
    calcular_ic95([r['usuarios_medios_orbita'] for r in res_con], teo_con['usuarios_medios_orbita'], "Usuarios medios en órbita")
    calcular_ic95([r['prob_ocupado_total'] for r in res_con], teo_con['prob_ocupado_total'], "Probabilidad servidores ocupados")
    calcular_ic95([r['fraccion_renuncia'] for r in res_con], teo_con['fraccion_renuncia'], "Fracción de usuarios que renuncian")
    print(f"  (Justificación truncación M=40: P(n=40) = {teo_con['prob_truncacion_M']:.2e})\n")

    experimento_efecto_reintento(LAM, MU, N)