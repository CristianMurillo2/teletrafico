import heapq
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

from punto1 import SimuladorTeletrafico, resolver_ctmc, calcular_ic95


class SimuladorFuentesFinitas:
    def __init__(self, N, K_fuentes, alpha, mu, T=1440.0, seed=None):
        self.N = N
        self.K = K_fuentes
        self.alpha = alpha
        self.mu = mu
        self.T = T
        self.rng = np.random.default_rng(seed)

    def ejecutar(self):
        t = 0.0
        ultimo_t = 0.0
        servidores_ocupados = 0

        SALIDA = 0
        LLEGADA = 1
        eventos = []

        t_primera = self.rng.exponential(1.0 / (self.K * self.alpha))
        if t_primera <= self.T:
            heapq.heappush(eventos, (t_primera, LLEGADA))

        generadas = 0
        rechazadas = 0
        tiempo_bloqueado = 0.0

        while eventos:
            t_ev, tipo = heapq.heappop(eventos)
            if t_ev > self.T:
                break

            dt = t_ev - ultimo_t
            if servidores_ocupados == self.N:
                tiempo_bloqueado += dt

            t = t_ev
            ultimo_t = t

            if tipo == SALIDA:
                servidores_ocupados -= 1
                eventos = [ev for ev in eventos if ev[1] != LLEGADA]
                heapq.heapify(eventos)
                fuentes_libres = self.K - servidores_ocupados
                if fuentes_libres > 0:
                    dt_sig = self.rng.exponential(1.0 / (fuentes_libres * self.alpha))
                    if t + dt_sig <= self.T:
                        heapq.heappush(eventos, (t + dt_sig, LLEGADA))

            elif tipo == LLEGADA:
                generadas += 1
                if servidores_ocupados < self.N:
                    servidores_ocupados += 1
                    t_serv = self.rng.exponential(1.0 / self.mu)
                    heapq.heappush(eventos, (t + t_serv, SALIDA))
                else:
                    rechazadas += 1

                fuentes_libres = self.K - servidores_ocupados
                if fuentes_libres > 0:
                    dt_sig = self.rng.exponential(1.0 / (fuentes_libres * self.alpha))
                    if t + dt_sig <= self.T:
                        heapq.heappush(eventos, (t + dt_sig, LLEGADA))

        if servidores_ocupados == self.N:
            tiempo_bloqueado += (self.T - ultimo_t)

        congestion_tiempo = tiempo_bloqueado / self.T
        congestion_llamada = (rechazadas / generadas) if generadas > 0 else 0.0

        return {
            'congestion_tiempo': congestion_tiempo,
            'congestion_llamada': congestion_llamada
        }


def generar_graficas_base(lam, mu, N, T=120.0):
    sim_b = SimuladorTeletrafico(N=N, modo='erlang_b', lam=lam, mu=mu, T=T, seed=42).ejecutar()
    sim_c = SimuladorTeletrafico(N=N, modo='erlang_c', lam=lam, mu=mu, T=1440.0, seed=42).ejecutar()

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    t_b, serv_b, _ = sim_b['historial']
    axes[0].step(t_b, serv_b, where='post', color='#1f77b4', linewidth=1.2)
    axes[0].axhline(N, color='red', linestyle='--', label=f'Capacidad N={N}')
    axes[0].set_title('Evolución Ocupación - Erlang-B')
    axes[0].set_xlabel('Tiempo (min)')
    axes[0].set_ylabel('Servidores ocupados')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    t_c, serv_c, cola_c = sim_c['historial']
    idx_t = [i for i, val in enumerate(t_c) if val <= T]
    axes[1].step([t_c[i] for i in idx_t], [serv_c[i] for i in idx_t], where='post', label='Servidores', color='#2ca02c')
    axes[1].step([t_c[i] for i in idx_t], [cola_c[i] for i in idx_t], where='post', label='Cola', color='#ff7f0e')
    axes[1].set_title('Evolución Servidores y Cola - Erlang-C')
    axes[1].set_xlabel('Tiempo (min)')
    axes[1].set_ylabel('Usuarios')
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    _, pi_c, _ = resolver_ctmc(lam, mu, N, modo='erlang_c', K=30)
    estados = np.arange(15)
    prob_teo = pi_c[:15]
    prob_sim = [sim_c['dist_estados'].get(i, 0.0) for i in estados]

    ancho = 0.38
    axes[2].bar(estados - ancho/2, prob_teo, width=ancho, label='Teórico CTMC (π)', color='#34495e')
    axes[2].bar(estados + ancho/2, prob_sim, width=ancho, label='Simulado (T=1440 min)', color='#e74c3c', alpha=0.85)
    axes[2].set_title('Distribución de Estados: CTMC vs Simulación')
    axes[2].set_xlabel('Estado i (usuarios en sistema)')
    axes[2].set_ylabel('Probabilidad / Fracción de tiempo')
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('graficas_ctmc_y_evolucion.png', dpi=150)
    plt.close()
    print("[OK] Gráfica guardada: graficas_ctmc_y_evolucion.png\n")


def experimento_validacion():
    print("=== 3. VALIDACIÓN CON 5 COMBINACIONES Y EFECTO DEL NÚMERO DE CORRIDAS ===")
    combinaciones = [
        (0.60, 0.25, 3),
        (1.00, 0.25, 5),
        (1.50, 0.50, 4),
        (2.00, 0.40, 6),
        (3.00, 0.50, 8)
    ]
    for lam, mu, N in combinaciones:
        _, _, teo_b = resolver_ctmc(lam, mu, N, modo='erlang_b')
        res_30 = [SimuladorTeletrafico(N, 'erlang_b', lam, mu, T=1440, seed=s).ejecutar()['congestion_llamada'] for s in range(30)]
        calcular_ic95(res_30, teo_b['prob_bloqueo'], f"Erlang-B (lam={lam}, mu={mu}, N={N})")

    print("\n--- Efecto del número de corridas en el ancho del IC 95% (Grupo 10: lam=0.60, mu=0.25, N=3) ---")
    for n_corr in [10, 30, 100]:
        muestras = [SimuladorTeletrafico(3, 'erlang_b', 0.60, 0.25, T=1440, seed=s).ejecutar()['congestion_llamada'] for s in range(n_corr)]
        sem = stats.sem(muestras)
        ic_inf, ic_sup = stats.t.interval(0.95, df=n_corr-1, loc=np.mean(muestras), scale=sem)
        print(f"Corridas = {n_corr:3d} -> Ancho IC 95% = {ic_sup - ic_inf:.5f}")
    print()


def experimento_regimen_transitorio():
    print("=== 4. RÉGIMEN TRANSITORIO (SESGO DE ARRANQUE EN VACÍO) ===")
    N, mu = 3, 0.25
    for rho in [0.5, 0.8, 0.95]:
        lam = rho * N * mu
        _, _, teo_c = resolver_ctmc(lam, mu, N, modo='erlang_c', K=200)
        print(f"\nFactor de utilización rho = {rho} (lam={lam:.4f}, Teórico Wq = {teo_c['espera_media']:.4f} min):")
        for horas in [1, 4, 24]:
            T_min = horas * 60.0
            sin_w = [SimuladorTeletrafico(N, 'erlang_c', lam, mu, T=T_min, seed=s, warmup=0).ejecutar()['espera_media'] for s in range(30)]
            con_w = [SimuladorTeletrafico(N, 'erlang_c', lam, mu, T=T_min, seed=s, warmup=T_min*0.2).ejecutar()['espera_media'] for s in range(30)]
            print(f"  T = {horas:2d}h | Sin warmup: {np.mean(sin_w):.4f} min | Con warmup (20%): {np.mean(con_w):.4f} min")
    print()


def experimento_insensibilidad(lam=0.60, mu=0.25, N=3):
    print("=== 5. INSENSIBILIDAD (EXPONENCIAL VS DETERMINÍSTICA VS HIPEREXPONENCIAL CV=2) ===")
    for dist in ['exponencial', 'deterministica', 'hiperexponencial']:
        bloq = [SimuladorTeletrafico(N, 'erlang_b', lam, mu, T=1440, seed=s, dist_servicio=dist).ejecutar()['congestion_llamada'] for s in range(30)]
        esp = [SimuladorTeletrafico(N, 'erlang_c', lam, mu, T=1440, seed=s, dist_servicio=dist).ejecutar()['espera_media'] for s in range(30)]
        print(f"Distribución: {dist:16s} | Erlang-B Bloqueo = {np.mean(bloq):.5f} | Erlang-C Espera = {np.mean(esp):.5f} min")
    print()


def experimento_congestion_fuentes_finitas():
    print("=== 6. CONGESTIÓN DE TIEMPO VS LLAMADA (POISSON VS FUENTES FINITAS) ===")
    res_p = [SimuladorTeletrafico(N=3, modo='erlang_b', lam=0.60, mu=0.25, T=1440, seed=s).ejecutar() for s in range(30)]
    ct_p = np.mean([r['congestion_tiempo'] for r in res_p])
    cl_p = np.mean([r['congestion_llamada'] for r in res_p])
    print(f"Llegadas Poisson (Grupo 10): Congestión Tiempo (E) = {ct_p:.5f} | Congestión Llamada (B) = {cl_p:.5f}")

    res_f = [SimuladorFuentesFinitas(N=3, K_fuentes=6, alpha=0.12, mu=0.25, T=1440, seed=s).ejecutar() for s in range(30)]
    ct_f = np.mean([r['congestion_tiempo'] for r in res_f])
    cl_f = np.mean([r['congestion_llamada'] for r in res_f])
    print(f"Fuentes Finitas (K=6, N=3):  Congestión Tiempo (E) = {ct_f:.5f} | Congestión Llamada (B) = {cl_f:.5f}\n")


def experimento_dimensionamiento(trafico_grupo=2.4):
    print("=== 7. DIMENSIONAMIENTO ERLANG-B (GoS = 1% Y CRECIMIENTO +30%) ===")

    def erlang_b_ctmc(A, N):
        _, _, teo = resolver_ctmc(lam=A, mu=1.0, N=int(N), modo='erlang_b')
        return teo['prob_bloqueo']

    def circuitos_necesarios(A, gos_objetivo=0.01):
        n = 1
        while erlang_b_ctmc(A, n) > gos_objetivo:
            n += 1
        return n

    n_base = circuitos_necesarios(trafico_grupo, 0.01)
    trafico_crecido = trafico_grupo * 1.30
    n_crecido = circuitos_necesarios(trafico_crecido, 0.01)

    print(f"Tráfico base Grupo 10 (A = {trafico_grupo:.2f} Erlangs) con GoS <= 1% -> Requiere N = {n_base} circuitos")
    print(f"Tráfico +30%          (A = {trafico_crecido:.2f} Erlangs) con GoS <= 1% -> Requiere N = {n_crecido} circuitos (+{n_crecido - n_base} circuitos)")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    cargas = np.linspace(0.5, 15, 20)
    for gos in [0.01, 0.05, 0.10]:
        caps = [circuitos_necesarios(a, gos) for a in cargas]
        axes[0].plot(cargas, caps, marker='o', markersize=3, label=f'GoS = {int(gos*100)}%')
    axes[0].set_title('Capacidad vs Carga (GoS dado)')
    axes[0].set_xlabel('Carga de tráfico A (Erlangs)')
    axes[0].set_ylabel('Capacidad (Circuitos N)')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    for n_fijo in [3, 6, 9]:
        gos_vals = [erlang_b_ctmc(a, n_fijo) for a in cargas]
        axes[1].plot(cargas, gos_vals, label=f'N = {n_fijo}')
    axes[1].set_title('GoS vs Carga (Capacidad dada)')
    axes[1].set_xlabel('Carga de tráfico A (Erlangs)')
    axes[1].set_ylabel('Grado de Servicio (GoS)')
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    ns = range(1, 18)
    for a_fija in [2.4, 5.0, 8.0]:
        gos_vals = [erlang_b_ctmc(a_fija, n) for n in ns]
        axes[2].plot(ns, gos_vals, marker='s', markersize=3, label=f'A = {a_fija} Erl')
    axes[2].set_title('GoS vs Capacidad (Carga dada)')
    axes[2].set_xlabel('Capacidad (Circuitos N)')
    axes[2].set_ylabel('Grado de Servicio (GoS)')
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('curvas_dimensionamiento_erlang_b.png', dpi=150)
    plt.close()
    print("[OK] Gráfica guardada: curvas_dimensionamiento_erlang_b.png")


if __name__ == "__main__":
    LAM_GRUPO = 0.60
    MU_GRUPO = 0.25
    N_GRUPO = 3
    TRAFICO_GRUPO = LAM_GRUPO / MU_GRUPO

    generar_graficas_base(LAM_GRUPO, MU_GRUPO, N_GRUPO, T=120.0)
    experimento_validacion()
    experimento_regimen_transitorio()
    experimento_insensibilidad(LAM_GRUPO, MU_GRUPO, N_GRUPO)
    experimento_congestion_fuentes_finitas()
    experimento_dimensionamiento(trafico_grupo=TRAFICO_GRUPO)