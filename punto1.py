import heapq
import math
import numpy as np
from scipy import stats


class SimuladorTeletrafico:
    def __init__(self, N, modo='erlang_b', lam=None, mu=None, T=60.0,
                 seed=None, traza_llegadas=None, traza_servicios=None,
                 dist_servicio='exponencial', warmup=0.0):
        self.N = N
        self.modo = modo.lower()
        self.lam = lam
        self.mu = mu
        self.T = T
        self.warmup = warmup
        self.dist_servicio = dist_servicio
        self.rng = np.random.default_rng(seed)

        self.traza_llegadas = list(traza_llegadas) if traza_llegadas is not None else None
        self.traza_servicios = list(traza_servicios) if traza_servicios is not None else None
        self.idx_llegada = 0
        self.idx_servicio = 0

    def _generar_interarrival(self):
        if self.traza_llegadas is not None:
            if self.idx_llegada < len(self.traza_llegadas):
                val = self.traza_llegadas[self.idx_llegada]
                self.idx_llegada += 1
                return val
            return float('inf')
        return self.rng.exponential(1.0 / self.lam)

    def _generar_servicio(self):
        if self.traza_servicios is not None:
            if self.idx_servicio < len(self.traza_servicios):
                val = self.traza_servicios[self.idx_servicio]
                self.idx_servicio += 1
                return val
            return 0.0

        media = 1.0 / self.mu
        if self.dist_servicio == 'exponencial':
            return self.rng.exponential(media)
        elif self.dist_servicio == 'deterministica':
            return media
        elif self.dist_servicio == 'hiperexponencial':
            p = 0.5 * (1.0 - math.sqrt(3.0 / 5.0))
            if self.rng.random() < p:
                return self.rng.exponential(media / (2.0 * p))
            else:
                return self.rng.exponential(media / (2.0 * (1.0 - p)))

    def ejecutar(self):
        t = 0.0
        ultimo_t = 0.0
        servidores_ocupados = 0
        cola = []

        SALIDA = 0
        LLEGADA = 1
        eventos = []

        primer_t = self._generar_interarrival()
        if primer_t <= self.T:
            heapq.heappush(eventos, (primer_t, LLEGADA, 1))

        generadas = 0
        cursadas = 0
        rechazadas = 0
        puestas_en_espera = 0
        duracion_total_atenciones = 0.0
        tiempos_espera = []

        area_servidores = 0.0
        area_cola = 0.0
        tiempo_bloqueado = 0.0
        tiempo_por_estado = {}

        hist_t = [0.0]
        hist_serv = [0]
        hist_cola = [0]

        def actualizar_estadisticas(nuevo_t):
            nonlocal area_servidores, area_cola, tiempo_bloqueado
            if nuevo_t <= self.warmup:
                return
            inicio_efectivo = max(ultimo_t, self.warmup)
            dt = nuevo_t - inicio_efectivo
            if dt > 0:
                estado_actual = servidores_ocupados + len(cola)
                tiempo_por_estado[estado_actual] = tiempo_por_estado.get(estado_actual, 0.0) + dt
                area_servidores += servidores_ocupados * dt
                area_cola += len(cola) * dt
                if servidores_ocupados == self.N:
                    tiempo_bloqueado += dt

        while eventos:
            t_ev, tipo, cid = heapq.heappop(eventos)
            if t_ev > self.T:
                break

            actualizar_estadisticas(t_ev)
            t = t_ev
            ultimo_t = t

            if tipo == SALIDA:
                if cola:
                    t_llegada_cola = cola.pop(0)
                    if t >= self.warmup:
                        tiempos_espera.append(t - t_llegada_cola)
                    t_serv = self._generar_servicio()
                    if t >= self.warmup:
                        cursadas += 1
                        duracion_total_atenciones += t_serv
                    heapq.heappush(eventos, (t + t_serv, SALIDA, cid))
                else:
                    servidores_ocupados -= 1

            elif tipo == LLEGADA:
                if t >= self.warmup:
                    generadas += 1

                dt_sig = self._generar_interarrival()
                if t + dt_sig <= self.T:
                    heapq.heappush(eventos, (t + dt_sig, LLEGADA, cid + 1))

                if servidores_ocupados < self.N:
                    servidores_ocupados += 1
                    t_serv = self._generar_servicio()
                    if t >= self.warmup:
                        cursadas += 1
                        duracion_total_atenciones += t_serv
                        if self.modo == 'erlang_c':
                            tiempos_espera.append(0.0)
                    heapq.heappush(eventos, (t + t_serv, SALIDA, cid))
                else:
                    if self.modo == 'erlang_b':
                        if t >= self.warmup:
                            rechazadas += 1
                    elif self.modo == 'erlang_c':
                        if t >= self.warmup:
                            puestas_en_espera += 1
                        cola.append(t)

            hist_t.append(t)
            hist_serv.append(servidores_ocupados)
            hist_cola.append(len(cola))

        actualizar_estadisticas(self.T)
        hist_t.append(self.T)
        hist_serv.append(servidores_ocupados)
        hist_cola.append(len(cola))

        T_efectivo = max(self.T - self.warmup, 1e-9)

        trafico_cursado = area_servidores / T_efectivo
        congestion_tiempo = tiempo_bloqueado / T_efectivo
        congestion_llamada = (rechazadas / generadas) if generadas > 0 else 0.0

        t_serv_medio_real = (duracion_total_atenciones / cursadas) if cursadas > 0 else (1.0 / self.mu if self.mu else 0)
        trafico_ofrecido_est = (generadas * t_serv_medio_real) / T_efectivo
        trafico_rechazado_est = trafico_ofrecido_est - trafico_cursado
        congestion_trafico = (trafico_rechazado_est / trafico_ofrecido_est) if trafico_ofrecido_est > 0 else 0.0

        return {
            'generadas': generadas,
            'cursadas': cursadas,
            'rechazadas': rechazadas,
            'puestas_en_espera': puestas_en_espera,
            'duracion_total_atenciones': duracion_total_atenciones,
            'tiempo_bloqueado': tiempo_bloqueado,
            'trafico_cursado': trafico_cursado,
            'trafico_ofrecido_est': trafico_ofrecido_est,
            'trafico_rechazado_est': trafico_rechazado_est,
            'congestion_tiempo': congestion_tiempo,
            'congestion_llamada': congestion_llamada,
            'congestion_trafico': congestion_trafico,
            'GoS': congestion_llamada,
            'cola_final': len(cola),
            'longitud_media_cola': area_cola / T_efectivo,
            'espera_media': np.mean(tiempos_espera) if tiempos_espera else 0.0,
            'espera_min': np.min(tiempos_espera) if tiempos_espera else 0.0,
            'espera_max': np.max(tiempos_espera) if tiempos_espera else 0.0,
            'dist_estados': {k: v / T_efectivo for k, v in tiempo_por_estado.items()},
            'historial': (hist_t, hist_serv, hist_cola)
        }


def resolver_ctmc(lam, mu, N, modo='erlang_b', K=None):
    if modo == 'erlang_b':
        num_estados = N + 1
    else:
        assert K is not None and K >= N, "Para Erlang-C debe especificar K >= N"
        num_estados = K + 1

    Q = np.zeros((num_estados, num_estados))

    for i in range(num_estados):
        if i < num_estados - 1:
            Q[i, i + 1] = lam
        if i > 0:
            tasa_salida = min(i, N) * mu
            Q[i, i - 1] = tasa_salida
        Q[i, i] = -np.sum(Q[i, :])

    A = Q.T.copy()
    A[-1, :] = 1.0
    b = np.zeros(num_estados)
    b[-1] = 1.0

    pi = np.linalg.solve(A, b)

    if modo == 'erlang_b':
        prob_bloqueo = pi[N]
        return Q, pi, {'prob_bloqueo': prob_bloqueo}
    else:
        prob_espera = np.sum(pi[N:])
        long_media_cola = np.sum([(i - N) * pi[i] for i in range(N + 1, num_estados)])
        espera_media = long_media_cola / lam
        return Q, pi, {
            'prob_espera': prob_espera,
            'longitud_media_cola': long_media_cola,
            'espera_media': espera_media,
            'prob_truncacion_K': pi[-1]
        }


def calcular_ic95(datos, valor_teorico, nombre):
    media = np.mean(datos)
    sem = stats.sem(datos)
    ic_inf, ic_sup = stats.t.interval(0.95, df=len(datos)-1, loc=media, scale=sem)
    err_rel = abs(media - valor_teorico) / valor_teorico * 100
    print(f"{nombre}:")
    print(f"  (i)   Teórico (CTMC): {valor_teorico:.5f}")
    print(f"  (ii)  Simulado:       {media:.5f} | IC 95%: [{ic_inf:.5f}, {ic_sup:.5f}]")
    print(f"  (iii) Error relativo: {err_rel:.2f}%")


if __name__ == "__main__":
    G = 10
    LAM = 0.60
    MU = 0.25
    N = 3

    print("=== 1. PRUEBA CON TRAZA FIJA (g = 10, N = 2) ===")
    a_k = [1 + ((3 * k + G) % 4) for k in range(1, 11)]
    s_k = [3 + ((2 * k + G) % 5) for k in range(1, 11)]
    print(f"Tiempos entre llegadas a(k): {a_k}")
    print(f"Tiempos de servicio s(k):    {s_k}")

    sim_traza_b = SimuladorTeletrafico(N=2, modo='erlang_b', T=100, traza_llegadas=a_k, traza_servicios=s_k)
    res_tb = sim_traza_b.ejecutar()
    print(f"[Traza Erlang-B] Cursadas: {res_tb['cursadas']}, Rechazadas: {res_tb['rechazadas']}, T. Bloqueado: {res_tb['tiempo_bloqueado']} min")

    sim_traza_c = SimuladorTeletrafico(N=2, modo='erlang_c', T=100, traza_llegadas=a_k, traza_servicios=s_k)
    res_tc = sim_traza_c.ejecutar()
    print(f"[Traza Erlang-C] Cursadas: {res_tc['cursadas']}, En espera: {res_tc['puestas_en_espera']}, Espera media: {res_tc['espera_media']:.2f} min\n")

    print("=== 2. MODELO CTMC VS SIMULACIÓN GRUPO 10 (30 CORRIDAS, IC 95%) ===")
    _, pi_b, teo_b = resolver_ctmc(LAM, MU, N, modo='erlang_b')
    _, pi_c, teo_c = resolver_ctmc(LAM, MU, N, modo='erlang_c', K=60)

    corridas = 30
    bloqueos_sim = []
    esperas_sim = []

    for seed in range(corridas):
        sb = SimuladorTeletrafico(N=N, modo='erlang_b', lam=LAM, mu=MU, T=1440, seed=seed).ejecutar()
        sc = SimuladorTeletrafico(N=N, modo='erlang_c', lam=LAM, mu=MU, T=1440, seed=seed).ejecutar()
        bloqueos_sim.append(sb['congestion_llamada'])
        esperas_sim.append(sc['espera_media'])

    calcular_ic95(bloqueos_sim, teo_b['prob_bloqueo'], "Probabilidad de Bloqueo (Erlang-B)")
    calcular_ic95(esperas_sim, teo_c['espera_media'], "Tiempo Medio de Espera (Erlang-C)")
    print(f"  (Justificación truncación K=60: pi[60] = {pi_c[-1]:.2e})")