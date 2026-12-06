import heapq
import numpy as np


class SimuladorTeletrafico:
    def __init__(self, N, lam, mu, T=60.0, seed=None):
        self.N = N
        self.lam = lam
        self.mu = mu
        self.T = T
        self.rng = np.random.default_rng(seed)

    def _generar_interarrival(self):
        return self.rng.exponential(1.0 / self.lam)

    def _generar_servicio(self):
        return self.rng.exponential(1.0 / self.mu)

    def ejecutar(self):
        t = 0.0
        servidores_ocupados = 0
        SALIDA = 0
        LLEGADA = 1
        eventos = []

        primer_t = self._generar_interarrival()
        if primer_t <= self.T:
            heapq.heappush(eventos, (primer_t, LLEGADA, 1))

        generadas = 0
        cursadas = 0
        rechazadas = 0

        while eventos:
            t_ev, tipo, cid = heapq.heappop(eventos)
            if t_ev > self.T:
                break
            t = t_ev

            if tipo == SALIDA:
                servidores_ocupados -= 1
            elif tipo == LLEGADA:
                generadas += 1
                dt_sig = self._generar_interarrival()
                if t + dt_sig <= self.T:
                    heapq.heappush(eventos, (t + dt_sig, LLEGADA, cid + 1))

                if servidores_ocupados < self.N:
                    servidores_ocupados += 1
                    cursadas += 1
                    t_serv = self._generar_servicio()
                    heapq.heappush(eventos, (t + t_serv, SALIDA, cid))
                else:
                    rechazadas += 1

        return {
            'generadas': generadas,
            'cursadas': cursadas,
            'rechazadas': rechazadas,
            'congestion_llamada': (rechazadas / generadas) if generadas > 0 else 0.0
        }