"""Value of hydrogen in the tank with the real future known: backward sweep over the tank level only (no battery, no ramp, modules at the formula count),
for six tonne prices. slopes(...) -> USD/kg [price, hour 0..8760, tank segment], falling with the tank level."""
import numpy as np
from numba import njit
from plant import g as h2, nof, minP_g_ge, GA, SP_C, SP_M, C_H2O, C_CO2, C_UNS, M_PEM
EDGE = np.array([0, .025, .05, .1, .15, .25, .4, .55, .7, .85, 1.]); PR = np.array([0., 500, 1500, 2500, 3750, 5000]); NH = 200


@njit(cache=True)
def sweep(sup, N, Ch, price):
    T = len(sup); V = np.zeros((T + 1, NH + 1)); dh = Ch / NH; ms = np.linspace(250., 1250., 21)
    for i in range(NH + 1): V[T, i] = -max(price, 97.) * i * dh / GA / 1000
    for t in range(T - 1, -1, -1):
        for i in range(NH + 1):
            H = i * dh; best = 1e30
            for j in range(21):
                m = ms[j]; gm = GA * m; ava = sup[t] - SP_M * m; need = gm - H; Pm = minP_g_ge(need, N) if need > 0 else 0.; uns = max(Pm - ava, 0.)
                if uns > 0 and j > 0: break
                P = min(max(ava, Pm), M_PEM * N); P = 0. if P < .25 else P; h = h2(P, nof(P, N))
                if h > gm and ava < M_PEM * N * 1.05: P = max((ava + SP_C * gm) / (1 + SP_C * h / P), Pm); P = min(P, M_PEM * N); h = h2(P, nof(P, N))
                H1 = H + h - gm; spill = max(H1 - Ch, 0.); x = min(max(H1 / dh, 0.), NH - 1e-9); k = int(x); f = x - k
                c = C_CO2 * m - price * m / 1000 + C_H2O * (h - spill) + C_UNS * uns + V[t + 1, k] * (1 - f) + V[t + 1, k + 1] * f
                if c < best: best = c
            V[t, i] = best
    return V


def slopes(sup, N, Ch):
    k = np.round(EDGE * NH).astype(int); out = []
    for p in PR:
        V = sweep(sup, N, Ch, p); s = -(V[:, k[1:]] - V[:, k[:-1]]) / ((k[1:] - k[:-1]) * Ch / NH); out.append(np.minimum.accumulate(s, 1).clip(0))
    return np.array(out, "f4")
