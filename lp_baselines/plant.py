"""the cluster's Sim.step (hard=True, n_rule="formula") for one plant, plain floats, line by line from plant_step_for_LP.txt.
State: E, H, m, n_on, n_sb. Action: a0 = P_PEM/(2.5 N), a1 = m kg/h, a2 = battery bus power/(0.3 Cb), a3 = standby/N."""
import math
import numpy as np
from numba import njit

A4 = np.array([22.08793492804673, 19.05926330384348, 16.05039171205027, 13.701905312531245])
B4 = np.array([0.22844755033449315, 0.9856154563853057, 2.4900512522819103, 4.251416051921179])
M_PEM, C_UNS, F_SB, SP_M, LOSS = 2.5, 2000., .02, .00065702, 6.944444444444444e-05
ETA_CH = ETA_DIS = .95
SOC0, SOC1, CR, GA, SP_C = .1, .9, .3, .19576, .00303
M_MIN, M_MAX, RAMP, C_H2O, C_CO2, C_TIE, C_COLD, C_SHORT, PMM = 250., 1250., 625., .1284, 50. * 1.435802 / 1000, .01, 128.75, 5000., .25
TOLN, EPS, BIG = 1e-4, 1e-4, 1e30


@njit(cache=True)
def nof(P, N): return min(N, math.floor(P / PMM + TOLN))


@njit(cache=True)
def g(P, n):
    r = BIG
    for k in range(4): r = min(r, A4[k] * P + M_PEM * B4[k] * n)
    return r


@njit(cache=True)
def cand(n, N):                       # interval of power with n modules on ("formula")
    lo = PMM * n; up = PMM * (n + 1) - EPS if n < N else M_PEM * n
    return lo, (0. if n == 0 else up)


@njit(cache=True)
def maxP_g_le(T, Pcap, N):
    best = -1.
    for n in range(int(N) + 1):
        lo, up = cand(n, N); x = -BIG
        for k in range(4): x = max(x, (T - M_PEM * B4[k] * n) / A4[k])
        Pc = min(up, Pcap, x)
        if Pc >= lo - 1e-9: best = max(best, Pc)
    return max(best, 0.)


@njit(cache=True)
def minP_g_ge(L, N):
    best = BIG
    for n in range(int(N) + 1):
        lo, up = cand(n, N); x = -BIG
        for k in range(4): x = max(x, (L - M_PEM * B4[k] * n) / A4[k])
        Pc = max(lo, x)
        if Pc <= up + 1e-9: best = min(best, Pc)
    return min(best, M_PEM * N)


@njit(cache=True)
def maxP_phi_le(Bud, Pcap, gm, N):
    best = -1.
    for n in range(int(N) + 1):
        lo, up = cand(n, N); cap = min(up, Pcap); Pi = min(cap, Bud); gi = BIG; Pii = -BIG
        for k in range(4):
            c = M_PEM * B4[k] * n; gi = min(gi, A4[k] * Pi + c); Pii = max(Pii, (Bud - SP_C * c + SP_C * gm) / (1 + SP_C * A4[k]))
        Pc = Pi if gi <= gm else min(cap, Pii)
        if Pc >= lo - 1e-9: best = max(best, Pc)
    return max(best, 0.)


@njit(cache=True)
def solve_m(Bm, H, N):
    best = -BIG
    for n in range(int(N) + 1):
        lo, up = cand(n, N); mc = (Bm - lo) / SP_M
        for k in range(4):
            Hc = H + M_PEM * B4[k] * n; mc = min(mc, (up * A4[k] + Hc) / GA, (Bm + Hc / A4[k]) / (GA / A4[k] + SP_M))
        best = max(best, mc)
    return best


@njit(cache=True)
def step(E0, H0, m0, on0, sb0, a0, a1, a2, a3, supply, N, Cb, Ch):
    A = on0 + sb0; tol = 1e-7
    m_lo, m_hi = max(m0 - RAMP, M_MIN), min(m0 + RAMP, M_MAX); m = min(max(a1, m_lo), m_hi)
    Pmax = M_PEM * N; Pp = min(max(a0 * Pmax, 0.), Pmax)
    if Pp < PMM * (1 - TOLN): Pp = 0.
    nsb = min(max(float(np.round(a3 * N)), 0.), N); bmax = CR * Cb; b = min(max(a2 * bmax, -bmax), bmax)
    # tank
    T = Ch - H0 + GA * m
    P1 = maxP_g_le(T, Pp, N) if g(Pp, nof(Pp, N)) > T + tol else Pp
    gP = g(P1, nof(P1, N)); L = GA * m - H0
    m1 = max(m_lo, min(m, (gP + H0) / GA)) if gP < L - tol else m
    L = GA * m1 - H0
    Pp = minP_g_ge(L, N) if gP < L - tol else P1
    m = m1
    # power
    Ek = (1 - LOSS) * E0
    ch_max = max(min(bmax, (SOC1 * Cb - Ek) / ETA_CH), 0.); dis_max = max(min(bmax, ETA_DIS * (Ek - SOC0 * Cb)), 0.); ch_min = max((SOC0 * Cb - Ek) / ETA_CH, 0.)
    b_floor = ch_min if ch_min > 0 else -dis_max; b = max(min(b, ch_max), b_floor)
    n = nof(Pp, N); nsb = min(nsb, max(N - n, 0.)); sb = F_SB * M_PEM * nsb; gm = GA * m
    D = b + Pp + sb + SP_C * max(g(Pp, n) - gm, 0.) + SP_M * m - supply
    b2 = max(b - max(D, 0.), b_floor); D -= b - b2; b = b2
    P3 = Pp
    if D > tol: P3 = max(maxP_phi_le(supply - b - sb - SP_M * m, Pp, gm, N), min(minP_g_ge(gm - H0, N), Pp))
    n3 = nof(P3, N); D = b + P3 + sb + SP_C * max(g(P3, n3) - gm, 0.) + SP_M * m - supply; P4 = P3
    if D > tol:
        m = max(m_lo, min(m, solve_m(supply - b - sb, H0, N))); P4 = min(P3, minP_g_ge(GA * m - H0, N))
    Pp = P4; n = nof(Pp, N); nsb = min(nsb, max(N - n, 0.)); h = g(Pp, n); net = h - GA * m
    D = b + Pp + sb + SP_C * max(net, 0.) + SP_M * m - supply; uns = max(D, 0.)
    E = Ek + ETA_CH * max(b, 0.) - max(-b, 0.) / ETA_DIS; H = min(max(H0 + net, 0.), Ch); up = max(n - A, 0.)
    return E, H, m, float(n), float(nsb), Pp, h, b, uns, max(-D, 0.), up, C_H2O * h + C_CO2 * m + C_TIE * Pp


def settle(run, uns, cold, made, dH, req=8760.):
    """USD per required tonne: (running, shortage, unserved, cold starts), tank change turned into methanol"""
    m = -dH / GA / 1000; S0, S1 = max(req - made, 0.), max(req - made + m, 0.)
    return (run + 97 * (m - (S1 - S0))) / req, C_SHORT * S1 / req, C_UNS * uns / req, C_COLD * cold / req
