"""Plant R: rl1/sim.py Sim.step with the electrolyser treated module by module (batch 21, parameters frozen on 28 Dec before any run).
y_i(p) = G g1(p - 2.5 a) (1 - x1 - x0 2.5 / p) (1 - w_i + e_i) s_i,  p = P / n equal for the n running modules (.25 .. 2.5 MW).
Order of the corrections in the hour (load limits, tank, battery, power) as in Sim.step; the inversions use the true yield of the modules that run.
The planner gives P, m, battery, standby and either n (free) or nothing (tied: n = min(N, floor(P / .25)), the present rule). Modules run in the order warm first, each group by the planner's rank."""
import math
import torch
from .. import params as P
from ..sim import EPS, EPS2, TOLN, BIG

LEV = dict(low=dict(a=.01, x0=.0005, ts=5., tau=20., d=.002, sig=.005), middle=dict(a=.02, x0=.002, ts=10., tau=8., d=.0035, sig=.015), high=dict(a=.04, x0=.004, ts=30., tau=3., d=.005, sig=.03))
KAP, X1, NX = .1, .004, 13; NP = 2 ** 16


def params(level, effects):
    """effects: which of 1 low-load losses, 2 cold start, 3 wear, 4 unequal modules are on"""
    q = dict(LEV[level]); q["x1"] = X1
    if 1 not in effects: q.update(a=0., x0=0., x1=0.)
    q["cold"] = (q["ts"] / 60 + KAP / 2) if 2 in effects else 0.
    if 3 not in effects: q["d"] = 0.
    if 4 not in effects: q["sig"] = 0.
    return q


def g1(p):
    """present curve of one module, kg/h"""
    a, b = [torch.tensor(v, device=p.device, dtype=p.dtype) for v in (P.PEM_A, P.PEM_B)]; return (a * p[..., None] + P.M_PEM * b).amin(-1).clamp(min=0)


def shape(p, a, x0, x1):
    """curve of one module, full load as today; a, x0 numbers or [B,1]"""
    f = lambda q: g1(q - P.M_PEM * a) * (1 - x1 - x0 * P.M_PEM / q); one = torch.full_like(p, P.M_PEM); return f(p) * g1(one) / f(one)


class Curve1:
    """one-module yield on a fine grid of p with its inverse"""
    def __init__(self, dev, a, x0, x1):
        self.p = torch.linspace(P.P_MOD_MIN, P.M_PEM, NP + 1, device=dev, dtype=torch.float64); self.y = shape(self.p, a, x0, x1); assert (self.y[1:] > self.y[:-1]).all(); self.h = (P.M_PEM - P.P_MOD_MIN) / NP

    def of(self, p): x = ((p - P.P_MOD_MIN) / self.h).clamp(0, NP); i = x.floor().clamp(max=NP - 1).long(); return self.y[i] + (self.y[i + 1] - self.y[i]) * (x - i)

    def inv(self, y):
        """-> p; below the yield at .25 MW: 0, above the yield at 2.5 MW: BIG"""
        i = (torch.searchsorted(self.y, y.contiguous(), right=True) - 1).clamp(0, NP - 1); p = self.p[i] + self.h * (y - self.y[i]) / (self.y[i + 1] - self.y[i]); return torch.where(y < self.y[0] - 1e-12, torch.zeros_like(y), torch.where(y > self.y[-1] + 1e-9, torch.full_like(y, BIG), p.clamp(max=P.M_PEM)))


class RPlant:
    def __init__(self, caps, q, seeds):
        """caps [B,5] double, seeds [B]: the plant-year's own module quality and drift, the same for every planner"""
        self.caps, self.q = caps, q; self.Cw, self.Cpv, self.N, self.Cb, self.Ch = caps.unbind(1); dev = self.dev = caps.device; self.B = len(caps); self.c = Curve1(dev, q["a"], q["x0"], q["x1"]); self.n = torch.arange(NX + 1, device=dev, dtype=torch.float64)[None]; self.there = torch.arange(NX, device=dev)[None] < self.N[:, None]; E = []
        for s in seeds.tolist(): g = torch.Generator().manual_seed(21000 + int(s)); z = torch.randn(NX, 366, generator=g, dtype=torch.float64); E.append(q["sig"] * (z[:, :1] + torch.cat([torch.zeros(NX, 1, dtype=torch.float64), z[:, 1:].cumsum(1) * .5 / 365 ** .5], 1)))
        self.e = torch.stack(E).to(dev)          # [B,13,366] by day: quality of the module and its slow drift

    def begin(self, s0):
        A = s0["n_on"] + s0["n_sb"]; warm = torch.arange(NX, device=self.dev)[None] < A[:, None]; return dict(E=s0["E"].clone(), H=s0["H"].clone(), m=s0["m"].clone(), prod=s0["prod"].clone(), warm=warm, off=torch.where(warm, 0., 1000.).double(), w=torch.zeros(self.B, NX, device=self.dev, dtype=torch.float64))

    def gains(self, s, t): return 1 - s["w"] + self.e[:, :, t // 24]

    def heat(self, s): th = torch.exp(-s["off"] / self.q["tau"]); return torch.where(s["warm"], torch.ones_like(th), 1 - (1 - th) * self.q["cold"])          # factor s_i of the first hour

    def order(self, s, rank):
        """warm modules first, each group by rank (0 = best); modules that do not exist last"""
        return (rank.double() + 100 * (~s["warm"]) + 1000 * (~self.there)).argsort(1)

    # ---- inversions, one candidate per n = 0..13; K [B,14] yield factor of the first n modules together ----
    def Y(self, Pp, n, K): k = K.gather(1, n.long()[:, None])[:, 0]; return torch.where(n > 0, k * self.c.of(Pp / n.clamp(min=1)), torch.zeros_like(Pp))

    def nof(self, Pp, A): n = torch.minimum(self.N, torch.floor(Pp / P.P_MOD_MIN + TOLN)); return torch.minimum(n, torch.maximum(torch.minimum(A, self.N), torch.ceil(Pp / P.M_PEM - TOLN)))

    def cand(self, A):
        n, N = self.n, self.N[:, None]; A = torch.minimum(A[:, None], N); lo = torch.where(n <= A, P.P_MOD_MIN * n, torch.maximum(P.P_MOD_MIN * n, P.M_PEM * (n - 1) + EPS2)); up = torch.where(n < A, P.P_MOD_MIN * (n + 1) - EPS, P.M_PEM * n); return lo, torch.where(n == 0, torch.zeros_like(up), up), n <= N

    def pinv(self, y, K):
        """power at which the first n modules make y [B,1] or [B,14]: 0 below their yield at .25 MW each, BIG above full load"""
        n = self.n; p = self.c.inv((y / K.clamp(min=1e-9)).expand(-1, NX + 1)); q = n * p; q = torch.where(p >= BIG, torch.full_like(q, BIG), q); return torch.where(n == 0, torch.where(y > 1e-7, torch.full_like(q, BIG), torch.zeros_like(q)), q)

    def maxP(self, T, Pcap, cd, K):
        lo, up, ok = cd; x = torch.minimum(torch.minimum(up, Pcap[:, None]), self.pinv(T[:, None], K)); x = torch.where(self.n == 0, torch.where(T[:, None] >= -1e-9, 0., -1.).double(), x); ok = ok & (x >= lo - 1e-9); return torch.where(ok, x, -torch.ones_like(x)).amax(1).clamp(min=0)

    def minP(self, L, cd, K):
        lo, up, ok = cd; x = torch.maximum(lo, self.pinv(L[:, None], K)); ok = ok & (x <= up + 1e-9); return torch.minimum(torch.where(ok, x, torch.full_like(x, BIG)).amin(1), P.M_PEM * self.N)

    def yn(self, x, K): return torch.where(self.n > 0, K * self.c.of(x / self.n.clamp(min=1)), torch.zeros_like(x))

    def maxP_phi(self, Bud, Pcap, gm, cd, K):
        """largest P <= Pcap with P + compressor(P) <= Bud"""
        lo, up, ok = cd; hi = torch.minimum(torch.minimum(up, Pcap[:, None]), Bud[:, None]); f = lambda x: x + P.SP_COMP * (self.yn(x, K) - gm[:, None]).clamp(min=0) <= Bud[:, None] + 1e-12; l = torch.minimum(lo, hi); h = hi.clone(); good = f(h)
        for _ in range(40): c = (l + h) / 2; g = f(c); l, h = torch.where(g, c, l), torch.where(g, h, c)
        x = torch.where(good, hi, l); ok = ok & (x >= lo - 1e-9) & f(x); return torch.where(ok, x, -torch.ones_like(x)).amax(1).clamp(min=0)

    def solve_m(self, Bm, H, cd, K):
        """largest load with the tank >= 0 and least electrolysis + methanol power <= Bm"""
        lo, up, ok = cd; top = self.yn(up, K); l = torch.full_like(up, -1e4); h = torch.full_like(up, 2 * P.M_MAX)
        for _ in range(45): c = (l + h) / 2; y = P.GAMMA * c - H[:, None]; g = (y <= top + 1e-9) & (torch.maximum(lo, self.pinv(y, K)) + P.SP_MEOH * c <= Bm[:, None]); l, h = torch.where(g, c, l), torch.where(g, h, c)
        return torch.where(ok, l, torch.full_like(l, -BIG)).amax(1)

    def step(self, s, a, rank, t, cfw, cfpv, gen=None):
        """a: P (MW), m (kg/h), b (MW, + charge), nsb, n (None: tied). -> new state, info. Same order of steps as Sim.step(hard=True)"""
        N, q = self.N, self.q; E0, H0, m0 = s["E"], s["H"], s["m"]; ordr = self.order(s, rank); k_i = (self.gains(s, t) * self.heat(s)).gather(1, ordr); K = torch.cat([torch.zeros_like(k_i[:, :1]), k_i.cumsum(1)], 1); A = s["warm"].sum(1).double(); An = N if a.get("n") is None else a["n"].double(); cd = self.cand(An); nof = lambda x: self.nof(x, An); Y = lambda x: self.Y(x, nof(x), K); tol = 1e-7; mm = lambda x, lo, hi: torch.minimum(torch.maximum(x, lo), hi)
        m_lo, m_hi = (m0 - P.RAMP).clamp(min=P.M_MIN), (m0 + P.RAMP).clamp(max=P.M_MAX); m = mm(a["m"], m_lo, m_hi); Pmax = P.M_PEM * N; Pp = torch.minimum(a["P"].clamp(min=0), Pmax); Pp = torch.where(Pp < P.P_MOD_MIN * (1 - TOLN), torch.zeros_like(Pp), Pp); nsb = torch.minimum(torch.round(a["nsb"]).clamp(min=0), N); bmax = P.C_RATE * self.Cb; b = mm(a["b"], -bmax, bmax)
        T = self.Ch - H0 + P.GAMMA * m; gP = Y(Pp); P1 = torch.where(gP > T + tol, self.maxP(T, Pp, cd, K), Pp); gP = Y(P1); L = P.GAMMA * m - H0; m1 = torch.where(gP < L - tol, torch.maximum(m_lo, torch.minimum(m, (gP + H0) / P.GAMMA)), m); L = P.GAMMA * m1 - H0; Pp, m = torch.where(gP < L - tol, self.minP(L, cd, K), P1), m1
        Ek = (1 - P.LOSS) * E0; ch = torch.minimum(bmax, (P.SOC_MAX * self.Cb - Ek) / P.ETA_CH).clamp(min=0); dis = torch.minimum(bmax, P.ETA_DIS * (Ek - P.SOC_MIN * self.Cb)).clamp(min=0); chm = ((P.SOC_MIN * self.Cb - Ek) / P.ETA_CH).clamp(min=0); fl = torch.where(chm > 0, chm, -dis); b = torch.maximum(torch.minimum(b, ch), fl); sup = cfw * self.Cw + cfpv * self.Cpv; nsb = torch.minimum(nsb, (N - nof(Pp)).clamp(min=0)); sb = P.F_SB * P.M_PEM * nsb; gm = P.GAMMA * m
        D = b + Pp + sb + P.SP_COMP * (Y(Pp) - gm).clamp(min=0) + P.SP_MEOH * m - sup; b2 = torch.maximum(b - D.clamp(min=0), fl); D = D - (b - b2); b = b2
        short = D > tol; Bud = sup - b - sb - P.SP_MEOH * m; P3 = Pp if not short.any() else torch.where(short, torch.maximum(self.maxP_phi(Bud, Pp, gm, cd, K), torch.minimum(self.minP(gm - H0, cd, K), Pp)), Pp); D = b + P3 + sb + P.SP_COMP * (Y(P3) - gm).clamp(min=0) + P.SP_MEOH * m - sup
        short = D > tol; md = m if not short.any() else torch.maximum(m_lo, torch.minimum(m, self.solve_m(sup - b - sb, H0, cd, K))); m2 = torch.where(short, md, m); Pp = torch.where(short, torch.minimum(P3, self.minP(P.GAMMA * m2 - H0, cd, K)), P3); m = m2
        n = nof(Pp); nsb = torch.minimum(nsb, (N - n).clamp(min=0)); h2 = self.Y(Pp, n, K); net = h2 - P.GAMMA * m; D = b + Pp + P.F_SB * P.M_PEM * nsb + P.SP_COMP * net.clamp(min=0) + P.SP_MEOH * m - sup; uns = D.clamp(min=0); E = Ek + P.ETA_CH * b.clamp(min=0) - (-b).clamp(min=0) / P.ETA_DIS; H = torch.minimum((H0 + net).clamp(min=0), self.Ch)
        pos = torch.zeros_like(ordr).scatter_(1, ordr, torch.arange(NX, device=self.dev)[None].expand_as(ordr)); run = pos < n[:, None]; stay = run | (pos < (n + nsb)[:, None]); p = Pp / n.clamp(min=1); up = (n - A).clamp(min=0); first = run & ~s["warm"]
        ns = dict(E=E, H=H, m=m, prod=s["prod"] + m / 1000, warm=stay, off=torch.where(stay, 0., s["off"] + 1), w=s["w"] + run * (q["d"] / 1000 * (p / 1.25).pow(2).clamp(min=1))[:, None])
        return ns, dict(P=Pp, n=n, nsb=nsb, n_up=up, m=m, h2=h2, uns=uns, curt=(-D).clamp(min=0), b=b, p=p, run=run, first=first, spill=(H0 + net - H), c_run=P.C_H2O * h2 + P.C_CO2 * m + P.C_TIE * Pp, c_uns=P.C_UNS * uns, c_cold=P.C_COLD * up)
