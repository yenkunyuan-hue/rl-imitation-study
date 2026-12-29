"""Batched plant simulator (equations and parameters of the dataset README / params.json).

Actions [B,4]: a0 = P_PEM/(2.5*N_PEM) in 0..1 ; a1 = m_MeOH kg/h in 250..1250 ;
               a2 = battery net bus power / (0.3*C_BESS) in -1..1 (+ = charge) ; a3 = n_sb/N_PEM in 0..1.
State dict: E (MWh), H (kg), m (previous m_MeOH), n_on, n_sb, prod (t produced in the running settlement period).
hard=True : evaluation. Integer modules, all limits enforced in the order of DESIGN.md section 2.
hard=False: training. Same equations, n_on continuous, straight-through gradients at the action clips,
            corrections returned as violations.

Module rule in hard mode (n_rule):
  "formula": n_on = min(N, floor(P/0.25))                                  (DESIGN.md)
  "nocold" : n_on = min(N, floor(P/0.25), max(n_on_prev+n_sb_prev, ceil(P/2.5)))
             = the formula, but no module is cold-started unless the power needs it.
  n_force  : given per step (label replay only).
The electrolyser curve with n_on tied to P is increasing in P with upward jumps; all inversions are done
exactly by enumerating n_on = 0..13 ("candidates"). In soft mode the curve is the concave envelope
min(s0*P, min_k(a_k*P + b_k*2.5*N)) and there is one candidate.
"""
import torch

from . import params as P

TOLN = 1e-4     # modules: P_PEM within 2.5e-5 MW below 0.25*n still counts as n modules (solver / float32 tolerance of the labels)
EPS = 1e-4      # MW, keeps the 0.25-MW candidate intervals consistent with the rounding in n_of
EPS2 = 1e-3     # MW, same for the 2.5-MW intervals
BIG = 1e30


def _st(x, lo, hi):
    """clip with straight-through gradient"""
    return x + (torch.minimum(torch.maximum(x, lo), hi) - x).detach()


class Sim:
    def __init__(self, caps, hard=True, n_rule="formula"):
        self.hard, self.n_rule = hard, n_rule
        self.Cw, self.Cpv, self.N, self.Cb, self.Ch = caps.unbind(1)
        kw = dict(dtype=caps.dtype, device=caps.device)
        self.kw = kw
        a, b = torch.tensor(P.PEM_A, **kw), torch.tensor(P.PEM_B, **kw)
        self.a4, self.b4 = a, b
        if hard:
            n = torch.arange(P.N_MAX + 1, **kw)
            self.n = n[None]                                   # [1,Cn]
            self.a = a[None, None, :]                          # [1,1,K]
            self.c = (P.M_PEM * b[None, :] * n[:, None])[None]  # [1,Cn,K]
        else:
            s0 = a[0] + b[0] * P.M_PEM / P.P_MOD_MIN           # all modules at minimum load
            s4 = (a + b).amin()                                # all modules at full load
            self.a = torch.stack([torch.cat([s0[None], a]), s4.expand(5)])[None]   # [1,2,5]

    # ---------- electrolyser curve ----------
    def n_of(self, Pp, A=None, n_force=None):
        if n_force is not None:
            return n_force
        if not self.hard:
            n = torch.minimum(self.N, Pp / P.P_MOD_MIN)
            if self.n_rule == "nocold":
                n = torch.minimum(n, torch.maximum(torch.minimum(A, self.N), Pp / P.M_PEM))
            return n
        n = torch.minimum(self.N, torch.floor(Pp / P.P_MOD_MIN + TOLN))
        if self.n_rule == "nocold":
            n = torch.minimum(n, torch.maximum(torch.minimum(A, self.N), torch.ceil(Pp / P.M_PEM - TOLN)))
        return n

    def g(self, Pp, n):
        """kg/h of hydrogen at PEM power Pp with n modules on"""
        return (self.a4 * Pp[:, None] + P.M_PEM * self.b4 * n[:, None]).amin(-1)

    def _cand(self, A, n_force):
        if not self.hard:
            # two pieces: P <= 2.5*A (modules that are on or on standby), and above (cold starts, full load)
            Ap = self.N if self.n_rule == "formula" else torch.minimum(A, self.N)
            mid, top = P.M_PEM * Ap, P.M_PEM * self.N
            lo = torch.stack([torch.zeros_like(mid), mid], 1)
            up = torch.stack([mid, top], 1)
            c0 = P.M_PEM * self.b4[None, :] * Ap[:, None]
            c = torch.stack([torch.cat([torch.zeros_like(c0[:, :1]), c0], 1), torch.zeros_like(c0[:, :1]).expand(-1, 5)], 1)   # [B,2,5]
            return lo, up, torch.ones_like(up, dtype=torch.bool), self.a, c
        n, N = self.n, self.N[:, None]
        if n_force is not None:
            return P.P_MOD_MIN * n + 0 * N, P.M_PEM * n + 0 * N, n == n_force[:, None], self.a, self.c
        A = N if self.n_rule == "formula" else torch.minimum(A[:, None], N)
        lo = torch.where(n <= A, P.P_MOD_MIN * n, torch.maximum(P.P_MOD_MIN * n, P.M_PEM * (n - 1) + EPS2))
        up = torch.where(n < A, P.P_MOD_MIN * (n + 1) - EPS, P.M_PEM * n)
        up = torch.where(n == 0, torch.zeros_like(up), up)
        return lo, up, (n <= N), self.a, self.c

    def _maxP_g_le(self, T, Pcap, cd):
        """largest P <= Pcap with g(P) <= T"""
        lo, up, ok, ca, cc = cd
        Pc = torch.minimum(torch.minimum(up, Pcap[:, None]), ((T[:, None, None] - cc) / ca).amax(-1))
        ok = ok & (Pc >= lo - 1e-9)
        return torch.where(ok, Pc, -torch.ones_like(Pc)).amax(1).clamp(min=0)

    def _minP_g_ge(self, L, cd):
        """smallest P with g(P) >= L"""
        lo, up, ok, ca, cc = cd
        Pc = torch.maximum(lo, ((L[:, None, None] - cc) / ca).amax(-1))
        ok = ok & (Pc <= up + 1e-9)
        out = torch.where(ok, Pc, torch.full_like(Pc, BIG)).amin(1)
        return torch.minimum(out, P.M_PEM * self.N)

    def _maxP_phi_le(self, Bud, Pcap, gm, cd):
        """largest P <= Pcap with P + compressor(P) <= Bud, gm = gamma*m"""
        lo, up, ok, ca, cc = cd
        cap = torch.minimum(up, Pcap[:, None])
        Pi = torch.minimum(cap, Bud[:, None])
        gi = (ca * Pi[:, :, None] + cc).amin(-1)
        s = P.SP_COMP
        Pii = ((Bud[:, None, None] - s * cc + s * gm[:, None, None]) / (1 + s * ca)).amax(-1)
        Pc = torch.where(gi <= gm[:, None], Pi, torch.minimum(cap, Pii))
        ok = ok & (Pc >= lo - 1e-9)
        return torch.where(ok, Pc, -torch.ones_like(Pc)).amax(1).clamp(min=0)

    def _solve_m(self, Bm, H, cd):
        """largest m such that the tank stays >= 0 and min-PEM power + methanol power <= Bm (no compression)"""
        lo, up, ok, ca, cc = cd
        e, g_ = P.SP_MEOH, P.GAMMA
        Hc = H[:, None, None] + cc
        m1 = (Bm[:, None] - lo) / e
        m2 = ((up[:, :, None] * ca + Hc) / g_).amin(-1)
        m3 = ((Bm[:, None, None] + Hc / ca) / (g_ / ca + e)).amin(-1)
        mc = torch.minimum(torch.minimum(m1, m2), m3)
        return torch.where(ok, mc, torch.full_like(mc, -BIG)).amax(1)

    # ---------- one hour ----------
    def step(self, s, a, cfw, cfpv, period_end=None, req=None, n_force=None, h2_force=None, uns_free=False, raw=False):
        """uns_free: skip the power fallback (step 4 a-d); what is missing is simply P_uns (the labels do this).
        raw: no corrections at all, label n_on (n_force) and label m_H2 (h2_force) are taken as given: pure equations."""
        hard, N = self.hard, self.N
        E0, H0, m0, A = s["E"], s["H"], s["m"], s["n_on"] + s["n_sb"]
        zero = torch.zeros_like(E0)
        clip = (lambda x, lo, hi: torch.minimum(torch.maximum(x, lo), hi)) if hard else _st
        if raw:
            clip = lambda x, lo, hi: x
            uns_free = True
        # 1 methanol load: range and ramp
        m_lo = (m0 - P.RAMP).clamp(min=P.M_MIN)
        m_hi = (m0 + P.RAMP).clamp(max=P.M_MAX)
        m = clip(a[:, 1], m_lo, m_hi)
        v_clip = (a[:, 1] - m).abs() / P.D_MEOH
        # 2 electrolyser power and modules, standby, battery request
        Pmax = P.M_PEM * N
        Pp = clip(a[:, 0] * Pmax, zero, Pmax)
        v_clip = v_clip + (a[:, 0] - Pp / Pmax).abs()
        nsb = a[:, 3] * N
        if hard:
            if n_force is None and not raw:
                Pp = torch.where(Pp < P.P_MOD_MIN * (1 - TOLN), zero, Pp)
            nsb = nsb if raw else torch.round(nsb)
        nsb_c = clip(nsb, zero, N)
        v_clip = v_clip + (nsb - nsb_c).abs() / N
        nsb = nsb_c
        bmax = P.C_RATE * self.Cb
        b = clip(a[:, 2] * bmax, -bmax, bmax)
        v_clip = v_clip + (a[:, 2] - b / bmax).abs()
        cd = self._cand(A, n_force)
        nof = lambda x: self.n_of(x, A, n_force)
        # 3 tank
        T = self.Ch - H0 + P.GAMMA * m
        gP = self.g(Pp, nof(Pp))
        tol = 1e-7
        tol = BIG if raw else tol
        P1 = torch.where(gP > T + tol, self._maxP_g_le(T, Pp, cd), Pp)
        gP = self.g(P1, nof(P1))
        L = P.GAMMA * m - H0
        m1 = torch.where(gP < L - tol, torch.maximum(m_lo, torch.minimum(m, (gP + H0) / P.GAMMA)), m)
        L = P.GAMMA * m1 - H0
        P2 = torch.where(gP < L - tol, self._minP_g_ge(L, cd), P1)
        v_tank = (Pp - P1).abs() / Pmax + (m - m1) / P.D_MEOH + (P2 - P1).abs() / Pmax
        Pp, m = P2, m1
        # 4 power
        Ek = (1 - P.LOSS) * E0
        ch_max = torch.minimum(bmax, (P.SOC_MAX * self.Cb - Ek) / P.ETA_CH).clamp(min=0)
        dis_max = torch.minimum(bmax, P.ETA_DIS * (Ek - P.SOC_MIN * self.Cb)).clamp(min=0)
        ch_min = ((P.SOC_MIN * self.Cb - Ek) / P.ETA_CH).clamp(min=0)
        b_floor = torch.where(ch_min > 0, ch_min, -dis_max)
        b1 = b if raw else torch.maximum(torch.minimum(b, ch_max), b_floor)
        v_bat = (b - b1).abs() / bmax
        b = b1
        supply = cfw * self.Cw + cfpv * self.Cpv
        n_on = nof(Pp)
        nsb = nsb if raw else torch.minimum(nsb, (N - n_on).clamp(min=0))
        sb = P.F_SB * P.M_PEM * nsb
        gm = P.GAMMA * m
        comp = P.SP_COMP * (self.g(Pp, n_on) - gm).clamp(min=0)
        D = b + Pp + sb + comp + P.SP_MEOH * m - supply
        # a, b: less charging, then discharge
        tol = BIG if uns_free else tol
        b2 = b if uns_free else torch.maximum(b - D.clamp(min=0), b_floor)
        D = D - (b - b2)
        v_pow = (b - b2) / bmax
        b = b2
        # c: lower P_PEM as far as the tank allows
        short = D > tol
        Bud = supply - b - sb - P.SP_MEOH * m
        Pc = self._maxP_phi_le(Bud, Pp, gm, cd)
        Ptm = torch.minimum(self._minP_g_ge(gm - H0, cd), Pp)
        P3 = torch.where(short, torch.maximum(Pc, Ptm), Pp)
        n3 = nof(P3)
        D = b + P3 + sb + P.SP_COMP * (self.g(P3, n3) - gm).clamp(min=0) + P.SP_MEOH * m - supply
        # d: lower m_MeOH to its limit (and P_PEM with it)
        short = D > tol
        md = torch.maximum(m_lo, torch.minimum(m, self._solve_m(supply - b - sb, H0, cd)))
        m2 = torch.where(short, md, m)
        P4 = torch.where(short, torch.minimum(P3, self._minP_g_ge(P.GAMMA * m2 - H0, cd)), P3)
        v_pow = v_pow + (Pp - P4) / Pmax + (m - m2) / P.D_MEOH
        Pp, m = P4, m2
        # result of the hour
        n_on = nof(Pp)
        nsb = nsb if raw else torch.minimum(nsb, (N - n_on).clamp(min=0))
        mH2 = self.g(Pp, n_on) if h2_force is None else h2_force
        net = mH2 - P.GAMMA * m
        h_in, h_out = net.clamp(min=0), (-net).clamp(min=0)
        comp = P.SP_COMP * h_in
        D = b + Pp + sb + comp + P.SP_MEOH * m - supply
        P_uns, P_curt = D.clamp(min=0), (-D).clamp(min=0)
        P_ch, P_dis = b.clamp(min=0), (-b).clamp(min=0)
        E = Ek + P.ETA_CH * P_ch - P_dis / P.ETA_DIS
        H = H0 + net
        v_state = (-H).clamp(min=0) / self.Ch + (H - self.Ch).clamp(min=0) / self.Ch + ((P.SOC_MIN * self.Cb - E).clamp(min=0) + (E - P.SOC_MAX * self.Cb).clamp(min=0)) / self.Cb
        if hard and not raw:
            H = torch.minimum(H.clamp(min=0), self.Ch)
        n_up = (n_on - A).clamp(min=0)
        c_run = P.C_H2O * mH2 + P.C_CO2 * m + P.C_TIE * Pp
        c_uns = P.C_UNS * P_uns
        c_cold = P.C_COLD * n_up
        prod = s["prod"] + m / 1000.0
        short_t = zero
        if period_end is not None:
            short_t = torch.where(period_end, (req - prod).clamp(min=0), zero)
            prod = torch.where(period_end, zero, prod)
        ns = dict(E=E, H=H, m=m, n_on=n_on, n_sb=nsb, prod=prod)
        info = dict(P_PEM=Pp, m_MeOH=m, n_on=n_on, n_sb=nsb, n_up=n_up, m_H2=mH2, h_in=h_in, h_out=h_out, P_comp=comp,
                    P_ch=P_ch, P_dis=P_dis, P_uns=P_uns, P_curt=P_curt, E_bess=E, H_tank=H, supply=supply,
                    c_run=c_run, c_uns=c_uns, c_cold=c_cold, short_t=short_t, c_short=P.C_SHORT * short_t,
                    v_clip=v_clip, v_tank=v_tank, v_bat=v_bat, v_pow=v_pow, v_state=v_state)
        return ns, info


def label_actions(pk, rows, t, caps):
    """cleaned label -> the 4 actions, for run indices `rows` at hour index t (tensor or int)"""
    N, Cb = caps[:, 2], caps[:, 3]
    f = lambda k: pk[k][rows, t].to(caps.dtype)
    return torch.stack([f("P_PEM") / (P.M_PEM * N), f("m_MeOH"), (f("P_ch") - f("P_dis")) / (P.C_RATE * Cb), f("n_sb") / N], -1)


def label_state(pk, rows, t, caps):
    f = lambda k: pk[k][rows, t].to(caps.dtype)
    return dict(E=f("E_bess"), H=f("H_tank"), m=f("m_MeOH"), n_on=f("n_on"), n_sb=f("n_sb"), prod=torch.zeros_like(caps[:, 0]))
