"""Batch 6, step 0 (the cluster version): one plant hour as a tensor function on a state grid.

State  : tank H (nH levels, denser near empty), last methanol load (6 levels chosen so that every ramp edge is on the grid),
         warm modules A = on + standby (5 levels: 0 .. N). Battery is not a state: empty in the learning model, real when playing.
Action : load (6 grid loads inside the ramp; 21 + ramp floor when playing) x standby kept (0 / 3 / all idle, only with spare power)
         x electrolysis (all the power and tank allow / none / only so much that no module is cold-started).
         The scoring simulator ties the number of modules to the power (n = min(N, floor(P / 0.25))), so "modules on" is chosen through P.
Unserved power is possible only at the lowest load the ramp allows (the simulator lowers the load first).
Everything is in USD; tonnes are paid with a price level q, cost = running + 2000 x unserved + cold starts - price x tonnes.
"""
import torch

from . import params as P
from .sim import Sim, TOLN, EPS

LOADS = (250.0, 437.5, 625.0, 875.0, 1062.5, 1250.0)
NM, NA = len(LOADS), 5
PRICES = (0.0, 1000.0, 2000.0, 3000.0, 4000.0, 5000.0)
UNIT = P.F_SB * P.M_PEM
KT = 8192


def fills(nH, dev, dt=torch.float32):
    return torch.linspace(0, 1, nH, device=dev, dtype=dt) ** 1.5


class Plants:
    """capacities and inverse tables of the electrolyser curve, one row per plant"""

    def __init__(self, caps):
        self.caps = caps.double(); D = len(caps); dev = caps.device
        N = self.caps[:, 2]
        a, b = torch.tensor(P.PEM_A, device=dev, dtype=torch.float64), torch.tensor(P.PEM_B, device=dev, dtype=torch.float64)
        self.a, self.b = a.float(), b.float()
        self.tge, self.tle, self.tpsi = [torch.zeros(D, KT + 1, device=dev) for _ in range(3)]
        self.gmax, self.pmax = torch.zeros(D, device=dev, dtype=torch.float64), P.M_PEM * N
        self.psimax = torch.zeros_like(self.gmax)
        for d in range(D):
            Ps = torch.linspace(0, float(self.pmax[d]), 2 ** 19 + 1, device=dev, dtype=torch.float64)
            Ps = torch.where(Ps < P.P_MOD_MIN * (1 - TOLN), torch.zeros_like(Ps), Ps)
            n = torch.minimum(N[d], torch.floor(Ps / P.P_MOD_MIN + TOLN))
            gs = (a * Ps[:, None] + P.M_PEM * b * n[:, None]).amin(-1)
            gs = torch.where(n > 0, gs, torch.zeros_like(gs)).cummax(0).values
            psi = (Ps + P.SP_COMP * gs).cummax(0).values
            self.gmax[d], self.psimax[d] = gs[-1], psi[-1]
            y = torch.linspace(0, 1, KT + 1, device=dev, dtype=torch.float64)
            L = len(Ps) - 1
            self.tge[d] = Ps[torch.searchsorted(gs, y * gs[-1]).clamp(max=L)].float()
            self.tle[d] = Ps[(torch.searchsorted(gs, y * gs[-1], right=True) - 1).clamp(0, L)].float()
            self.tpsi[d] = Ps[(torch.searchsorted(psi, y * psi[-1], right=True) - 1).clamp(0, L)].float()

    def look(self, tab, ymax, d, y):
        """tab row d [B], y [B,...] -> linear interpolation"""
        sh = (-1,) + (1,) * (y.dim() - 1)
        x = (y / ymax[d].to(y.dtype).view(sh)).clamp(0, 1) * KT
        i = x.floor().clamp(max=KT - 1); f = (x - i).to(tab.dtype)
        k = d.view(sh) * (KT + 1) + i.long()
        t = tab.view(-1)
        return (t[k] * (1 - f) + t[k + 1] * f).to(y.dtype)

    def g(self, Pp, n):
        a, b = self.a.to(Pp.dtype), self.b.to(Pp.dtype)
        out = a[0] * Pp + P.M_PEM * b[0] * n
        for k in range(1, len(a)):
            out = torch.minimum(out, a[k] * Pp + P.M_PEM * b[k] * n)
        return torch.where(n > 0, out, torch.zeros_like(out))


def hour(pl, d, cfw, cfp, H, m, ncap, keep=(0.0, 3.0, 99.0), bat=None, bfix=None):
    """one hour for plant rows d [B], weather [B], tank H [B,nH], loads m [B,nm], warm-only limits ncap [B,nc] (modules; may be None).
    -> dict of tensors [B,nH,nm,J,E], E = all, none, then the nc warm limits (or only 'all' if ncap is None and keep has one entry)"""
    dt = H.dtype
    c = pl.caps[d].to(dt)
    v = lambda x: x.view(-1, 1, 1)
    Cw, Cpv, N, Cb, Ch = [v(x) for x in c.unbind(1)]
    sup = v(cfw.to(dt)) * Cw + v(cfp.to(dt)) * Cpv
    H, m = H[:, :, None], m[:, None, :]
    gm = P.GAMMA * m
    ava = sup - P.SP_MEOH * m
    need = (gm - H).clamp(min=0)
    Preq = pl.look(pl.tge, pl.gmax, d, need)
    left = ava - Preq
    if bat is None:
        ch = dis = torch.zeros_like(left)
    else:
        ch, dis = torch.minimum(left.clamp(min=0), v(bat[0])), torch.minimum((-left).clamp(min=0), bat[1] if bat[1].dim() == 3 else v(bat[1]))          # [B,1,nm]: discharge limit by load
    b = ch - dis if bfix is None else bfix
    spare = (left - ch).clamp(min=0) if bfix is None else (left - bfix.clamp(min=0)).clamp(min=0)
    rem = (ava - b).clamp(min=0)
    T = (Ch - H + gm)
    PT = pl.look(pl.tle, pl.gmax, d, T.clamp(min=0))
    u = lambda x: x[..., None, None]
    J = torch.tensor(keep, device=H.device, dtype=dt).view(1, 1, 1, -1, 1)
    nsb = torch.minimum(torch.minimum(J, u(N)), torch.floor(u(spare) / UNIT + 1e-6))
    if ncap is None:
        cap = u(P.M_PEM * N)
    else:
        q = torch.floor(ncap.to(dt) + 1e-6)
        lim = torch.where(q >= c[:, 2:3], P.M_PEM * c[:, 2:3], P.P_MOD_MIN * (q + 1) - EPS * 5)
        cap = torch.cat([P.M_PEM * c[:, 2:3], torch.zeros_like(c[:, 2:3]), lim], 1)[:, None, None, None, :]
    lo, NN, gmu = u(Preq), u(N), u(gm)
    nof = lambda x: torch.minimum(NN, torch.floor(x / P.P_MOD_MIN + 1e-3))
    for _ in range(2):
        bud = (u(rem) - UNIT * nsb).clamp(min=0)
        P0 = torch.minimum(bud, u(P.M_PEM * N))
        Pp = torch.where(pl.g(P0, nof(P0)) <= gmu, P0, torch.minimum(P0, pl.look(pl.tpsi, pl.psimax, d, bud + P.SP_COMP * gmu)))
        Pp = torch.minimum(torch.minimum(Pp, u(PT)), cap)
        Pp = torch.maximum(Pp, lo)
        Pp = torch.where(Pp < P.P_MOD_MIN * (1 - 1e-3), torch.zeros_like(Pp), Pp)
        n = nof(Pp)
        nsb = torch.minimum(nsb.expand_as(n), NN - n)
    g = pl.g(Pp, n)
    D = u(b) + Pp + UNIT * nsb + P.SP_COMP * (g - gmu).clamp(min=0) + P.SP_MEOH * u(m) - u(sup)
    uns = torch.where(D > 1e-4, D, torch.zeros_like(D))
    H1 = torch.minimum((u(H) + g - gmu).clamp(min=0), u(Ch))
    cost = P.C_H2O * g + P.C_CO2 * u(m) + P.C_TIE * Pp + P.C_UNS * uns
    return dict(H1=H1, n=n, nsb=nsb, P=Pp, uns=uns, cost=cost, b=b)


class Grid:
    LOW = False

    def __init__(self, pl, nH=48, prices=PRICES, joint=True):
        self.pl, self.nH, self.joint = pl, nH, joint
        dev = pl.caps.device; self.dev = dev
        self.f = fills(nH, dev)
        self.m = torch.tensor(LOADS, device=dev)
        self.q = torch.tensor(prices, device=dev); self.nq = len(prices)
        self.fa = torch.linspace(0, 1, NA, device=dev)
        m0, m1 = self.m[:, None], self.m[None]
        self.ok = (m1 - m0).abs() <= P.RAMP + 1e-3                       # [m0, m]
        self.mlo = torch.tensor([int(torch.nonzero(self.ok[i])[0]) for i in range(NM)], device=dev)
        self.shape = (nH, NM, NA, self.nq)

    def idx(self, H1, Ch):
        x = (H1 / Ch).clamp(0, 1) ** (1 / 1.5) * (self.nH - 1)
        i = x.floor().clamp(max=self.nH - 2).long()
        f0, f1 = self.f[i], self.f[i + 1]
        return i, (((H1 / Ch).to(self.f.dtype) - f0) / (f1 - f0)).clamp(0, 1)

    def value(self, V, i, fh, mi, A1, N):
        """V [B,nH,NM,NA,nq] at tank (i, fh), load index mi, warm modules A1 -> [..., nq]"""
        B = V.shape[0]
        x = (A1 / N).to(torch.float32).clamp(0, 1) * (NA - 1); j = x.floor().clamp(max=NA - 2).long(); fa = (x - j)[..., None]
        bi = torch.arange(B, device=self.dev).view((-1,) + (1,) * (i.dim() - 1))
        k = ((bi * self.nH + i) * NM + mi) * NA + j
        W = V.reshape(-1, V.shape[-1]); fh = fh[..., None]
        lo = W[k] * (1 - fa) + W[k + 1] * fa
        s = NM * NA
        hi = W[k + s] * (1 - fa) + W[k + s + 1] * fa
        return lo * (1 - fh) + hi * fh

    def backup(self, d, cfw, cfp, V, qb=None):
        """V [B,nH,NM,NA,nq] = value after the hour (USD) -> value before the hour, same shape"""
        c = self.pl.caps[d].float(); B = len(d)
        N = c[:, 2]; v5 = lambda x: x.view(-1, 1, 1, 1, 1)
        H = self.f[None] * c[:, 4:5]
        A = self.fa[None] * N[:, None]                                   # [B,NA]
        kw = dict(ncap=A) if self.joint else dict(ncap=None, keep=(3.0,))
        h = hour(self.pl, d, cfw, cfp, H, self.m[None].expand(B, NM), **kw)
        i, fh = self.idx(h["H1"], v5(c[:, 4]))
        mi = torch.arange(NM, device=self.dev).view(1, 1, -1, 1, 1).expand_as(i)
        Q = self.value(V, i, fh, mi, h["n"] + h["nsb"], v5(N)) + h["cost"][..., None] - (self.m / 1000.0).view(1, 1, -1, 1, 1, 1) * (self.q if qb is None else qb.view(B, 1, 1, 1, 1, -1))
        bad = (h["uns"] > 1e-3)[..., None]
        out = torch.empty(B, self.nH, NM, NA, V.shape[-1], device=self.dev)
        for ia in range(NA):
            cold = P.C_COLD * (h["n"] - A[:, ia].view(-1, 1, 1, 1, 1)).clamp(min=0)[..., None]
            if self.joint:
                e = [0, 1, 2 + ia]
                Qa, ba = (Q + cold)[..., e, :], bad[..., e, :]
            else:
                Qa, ba = Q + cold, bad
            Qs = torch.where(ba, torch.full_like(Qa, 1e12), Qa).amin((3, 4))         # [B,nH,NM,nq]: only without unserved power
            Qa = Qa.amin((3, 4))                                                     # unserved allowed: only at the ramp floor
            for im in range(NM):
                out[:, :, im, ia] = torch.minimum(Qs[:, :, self.ok[im]].amin(2), Qa[:, :, self.mlo[im]])
        return out

    def follow(self, d, cfw, cfp, C, J):
        """the action is chosen with C (value of the state after the hour as the policy believes it), the cost is booked with J (what the path really
        brings): both [B,nH,NM,NA,nq] -> J before the hour"""
        c = self.pl.caps[d].float(); B = len(d)
        N = c[:, 2]; v5 = lambda x: x.view(-1, 1, 1, 1, 1)
        H = self.f[None] * c[:, 4:5]; A = self.fa[None] * N[:, None]
        kw = dict(ncap=A) if self.joint else dict(ncap=None, keep=(3.0,))
        h = hour(self.pl, d, cfw, cfp, H, self.m[None].expand(B, NM), **kw)
        i, fh = self.idx(h["H1"], v5(c[:, 4]))
        mi = torch.arange(NM, device=self.dev).view(1, 1, -1, 1, 1).expand_as(i)
        X = self.value(torch.cat([C, J], -1), i, fh, mi, h["n"] + h["nsb"], v5(N)) + h["cost"][..., None] - (self.m / 1000.0).view(1, 1, -1, 1, 1, 1) * self.q.repeat(2)
        bad = (h["uns"] > 1e-3)[..., None]
        nq = self.nq; out = torch.empty(B, self.nH, NM, NA, nq, device=self.dev)
        for ia in range(NA):
            Y = X + P.C_COLD * (h["n"] - A[:, ia].view(-1, 1, 1, 1, 1)).clamp(min=0)[..., None]
            ba = bad
            if self.joint:
                e = [0, 1, 2 + ia]; Y, ba = Y[..., e, :], bad[..., e, :]
            Y = Y.flatten(3, 4); ba = ba.flatten(3, 4)                                 # [B,nH,NM,K,2nq]
            Q, R = Y[..., :nq], Y[..., nq:]
            v1, k1 = torch.where(ba, torch.full_like(Q, 1e12), Q).min(3); r1 = R.gather(3, k1[:, :, :, None])[:, :, :, 0]
            v2, k2 = Q.min(3); r2 = R.gather(3, k2[:, :, :, None])[:, :, :, 0]
            for im in range(NM):
                w, k = v1[:, :, self.ok[im]].min(2); r = r1[:, :, self.ok[im]].gather(2, k[:, :, None])[:, :, 0]
                out[:, :, im, ia] = torch.where(w <= v2[:, :, self.mlo[im]], r, r2[:, :, self.mlo[im]])
        return out

    def act(self, d, s, cfw, cfp, V, vt, nl=21, fix=None, table=None):
        """best action of the real state s (dict of the simulator) with the value V [B,nH,NM,NA,nq] of the state after this hour (USD), price vt [B].
        joint: the 4 actions for Sim.step; otherwise the wished load for heads.dispatch"""
        c = self.pl.caps[d].float(); B = len(d); f = lambda x: x.float()
        N = c[:, 2]; v5 = lambda x: x.view(-1, 1, 1, 1, 1)
        m0 = f(s["m"]); lo = (m0 - P.RAMP).clamp(min=P.M_MIN)[:, None]; hi = (m0 + P.RAMP).clamp(max=P.M_MAX)[:, None]
        g = torch.linspace(P.M_MIN, P.M_MAX, nl, device=self.dev)[None].expand(B, nl)
        m = torch.cat([lo, hi, g], 1)
        if fix is not None: m = fix.float()[:, None]                      # the load is given (control): only the electrolyser and the warm modules are chosen
        ok = (m >= lo - 1e-3) & (m <= hi + 1e-3) if fix is None else torch.ones_like(m, dtype=torch.bool)
        Ek = (1 - P.LOSS) * f(s["E"]); bmax = P.C_RATE * c[:, 3]
        chm = torch.minimum(bmax, (P.SOC_MAX * c[:, 3] - Ek) / P.ETA_CH).clamp(min=0); dim = torch.minimum(bmax, P.ETA_DIS * (Ek - P.SOC_MIN * c[:, 3])).clamp(min=0)
        A = f(s["n_on"] + s["n_sb"])[:, None]
        kw = dict(ncap=A) if self.joint else dict(ncap=None, keep=(3.0,))
        if Grid.LOW: dim = torch.cat([dim[:, None], torch.zeros(B, m.shape[1] - 1, device=self.dev, dtype=dim.dtype)], 1)[:, None]          # B1: the battery discharges only for the lowest allowed load (index 0) and the electrolysis it needs with an empty tank
        h = hour(self.pl, d, cfw, cfp, f(s["H"])[:, None], m, bat=(chm, dim), **kw)

        kq = torch.bucketize(vt.float().contiguous(), self.q[1:-1].contiguous()) if self.nq > 1 else torch.zeros(B, dtype=torch.long, device=self.dev)
        if self.nq > 1:
            wq = ((vt.float() - self.q[kq]) / (self.q[kq + 1] - self.q[kq])).clamp(0, 1).view(-1, 1, 1, 1)
            Bi = torch.arange(B, device=self.dev)
            V = (V[Bi, ..., kq] * (1 - wq) + V[Bi, ..., kq + 1] * wq)[..., None]
        i, fh = self.idx(h["H1"], v5(c[:, 4]))
        x = m.contiguous(); j = (torch.searchsorted(self.m, x, right=True) - 1).clamp(0, NM - 2)
        fm = ((x - self.m[j]) / (self.m[j + 1] - self.m[j])).clamp(0, 1).view(B, 1, -1, 1, 1); j = j.view(B, 1, -1, 1, 1).expand_as(i)
        A1 = h["n"] + h["nsb"]
        val = (self.value(V, i, fh, j, A1, v5(N)) * (1 - fm[..., None]) + self.value(V, i, fh, j + 1, A1, v5(N)) * fm[..., None])[..., 0]
        cost = h["cost"] + P.C_COLD * (h["n"] - A.view(-1, 1, 1, 1, 1)).clamp(min=0) - vt.float().view(-1, 1, 1, 1, 1) * m.view(B, 1, -1, 1, 1) / 1000.0 + val
        floor_ = torch.zeros_like(m, dtype=torch.bool); floor_[:, 0] = True
        bad = ~ok.view(B, 1, -1, 1, 1) | ((h["uns"] > 1e-3) & ~floor_.view(B, 1, -1, 1, 1))
        cost = torch.where(bad, torch.full_like(cost, 1e30), cost)
        if table is not None:                                             # G6: cost of every action with V and with the booked value `table`, same shapes
            U = table
            if self.nq > 1: U = (U[Bi, ..., kq] * (1 - wq) + U[Bi, ..., kq + 1] * wq)[..., None]
            v2 = (self.value(U, i, fh, j, A1, v5(N)) * (1 - fm[..., None]) + self.value(U, i, fh, j + 1, A1, v5(N)) * fm[..., None])[..., 0]
            return cost.reshape(B, -1), (cost - val + v2).reshape(B, -1), bad.expand_as(cost).reshape(B, -1)
        k = cost.reshape(B, -1).argmin(1, keepdim=True)
        pick = lambda y: y.expand_as(cost).reshape(B, -1).gather(1, k)[:, 0]
        load = pick(m.view(B, 1, -1, 1, 1))
        if not self.joint:
            return load
        return torch.stack([pick(h["P"]) / (P.M_PEM * N), load, pick(h["b"][..., None, None]) / bmax, pick(h["nsb"]) / N], -1)


# ---------------- step 0 ----------------
def sweep(G, d, W, S, keep=True, dtype=torch.float32):
    """hindsight sweep over whole series W, S [B,T] (cf wind, cf pv), end value 0. -> values after every hour [T,...] (relative), offsets"""
    B, T = W.shape
    V = torch.zeros((B,) + G.shape, device=G.dev); off = torch.zeros(B, G.nq, device=G.dev, dtype=torch.float64)
    out = torch.empty((T, B) + G.shape, device=G.dev, dtype=dtype) if keep else None
    for t in range(T - 1, -1, -1):
        if keep: out[t] = V
        V = G.backup(d, W[:, t], S[:, t], V)
        r = V[:, 0, 0, 0].clone(); off += r.double(); V = V - r[:, None, None, None]
    return out, V, off


def step0():
    import time
    from .store import Store
    from .heads import dispatch
    dev = "cuda"; st = Store(dev)
    real = torch.nonzero(st.is_real & ~st.is_val & (st.source_year != 2014) & (st.source_year != 2015)).flatten()
    rows = real[[0, 5, 10]]; B = len(rows); T = 8760
    pl = Plants(st.caps64[rows]); d = torch.arange(B, device=dev)
    print("runs", [(int(st.source_year[r]), int(st.design[r])) for r in rows], "plants", [[round(float(x), 1) for x in st.caps64[r]] for r in rows])
    W, S = st.cf_wind[rows, :T], st.cf_pv[rows, :T]
    lab = lambda k: getattr(st, k)[rows, (st.n[rows] - 1)].double()
    s0 = lambda: dict(E=lab("E_bess"), H=lab("H_tank"), m=lab("m_MeOH"), n_on=lab("n_on"), n_sb=lab("n_sb"), prod=torch.zeros(B, device=dev, dtype=torch.float64))
    sim = Sim(st.caps64[rows], hard=True); gen = torch.Generator(device=dev).manual_seed(0)
    # 1 hour by hour: random joint actions, the state of the simulator is given to the grid function every hour
    s = s0(); err = {k: [] for k in ("H kg", "m kg/h", "warm", "unserved MW", "cost USD")}; tot = torch.zeros(2, B, device=dev, dtype=torch.float64)
    C = st.caps64[rows]
    for t in range(T):
        Ek = (1 - P.LOSS) * s["E"]; bmax = P.C_RATE * C[:, 3]
        chm = torch.minimum(bmax, (P.SOC_MAX * C[:, 3] - Ek) / P.ETA_CH).clamp(min=0); dim = torch.minimum(bmax, P.ETA_DIS * (Ek - P.SOC_MIN * C[:, 3])).clamp(min=0)
        lo = (s["m"] - P.RAMP).clamp(min=P.M_MIN); hi = (s["m"] + P.RAMP).clamp(max=P.M_MAX)
        fill = (s["H"] / C[:, 4])
        u = torch.rand(B, generator=gen, device=dev); m = torch.maximum(lo, torch.minimum(hi, 250 + 1000 * fill * (0.5 + u)))
        A = s["n_on"] + s["n_sb"]
        ms = torch.stack([m, lo], 1)
        h = hour(pl, d, W[:, t], S[:, t], s["H"][:, None], ms, A[:, None], bat=(chm, dim))
        j, e = torch.randint(3, (B,), generator=gen, device=dev), torch.randint(3, (B,), generator=gen, device=dev)
        bi = d
        im = (h["uns"][bi, 0, 0, j, e] > 1e-3).long()               # needs unserved power: go to the ramp floor
        gx = lambda k: h[k][bi, 0, im, j, e]
        a = torch.stack([gx("P") / (P.M_PEM * C[:, 2]), ms[bi, im], h["b"][bi, 0, im] / bmax, gx("nsb") / C[:, 2]], -1)
        s2, i = sim.step(s, a, W[:, t].double(), S[:, t].double())
        c1 = gx("cost") + P.C_COLD * (gx("n") - A).clamp(min=0); c2 = i["c_run"] + i["c_uns"] + i["c_cold"]
        tot[0] += c1; tot[1] += c2
        for k, x, y in (("H kg", gx("H1"), s2["H"]), ("m kg/h", ms[bi, im], s2["m"]), ("warm", gx("n") + gx("nsb"), s2["n_on"] + s2["n_sb"]), ("unserved MW", gx("uns"), i["P_uns"]), ("cost USD", c1, c2)):
            err[k].append((x - y).abs())
        s = s2
    print("1. hour by hour, random actions, same state every hour: mean / 99.9 % / max absolute difference")
    for k, v in err.items():
        v = torch.stack(v).flatten(); print(f"   {k:12s} {v.mean():.5f} / {v.quantile(0.999):.4f} / {v.max():.4f}")
    print("   annual cost, USD per tonne required: grid function", [round(float(x), 3) for x in tot[0] / 8760], "simulator", [round(float(x), 3) for x in tot[1] / 8760], flush=True)
    # 2 hindsight sweep, 48 / 96 levels, then played in the simulator


    for joint in (False, True):
        for nH in (48, 96):
            G = Grid(pl, nH, prices=(500.0, 2000.0, 5000.0), joint=joint); tic = time.time()
            Vs, V, off = sweep(G, d, W, S, dtype=torch.float32 if nH == 48 else torch.float32); torch.cuda.synchronize(); sec = time.time() - tic
            i, fh = G.idx(lab("H_tank").float()[:, None], C[:, 4:5].float())
            mi = (torch.searchsorted(G.m, lab("m_MeOH").float().contiguous(), right=True) - 1).clamp(0, NM - 2)[:, None]
            f2 = ((lab("m_MeOH").float()[:, None] - G.m[mi]) / (G.m[mi + 1] - G.m[mi]))[..., None].clamp(0, 1)
            A = (lab("n_on") + lab("n_sb")).float()[:, None]
            v0 = (G.value(V, i, fh, mi, A, C[:, 2:3].float()) * (1 - f2) + G.value(V, i, fh, mi + 1, A, C[:, 2:3].float()) * f2)[:, 0].double() + off       # [B,nq]
            for q in range(G.nq):
                s = s0(); acc = torch.zeros(4, B, device=dev, dtype=torch.float64); vt = torch.full((B,), float(G.q[q]), device=dev)
                for t in range(T):
                    x = G.act(d, s, W[:, t], S[:, t], Vs[t], vt)
                    a = x.double() if joint else dispatch(sim, s, x.double(), W[:, t], S[:, t])
                    s, i_ = sim.step(s, a, W[:, t].double(), S[:, t].double())
                    acc[0] += i_["c_run"] + i_["c_uns"] + i_["c_cold"]; acc[1] += i_["m_MeOH"] / 1000; acc[2] += i_["P_uns"]; acc[3] += i_["n_up"]
                simv = acc[0] - vt * acc[1]
                sc = (acc[0] + P.C_SHORT * (8760 - acc[1]).clamp(min=0)) / 8760
                r = lambda z: [round(float(y), 1) for y in z]
                print(f"2. {'joint' if joint else 'load only + layer'} nH {nH} price {vt[0]:.0f}: grid minus simulator, USD/t {r((v0[:, q] - simv) / 8760)} | annual score in the simulator {r(sc)} production {r(acc[1])} unserved {r(acc[2])} cold {r(acc[3])} | sweep {sec:.0f} s", flush=True)
            del Vs; torch.cuda.empty_cache()
    m = lambda k: getattr(st, k)[rows, :T].double()
    print("LP label: production", [round(float(x), 1) for x in m("m_MeOH").sum(1) / 1000], "unserved", [round(float(x), 1) for x in m("P_uns").sum(1)])
    from .closed import LabelActor
    from .eval2 import run
    pr = torch.load(P.ROOT / "out" / "eval_annual" / "_profile.pt")
    o = run(st, LabelActor(st), rows, pr["share"].to(dev), pr["rlo"], pr["rhi"])
    print("LP label in the simulator, annual score", [round(float(x), 1) for x in o["cost_usd_t"]])


if __name__ == "__main__":
    step0()
