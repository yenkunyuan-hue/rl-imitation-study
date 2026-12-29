"""Planner of batch 21 with the number of modules as a choice: rl1/grid.py hour / backup / act, with a believed curve per plant-year instead of the present one.
Believed: one-module curve y(p) on a grid (per run), gains of the modules best first, K_n = sum of the first n. For at most c modules the plant makes g_c(P) = max over n <= c, .25 n <= P <= 2.5 n of K_n y(P / n).
Electrolysis options as before: all modules allowed, none, only as many as are warm (now with up to 2.5 MW each, before: only as much power as did not start another module)."""
import torch
from .. import params as P
from ..grid import LOADS, NA, NM, UNIT, Grid, Plants, hour as hour0
from .plant import NX

M_ = 130 * 64; KT = 4096; NY = 2048          # P grid 0 .. 32.5 MW (.25 MW = 64 steps), inverse tables, p grid of the one-module curve


SPAN = [(min(q), max(q) + 1) for q in ([j for j, b in enumerate(LOADS) if abs(a - b) <= P.RAMP + 1e-3] for a in LOADS)]          # loads inside the ramp from every load: a slice, no waiting for the card


class Belief:
    """y [R,NY+1] on p = .25 .. 2.5; k [R,13] gains, best first (0 = no module). R rows = runs. tied (test only): n = min(N, floor(P / .25)) as in the present simulator, and "only warm modules" = no more power than starts no other module"""
    def __init__(self, y, k, N, tied=False):
        dv = y.device; self.R, self.N = len(y), N.long(); self.y = y.float(); self.K = torch.cat([torch.zeros_like(k[:, :1]), k.cumsum(1)], 1).float(); self.k = k.float(); Pg = torch.linspace(0, P.M_PEM * NX, M_ + 1, device=dv); self.top = P.M_PEM * NX; G = torch.zeros(self.R, NX + 1, M_ + 1, device=dv); I = torch.zeros(self.R, NX + 1, M_ + 1, dtype=torch.uint8, device=dv); best = torch.zeros(self.R, M_ + 1, device=dv); at = torch.zeros(self.R, M_ + 1, dtype=torch.uint8, device=dv)
        for n in range(1, NX + 1):
            v = self.K[:, n:n + 1] * self.one(torch.arange(self.R, device=dv)[:, None], (Pg / n)[None]); ok = ((Pg >= P.P_MOD_MIN * n - 1e-5) & (Pg <= P.M_PEM * n + 1e-5))[None] & (n <= self.N)[:, None]; ok = ok & (torch.minimum(torch.floor(Pg / P.P_MOD_MIN + 1e-4)[None], self.N[:, None]) == n) if tied else ok; v = torch.where(ok, v, torch.zeros_like(v)); b = v > best; best = torch.where(b, v, best); at = torch.where(b, torch.full_like(at, n), at); G[:, n] = best; I[:, n] = at
        if tied: G[:, 1:] = best[:, None]; I[:, 1:] = at[:, None]
        self.I = I.flatten(); cn = torch.minimum(torch.arange(NX + 1, device=dv)[None], self.N[:, None]); capP = cn * P.M_PEM
        if tied: capP = torch.where((cn > 0) & (cn < self.N[:, None]), P.P_MOD_MIN * (cn + 1) - self.top / M_, capP.double()).float()
        self.capP = capP; last = (capP / self.top * M_).round().long(); self.gmax = G.gather(2, last[..., None])[..., 0].clamp(min=1e-6); lim = Pg[None, None] <= capP[..., None] + 1e-5; G = torch.where(lim, G, self.gmax[..., None]).cummax(2).values; psi = (Pg + P.SP_COMP * G); self.psimax = psi.gather(2, last[..., None])[..., 0].clamp(min=1e-6); u = torch.linspace(0, 1, KT + 1, device=dv)
        f = lambda T, mx, right: Pg[(torch.searchsorted(T.contiguous(), (mx[..., None] * u).contiguous(), right=right) - int(right)).clamp(0, M_)]; m2 = capP[..., None].float(); self.tge, self.tle, self.tpsi = [torch.minimum(t, m2).flatten() for t in (f(G, self.gmax, False), f(G, self.gmax, True), f(psi, self.psimax, True))]

    def one(self, r, p):
        """one module of run r at p"""
        x = ((p - P.P_MOD_MIN) / (P.M_PEM - P.P_MOD_MIN)).clamp(0, 1) * NY; i = x.floor().clamp(max=NY - 1).long(); j = r * (NY + 1) + i; Y = self.y.view(-1); return Y[j] + (Y[j + 1] - Y[j]) * (x - i)

    def look(self, tab, mx, rc, v): m = mx.view(-1)[rc]; x = (v / m).clamp(0, 1) * KT; i = x.floor().clamp(max=KT - 1); f = x - i; j = rc * (KT + 1) + i.long(); return tab[j] * (1 - f) + tab[j + 1] * f

    def n(self, rc, Pp): i = (Pp / self.top * M_ + 1e-2).floor().long().clamp(0, M_); n = self.I[rc * (M_ + 1) + i].float(); return torch.where(Pp > 0, torch.maximum(torch.minimum(n, torch.floor(Pp / P.P_MOD_MIN + 1e-3)), torch.ceil(Pp / P.M_PEM - 1e-3)), torch.zeros_like(n))

    def g(self, r, Pp, n): return self.K.view(-1)[r * (NX + 1) + n.long()] * self.one(r, Pp / n.clamp(min=1)) * (n > 0)


def hour(B, caps, cfw, cfp, H, m, ncap, bat=None, keep=(0.0, 3.0, 99.0)):
    """as grid.hour; B Belief with one row per run, ncap [R,nc] warm modules. -> [R,nH,nm,J,E]"""
    v = lambda x: x.view(-1, 1, 1); u = lambda x: x[..., None, None]; Cw, Cpv, N, Cb, Ch = [v(x) for x in caps.unbind(1)]; sup = v(cfw) * Cw + v(cfp) * Cpv; H, m = H[:, :, None], m[:, None, :]; gm = P.GAMMA * m; ava = sup - P.SP_MEOH * m; r = torch.arange(B.R, device=H.device); r3 = r.view(-1, 1, 1); rN = r3 * (NX + 1) + N.long(); Preq = B.look(B.tge, B.gmax, rN, (gm - H).clamp(min=0)); left = ava - Preq
    if bat is None: ch = dis = torch.zeros_like(left)
    else: ch, dis = torch.minimum(left.clamp(min=0), v(bat[0])), torch.minimum((-left).clamp(min=0), bat[1] if bat[1].dim() == 3 else v(bat[1]))
    b = ch - dis; spare = (left - ch).clamp(min=0); rem = (ava - b).clamp(min=0); T = Ch - H + gm; J = torch.tensor(keep, device=H.device).view(1, 1, 1, -1, 1); nsb = torch.minimum(torch.minimum(J, u(N)), torch.floor(u(spare) / UNIT + 1e-6)); c = torch.cat([caps[:, 2:3], torch.zeros_like(caps[:, 2:3]), torch.minimum(torch.floor(ncap + 1e-6), caps[:, 2:3])], 1).long(); rc = (r[:, None] * (NX + 1) + c)[:, None, None, None, :]; cap = B.capP.gather(1, c)[:, None, None, None, :]; r5 = r.view(-1, 1, 1, 1, 1); lo, NN, gmu = u(Preq), u(N), u(gm); PT = B.look(B.tle, B.gmax, rc, u(T.clamp(min=0)))
    for _ in range(2):
        bud = (u(rem) - UNIT * nsb).clamp(min=0); P0 = torch.minimum(bud, cap); n0 = B.n(rc, P0); Pp = torch.where(B.g(r5, P0, n0) <= gmu, P0, torch.minimum(P0, B.look(B.tpsi, B.psimax, rc, bud + P.SP_COMP * gmu))); Pp = torch.minimum(Pp, PT); forced = Pp < lo; Pp = torch.where(forced, lo, Pp); Pp = torch.where(Pp < P.P_MOD_MIN * (1 - 1e-3), torch.zeros_like(Pp), Pp); n = B.n(torch.where(forced, u(rN), rc), Pp); nsb = torch.minimum(nsb.expand_as(n), NN - n)
    g = B.g(r5, Pp, n); D = u(b) + Pp + UNIT * nsb + P.SP_COMP * (g - gmu).clamp(min=0) + P.SP_MEOH * u(m) - u(sup); uns = torch.where(D > 1e-4, D, torch.zeros_like(D)); H1 = torch.minimum((u(H) + g - gmu).clamp(min=0), u(Ch)); return dict(H1=H1, n=n, nsb=nsb, P=Pp, uns=uns, cost=P.C_H2O * g + P.C_CO2 * u(m) + P.C_TIE * Pp + P.C_UNS * uns, b=b, g=g)


class Free:
    """backup and act with a Belief. cold: share of its first hour a cold module loses in the plan (number or one per run; B: a module long off, R1a and R1b: mean of the starts recorded so far)"""
    def __init__(self, G, caps, bel, cold=0.): self.G, self.caps, self.bel, self.cold = G, caps.float(), bel, torch.as_tensor(cold, device=caps.device).float().expand(len(caps)); self.any = bool((self.cold > 0).any())

    def backup(self, cfw, cfp, V, qb):
        G, c, B = self.G, self.caps, len(self.caps); N = c[:, 2]; v5 = lambda x: x.view(-1, 1, 1, 1, 1); A = G.fa[None] * N[:, None]; h = hour(self.bel, c, cfw.float(), cfp.float(), G.f[None] * c[:, 4:5], G.m[None].expand(B, NM), A); i, fh = G.idx(h["H1"], v5(c[:, 4])); mi = torch.arange(NM, device=G.dev).view(1, 1, -1, 1, 1).expand_as(i); own = h["cost"][..., None] - (G.m / 1000.0).view(1, 1, -1, 1, 1, 1) * qb.view(B, 1, 1, 1, 1, -1); Q = G.value(V, i, fh, mi, h["n"] + h["nsb"], v5(N)) + own; bad = (h["uns"] > 1e-3)[..., None]; out = torch.empty(B, G.nH, NM, NA, V.shape[-1], device=G.dev)
        for ia in range(NA):
            up = (h["n"] - v5(A[:, ia])).clamp(min=0); cold = P.C_COLD * up[..., None]; e = [0, 1, 2 + ia]; Qa, ba = (Q + cold)[..., e, :], bad[..., e, :]
            if self.any:          # the first hour of cold modules makes less hydrogen
                e2 = slice(0, 2); H2 = (h["H1"] - v5(self.cold) * h["g"] * up / h["n"].clamp(min=1))[..., e2].clamp(min=0); j, fj = G.idx(H2, v5(c[:, 4])); Qa = torch.cat([G.value(V, j, fj, mi[..., e2], (h["n"] + h["nsb"])[..., e2], v5(N)) + own[..., e2, :] + cold[..., e2, :], Qa[..., 2:, :]], -2)
            Qs = torch.where(ba, torch.full_like(Qa, 1e12), Qa).amin((3, 4)); Qa = Qa.amin((3, 4))
            for im, (l, u) in enumerate(SPAN): out[:, :, im, ia] = torch.minimum(Qs[:, :, l:u].amin(2), Qa[:, :, l])
        return out

    def act(self, s, A, cfw, cfp, V, vt, lost=None, nl=21):
        """V [R,nH,NM,NA,1]; A warm modules now; lost [R,14]: gain lost if the first n modules run, some of them cold. -> dict for RPlant.step. Battery rule B1"""
        G, c, B, f = self.G, self.caps, len(self.caps), lambda x: x.float(); N = c[:, 2]; v5 = lambda x: x.view(-1, 1, 1, 1, 1); m0 = f(s["m"]); lo = (m0 - P.RAMP).clamp(min=P.M_MIN)[:, None]; hi = (m0 + P.RAMP).clamp(max=P.M_MAX)[:, None]; m = torch.cat([lo, hi, torch.linspace(P.M_MIN, P.M_MAX, nl, device=G.dev)[None].expand(B, nl)], 1); ok = (m >= lo - 1e-3) & (m <= hi + 1e-3); Ek = (1 - P.LOSS) * f(s["E"]); bmax = P.C_RATE * c[:, 3]; chm = torch.minimum(bmax, (P.SOC_MAX * c[:, 3] - Ek) / P.ETA_CH).clamp(min=0); dim = torch.minimum(bmax, P.ETA_DIS * (Ek - P.SOC_MIN * c[:, 3])).clamp(min=0)
        if Grid.LOW: dim = torch.cat([dim[:, None], torch.zeros(B, m.shape[1] - 1, device=G.dev)], 1)[:, None]
        A = f(A)[:, None]; h = hour(self.bel, c, f(cfw), f(cfp), f(s["H"])[:, None], m, A, bat=(chm, dim)); H1 = h["H1"]; r = torch.arange(B, device=G.dev).view(-1, 1, 1, 1, 1)
        if lost is not None: H1 = (H1 - f(lost).view(-1)[r * (NX + 1) + h["n"].long()] * self.bel.one(r, h["P"] / h["n"].clamp(min=1)) * (h["n"] > 0)).clamp(min=0)
        i, fh = G.idx(H1, v5(c[:, 4])); x = m.contiguous(); j = (torch.searchsorted(G.m, x, right=True) - 1).clamp(0, NM - 2); fm = ((x - G.m[j]) / (G.m[j + 1] - G.m[j])).clamp(0, 1).view(B, 1, -1, 1, 1); j = j.view(B, 1, -1, 1, 1).expand_as(i); A1 = h["n"] + h["nsb"]; val = (G.value(V, i, fh, j, A1, v5(N)) * (1 - fm[..., None]) + G.value(V, i, fh, j + 1, A1, v5(N)) * fm[..., None])[..., 0]
        cost = h["cost"] + P.C_COLD * (h["n"] - v5(A)).clamp(min=0) - vt.float().view(-1, 1, 1, 1, 1) * m.view(B, 1, -1, 1, 1) / 1000.0 + val; fl = torch.zeros_like(m, dtype=torch.bool); fl[:, 0] = True; bad = ~ok.view(B, 1, -1, 1, 1) | ((h["uns"] > 1e-3) & ~fl.view(B, 1, -1, 1, 1)); cost = torch.where(bad, torch.full_like(cost, 1e30), cost); k = cost.reshape(B, -1).argmin(1, keepdim=True); pick = lambda y: y.expand_as(cost).reshape(B, -1).gather(1, k)[:, 0].double(); return dict(P=pick(h["P"]), m=pick(m.view(B, 1, -1, 1, 1)), b=pick(h["b"][..., None, None]), nsb=pick(h["nsb"]), n=pick(h["n"]))


class Tied:
    """R0: the present planner, rl1/grid.py as it is"""
    def __init__(self, G, caps, d): self.G, self.caps, self.d = G, caps.float(), d

    def backup(self, cfw, cfp, V, qb):
        """grid.Grid.backup (joint), only written without boolean indices"""
        G, c, B = self.G, self.caps, len(self.d); N = c[:, 2]; v5 = lambda x: x.view(-1, 1, 1, 1, 1); A = G.fa[None] * N[:, None]; h = hour0(G.pl, self.d, cfw, cfp, G.f[None] * c[:, 4:5], G.m[None].expand(B, NM), ncap=A); i, fh = G.idx(h["H1"], v5(c[:, 4])); mi = torch.arange(NM, device=G.dev).view(1, 1, -1, 1, 1).expand_as(i); Q = G.value(V, i, fh, mi, h["n"] + h["nsb"], v5(N)) + h["cost"][..., None] - (G.m / 1000.0).view(1, 1, -1, 1, 1, 1) * qb.view(B, 1, 1, 1, 1, -1); bad = (h["uns"] > 1e-3)[..., None]; out = torch.empty(B, G.nH, NM, NA, V.shape[-1], device=G.dev)
        for ia in range(NA):
            e = [0, 1, 2 + ia]; Qa = (Q + P.C_COLD * (h["n"] - v5(A[:, ia])).clamp(min=0)[..., None])[..., e, :]; Qs = torch.where(bad[..., e, :], torch.full_like(Qa, 1e12), Qa).amin((3, 4)); Qa = Qa.amin((3, 4))
            for im, (l, u) in enumerate(SPAN): out[:, :, im, ia] = torch.minimum(Qs[:, :, l:u].amin(2), Qa[:, :, l])
        return out

    def act(self, s, A, cfw, cfp, V, vt, lost=None): c = self.caps.double(); a = self.G.act(self.d, dict(E=s["E"], H=s["H"], m=s["m"], n_on=A.double(), n_sb=torch.zeros_like(s["m"])), cfw, cfp, V, vt).double(); return dict(P=a[:, 0] * P.M_PEM * c[:, 2], m=a[:, 1], b=a[:, 2] * P.C_RATE * c[:, 3], nsb=torch.round(a[:, 3] * c[:, 2]), n=None)
