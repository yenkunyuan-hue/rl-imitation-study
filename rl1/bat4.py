"""Batch 11, N6: hour model with the battery level as a state (4 levels) and two ways to run the battery in an hour:
rule : surplus in, deficit out; modules are kept warm only from what the wind and sun leave (as in E)
warm : no charging; deficit AND keeping modules warm may come from the battery, the electrolyser takes what is left of wind and sun
(giving up electrolyser power for keep-warm is already possible in both: standby is served before the electrolyser). Costs are booked in three parts: unserved energy + cold starts | missing tonnes (tonne price x tonnes) | running cost.
Same method as rl1/fast.py: the choice for many hours at once, the booking hour by hour. check: python -m rl1.bat4"""
import time

import torch

from . import params as P
from .grid import EPS, NA, NM, UNIT, hour

NE, NO, NHD = 4, 2, 3


def limits(pl, d, E):
    Cb = pl.caps[d, 3].float(); Ek = (1 - P.LOSS) * E; bm = P.C_RATE * Cb
    return Ek, torch.minimum(bm, (P.SOC_MAX * Cb - Ek) / P.ETA_CH).clamp(min=0), torch.minimum(bm, P.ETA_DIS * (Ek - P.SOC_MIN * Cb)).clamp(min=0)


def hourw(pl, d, cfw, cfp, H, m, ncap, di, keep=(0.0, 3.0, 99.0)):
    """rl1/grid.py hour() for the way `warm`: b has the shape of the options [B,nH,nm,J,E]"""
    dt = H.dtype; c = pl.caps[d].to(dt); v = lambda x: x.view(-1, 1, 1); Cw, Cpv, N, Cb, Ch = [v(x) for x in c.unbind(1)]; sup = v(cfw.to(dt)) * Cw + v(cfp.to(dt)) * Cpv; H, m = H[:, :, None], m[:, None, :]; gm = P.GAMMA * m; ava = sup - P.SP_MEOH * m; Preq = pl.look(pl.tge, pl.gmax, d, (gm - H).clamp(min=0)); left = ava - Preq; u = lambda x: x[..., None, None]; D5 = u(v(di))
    PT = pl.look(pl.tle, pl.gmax, d, (Ch - H + gm).clamp(min=0)); J = torch.tensor(keep, device=H.device, dtype=dt).view(1, 1, 1, -1, 1); nsb = torch.minimum(torch.minimum(J, u(N)), torch.floor((u(left) + D5).clamp(min=0) / UNIT + 1e-6)); q = torch.floor(ncap.to(dt) + 1e-6); lim = torch.where(q >= c[:, 2:3], P.M_PEM * c[:, 2:3], P.P_MOD_MIN * (q + 1) - EPS * 5); cap = torch.cat([P.M_PEM * c[:, 2:3], torch.zeros_like(c[:, 2:3]), lim], 1)[:, None, None, None, :]
    lo, NN, gmu = u(Preq), u(N), u(gm); nof = lambda x: torch.minimum(NN, torch.floor(x / P.P_MOD_MIN + 1e-3))
    for _ in range(2):
        b = -torch.minimum(D5, (UNIT * nsb - u(left)).clamp(min=0)); bud = ((u(ava) - b).clamp(min=0) - UNIT * nsb).clamp(min=0); P0 = torch.minimum(bud, u(P.M_PEM * N)); Pp = torch.where(pl.g(P0, nof(P0)) <= gmu, P0, torch.minimum(P0, pl.look(pl.tpsi, pl.psimax, d, bud + P.SP_COMP * gmu))); Pp = torch.maximum(torch.minimum(torch.minimum(Pp, u(PT)), cap), lo); Pp = torch.where(Pp < P.P_MOD_MIN * (1 - 1e-3), torch.zeros_like(Pp), Pp); n = nof(Pp); nsb = torch.minimum(nsb.expand_as(n), NN - n)
    g = pl.g(Pp, n); D = Pp + UNIT * nsb + P.SP_COMP * (g - gmu).clamp(min=0) + P.SP_MEOH * u(m) - u(sup); b = -torch.minimum(D5, D.clamp(min=0)); D = D + b; uns = torch.where(D > 1e-4, D, torch.zeros_like(D)); H1 = torch.minimum((u(H) + g - gmu).clamp(min=0), u(Ch))
    return dict(H1=H1, n=n, nsb=nsb, P=Pp, uns=uns, cost=P.C_H2O * g + P.C_CO2 * u(m) + P.C_TIE * Pp + P.C_UNS * uns, b=b)


class Bat:
    def __init__(self, G): self.G, self.pl = G, G.pl; self.lev = torch.linspace(P.SOC_MIN, P.SOC_MAX, NE, device=G.dev); self.shape = (NE,) + G.shape; self.st = NM * NA; self.size = NE * G.nH * NM * NA

    def ways(self, d, w, s, H, m, A, E):
        """both ways for rows with battery energy E -> list of dicts, each with where the hour leads: je, fe battery, i, fh tank, ja, fa warm modules"""
        G = self.G; c = self.pl.caps[d].float(); v5 = lambda x: x.view(-1, 1, 1, 1, 1); Ek, ch, di = limits(self.pl, d, E); L = [hour(self.pl, d, w, s, H, m, ncap=A, bat=(ch, di)), hourw(self.pl, d, w, s, H, m, A, di)]; L[0]["b"] = L[0]["b"][..., None, None]
        for h in L:
            b = h["b"]; E1 = v5(Ek) + P.ETA_CH * b.clamp(min=0) - (-b).clamp(min=0) / P.ETA_DIS; e = ((E1 / v5(c[:, 3]) - P.SOC_MIN) / (P.SOC_MAX - P.SOC_MIN) * (NE - 1)).clamp(0, NE - 1); h["je"] = e.floor().clamp(max=NE - 2).long(); h["fe"] = e - h["je"]; h["i"], h["fh"] = G.idx(h["H1"], v5(c[:, 4])); x = ((h["n"] + h["nsb"]) / v5(c[:, 2])).float().clamp(0, 1) * (NA - 1); h["ja"] = x.floor().clamp(max=NA - 2).long(); h["fa"] = x - h["ja"]
        return L

    def hours(self, d, w, s):
        """grid states: rows x NE levels; choices flattened to K = NO x J x E"""
        G = self.G; R = len(d); r = lambda x: x.repeat_interleave(NE, 0); c = self.pl.caps[d].float(); E = (self.lev[None] * c[:, 3:4]).reshape(-1); M = R * NE; A = r(G.fa[None] * c[:, 2:3]); mi = torch.arange(NM, device=G.dev).view(1, 1, -1, 1, 1); L = self.ways(r(d), r(w), r(s), r(G.f[None] * c[:, 4:5]), G.m[None].expand(M, NM), A, E); out = {}
        for h in L:
            sh = h["i"].shape; f = lambda y: y.expand(sh).flatten(3); z = dict(k=f(((h["je"] * G.nH + h["i"]) * NM + mi) * NA + h["ja"]), fh=f(h["fh"]), fa=f(h["fa"]), fe=f(h["fe"]), run=f(h["cost"] - P.C_UNS * h["uns"]), uns=f(P.C_UNS * h["uns"]), bad=f(h["uns"] > 1e-3), n=f(h["n"]))
            for q, y in z.items(): out.setdefault(q, []).append(y)
        o = {q: torch.cat(y, 3) for q, y in out.items()}; o["A"], o["J"], o["E"] = A, sh[3], sh[4]; return o

    def look(self, W, base, k, fh, fa, fe):
        """W [rows x size, nq] flat values"""
        s, z = self.st, self.st * self.G.nH; q = k + base; fa, fh, fe = fa[..., None], fh[..., None], fe[..., None]; at = lambda q: (W[q] * (1 - fa) + W[q + 1] * fa) * (1 - fh) + (W[q + s] * (1 - fa) + W[q + s + 1] * fa) * fh; return at(q) * (1 - fe) + at(q + z) * fe

    @torch.no_grad()
    def plan(self, d, w, s, V):
        """V [R,NE,nH,NM,NA,nq] what the policy believes (sum of the heads) -> where every state goes and its three costs"""
        G = self.G; h = self.hours(d, w, s); R = len(d); M = R * NE; nH, nq = G.nH, G.nq; base = (torch.arange(R, device=G.dev).repeat_interleave(NE) * self.size).view(-1, 1, 1, 1); K = h["k"].shape[3]; X = self.look(V.reshape(-1, nq), base, h["k"], h["fh"], h["fa"], h["fe"]) + (h["run"] + h["uns"])[..., None] - (G.m / 1000).view(1, 1, -1, 1, 1) * G.q; J, E = h["J"], h["E"]; idx = torch.empty(M, nH, NM, NA, nq, dtype=torch.long, device=G.dev); pm = torch.arange(NM, device=G.dev).view(1, 1, -1, 1) * K; ok = G.ok[None, None, :, :, None]; col = torch.empty(M, nH, NM, NA, nq, device=G.dev)
        for ia in range(NA):
            e = (torch.arange(NO * J, device=G.dev)[:, None] * E + torch.tensor([0, 1, 2 + ia], device=G.dev)).flatten(); cold = P.C_COLD * (h["n"][:, :, :, e] - h["A"][:, ia].view(-1, 1, 1, 1)).clamp(min=0); Q = X[:, :, :, e] + cold[..., None]; v1, k1 = torch.where(h["bad"][:, :, :, e][..., None], torch.full_like(Q, 1e12), Q).min(3); v2, k2 = Q.min(3); a1, a2 = pm + e[k1], pm + e[k2]; y, k = torch.where(ok, v1[:, :, None], torch.full_like(v1[:, :, None], 1e30)).min(3); a = a1.gather(2, k); a = torch.where(y <= v2[:, :, G.mlo], a, a2[:, :, G.mlo]); idx[:, :, :, ia] = a; col[:, :, :, ia] = P.C_COLD * (h["n"].flatten(2).gather(2, a.flatten(2)).view(a.shape) - h["A"][:, ia].view(-1, 1, 1, 1)).clamp(min=0)
        f = idx.reshape(M, nH, -1); g = lambda y: y.flatten(2).gather(2, f).view((R, NE, nH, NM, NA, nq)); return dict(k=g(h["k"]) * nq + torch.arange(nq, device=G.dev), fh=g(h["fh"]), fa=g(h["fa"]), fe=g(h["fe"]), c=torch.stack([g(h["uns"]) + col.view(R, NE, nH, NM, NA, nq), -(G.m / 1000)[idx // K].view(R, NE, nH, NM, NA, nq) * G.q, g(h["run"])], 1))

    def walk(self, p, V):
        """V [R,3,NE,nH,NM,NA,nq] after the hour -> before the hour"""
        R = V.shape[0]; nq = self.G.nq; W = V.reshape(-1); s, z = self.st * nq, self.st * self.G.nH * nq; q = p["k"][:, None] + (torch.arange(R * NHD, device=V.device) * self.size * nq).view(R, NHD, 1, 1, 1, 1, 1); fa, fh, fe = p["fa"][:, None], p["fh"][:, None], p["fe"][:, None]; at = lambda q: (W[q] * (1 - fa) + W[q + nq] * fa) * (1 - fh) + (W[q + s] * (1 - fa) + W[q + s + nq] * fa) * fh; return at(q) * (1 - fe) + at(q + z) * fe + p["c"]

    @torch.no_grad()
    def sweep(self, d, W, S, C, J, chunk=6):
        """W, S [B,L]; C [B,L,3,grid] detached, J [B,3,grid] after the last hour -> targets, same shape as C"""
        B, L = W.shape; Y = torch.empty_like(C)
        for b in range(L, 0, -chunk):
            a = max(0, b - chunk); n = b - a; p = self.plan(d[:, None].expand(B, n).reshape(-1), W[:, a:b].reshape(-1), S[:, a:b].reshape(-1), C[:, a:b].sum(2).flatten(0, 1)); p = {k: v.view((B, n) + v.shape[1:]) for k, v in p.items()}
            for t in range(n - 1, -1, -1): Y[:, a + t] = J; J = self.walk({k: v[:, t] for k, v in p.items()}, J); J = J - J[:, :, :1, :1, :1, :1]
        return Y

    @torch.no_grad()
    def act(self, d, s, w, sp, V, vt, nl=21, full=False):
        """as Grid.act; V [B,3,NE,nH,NM,NA,nq] or the sum over the heads"""
        G = self.G; B = len(d); f = lambda x: x.float(); c = self.pl.caps[d].float(); V = V.sum(1) if V.dim() == 7 else V; kq = torch.bucketize(vt.float().contiguous(), G.q[1:-1].contiguous()); wq = ((vt.float() - G.q[kq]) / (G.q[kq + 1] - G.q[kq])).clamp(0, 1).view(-1, 1, 1, 1, 1); Bi = torch.arange(B, device=G.dev); V = V[Bi, ..., kq] * (1 - wq) + V[Bi, ..., kq + 1] * wq
        m0 = f(s["m"]); lo = (m0 - P.RAMP).clamp(min=P.M_MIN)[:, None]; hi = (m0 + P.RAMP).clamp(max=P.M_MAX)[:, None]; m = torch.cat([lo, hi, torch.linspace(P.M_MIN, P.M_MAX, nl, device=G.dev)[None].expand(B, nl)], 1); ok = (m >= lo - 1e-3) & (m <= hi + 1e-3); A = f(s["n_on"] + s["n_sb"])[:, None]; x = m.contiguous(); j = (torch.searchsorted(G.m, x, right=True) - 1).clamp(0, NM - 2); fm = ((x - G.m[j]) / (G.m[j + 1] - G.m[j])).clamp(0, 1).view(B, 1, -1, 1, 1); j = j.view(B, 1, -1, 1, 1); fl = torch.zeros_like(ok); fl[:, 0] = True; best = torch.full((B,), 1e31, device=G.dev); a = torch.zeros(B, 4, device=G.dev); W = V.reshape(-1, 1); base = (Bi * self.size).view(-1, 1, 1, 1, 1); more = {}
        for o, h in enumerate(self.ways(d, w, sp, f(s["H"])[:, None], m, A, f(s["E"]))):
            k = lambda mm: ((h["je"] * G.nH + h["i"]) * NM + mm) * NA + h["ja"]; val = [self.look(W, base, k(mm), h["fh"], h["fa"], h["fe"])[..., 0] for mm in (j, j + 1)]; Q = h["cost"] + P.C_COLD * (h["n"] - A.view(-1, 1, 1, 1, 1)).clamp(min=0) - vt.float().view(-1, 1, 1, 1, 1) * m.view(B, 1, -1, 1, 1) / 1000 + val[0] * (1 - fm) + val[1] * fm; Q = torch.where(~ok.view(B, 1, -1, 1, 1) | ((h["uns"] > 1e-3) & ~fl.view(B, 1, -1, 1, 1)), torch.full_like(Q, 1e30), Q); v, i = Q.reshape(B, -1).min(1); p = lambda y: y.expand_as(Q).reshape(B, -1).gather(1, i[:, None])[:, 0]
            x4 = torch.stack([p(h["P"]) / (P.M_PEM * c[:, 2]), p(m.view(B, 1, -1, 1, 1)), p(h["b"]) / (P.C_RATE * c[:, 3]), p(h["nsb"]) / c[:, 2]], -1); u = v < best; best = torch.where(u, v, best); a = torch.where(u[:, None], x4, a)
            if full:
                for q, y in dict(H1=h["H1"], n=h["n"], nsb=h["nsb"], uns=h["uns"], b=h["b"], way=torch.full((1,) * 5, float(o), device=G.dev)).items(): y = p(y.float()); more[q] = torch.where(u, y, more.get(q, y))
        return (a.double(), more) if full else a.double()


def main():
    """1 the chosen action gives in the simulator what the hour model says; 2 with the values of E (no battery part) the way `rule` gives E's own targets; 3 time"""
    from .common import Plants_caps, netval
    from .fast import sweep
    from .grid import Grid, Plants
    from .sim import Sim
    from .store import Store
    st = Store("cuda"); G = Grid(Plants(Plants_caps(st)), 48, joint=True); X = Bat(G); val, _ = netval(st, G, "c1E", 1); g = torch.Generator(device="cuda").manual_seed(0); u = lambda n: torch.rand(n, generator=g, device="cuda"); n = 4096; d = torch.randint(25, (n,), generator=g, device="cuda"); w = st.w_run[torch.randint(st.W, (n,), generator=g, device="cuda")]; t = torch.randint(8000, (n,), generator=g, device="cuda"); c = G.pl.caps[d]; A = torch.round(u(n) * c[:, 2]); no = torch.round(u(n) * A)
    with torch.no_grad():
        V = val(w, d, t); s = dict(E=(P.SOC_MIN + (P.SOC_MAX - P.SOC_MIN) * u(n)).double() * c[:, 3], H=(u(n) ** 2).double() * c[:, 4], m=(P.M_MIN + (P.M_MAX - P.M_MIN) * u(n)).double(), n_on=no.double(), n_sb=(A - no).double(), prod=torch.zeros(n, device="cuda", dtype=torch.float64)); vt = 5000 * u(n); e = torch.linspace(0, 1, NE, device="cuda").view(1, -1, 1, 1, 1, 1); VB = V[:, None] - 300 * e * c[:, 3].float().view(-1, 1, 1, 1, 1, 1); a, h = X.act(d, s, st.cf_wind[w, t], st.cf_pv[w, t], VB, vt, full=True); ns, i = Sim(c, hard=True).step(s, a, st.cf_wind[w, t].double(), st.cf_pv[w, t].double()); f = lambda x, y, k: f"max {(x - y).abs().max().item():.3g}, share above {k}: {((x - y).abs() > k).float().mean().item():.4f}"
        print(f"way warm chosen in {h['way'].mean():.3f} of the states, modules kept warm from the battery in {((h['way'] > 0) & (h['b'] < -1e-3) & (h['nsb'] > 0)).float().mean():.3f}\nsimulator against hour model: tank kg {f(ns['H'], h['H1'], 1.0)} | unserved MW {f(i['P_uns'], h['uns'], 0.01)} | battery MW {f(i['P_ch'] - i['P_dis'], h['b'], 0.01)} | modules on {f(ns['n_on'], h['n'], 0.5)} | warm {f(ns['n_sb'], h['nsb'], 0.5)}")
        B, L = 8, 48; r = w[:B]; T = (t[:B, None] + torch.arange(L, device="cuda")) % 8700; W, S = st.cf_wind[r[:, None], T], st.cf_pv[r[:, None], T]; C = torch.stack([val(r, d[:B], T[:, q]) for q in range(L)], 1); C3 = torch.zeros((B, L, 3) + X.shape, device="cuda"); C3[:, :, 1] = C[:, :, None]; torch.cuda.synchronize(); a = time.time(); Y = X.sweep(d[:B], W, S, C3, C3[:, -1]); torch.cuda.synchronize(); b = time.time(); assert torch.isfinite(Y).all(); Z = sweep(G, d[:B], W, S, C, C[:, -1]); y = Y.sum(2); df = lambda x, dim: (x.diff(dim=dim)); print(f"{B} paths x {L} h: {b - a:.2f} s, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
        kg = lambda x: (x[..., 0, 0, 0, -1] - x[..., 12, 0, 0, -1]).mean().item(); print(f"value of hydrogen between empty and level 12 at price 5000, by battery level {[round(kg(y[:, :, q])) for q in range(NE)]}, E's sweep {round(kg(Z))} USD | value of the battery full against empty at an empty tank {(y[:, :, 0, 0, 0, 0, -1] - y[:, :, -1, 0, 0, 0, -1]).mean():.0f}, at level 12 {(y[:, :, 0, 12, 0, 0, -1] - y[:, :, -1, 12, 0, 0, -1]).mean():.0f} USD, capacity {c[:B, 3].mean():.2f} MWh")


if __name__ == "__main__":
    main()
