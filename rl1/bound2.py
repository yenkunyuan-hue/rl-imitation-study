"""Batch 7: lower bound for every policy that only sees the past, with E's own value C and W(s', h_t) = E[C(s', h_t+1) | h_t].
C is linear in its 64 coefficients (fixed grid basis), so W = the same basis x the expected next coefficients: a network of its own predicts them
(error measured in value differences between grid states). C is frozen; W is fitted on the train series without 2008 / 2013 / 2019 / 2014 / 2015.
  U_t(s) = min_a { c + U_t+1(s') - [C(s', h_t+1) - W(s', h_t)] },  end value price x (H_start - H) / gamma;  bound = U_0(start) / 8760 + price.
C and W are used relative to one grid state (a constant per hour does not touch any action). All numbers are GRID values.
usage: python -m rl1.bound2 fit|check|bound --ck E_joint_snap [--set held|val] """
import argparse
import copy
import time

import torch
import torch.nn as nn

from . import fores as Fo, params as P
from .grid import Grid, Plants
from .hist import HELD, OUT
from .store import Store
from .vnet import VNet
from .qpred import window

dev = "cuda"
rel = lambda V: V - V[:, :1, :1, :1]


class Pair(nn.Module):
    """frozen E and its next-hour expectation: predicts the change of the coefficients"""
    def __init__(self, net):
        super().__init__(); self.C = net.requires_grad_(False); self.W = copy.deepcopy(net).requires_grad_(True); self.W.coef = nn.Sequential(nn.LayerNorm(133), nn.Linear(133, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 64)); nn.init.zeros_(self.W.coef[-1].weight); nn.init.zeros_(self.W.coef[-1].bias)
        for p in list(self.W.basis.parameters()): p.requires_grad_(False)
        self.register_buffer("adj", torch.zeros(64, 1 + 8))                  # linear correction from the left-out years (0 until fitted)

    def x(self, n, win, caps): return torch.cat([n.enc(n.inp(win) + n.pos)[:, -1], (caps.float() - n.cmu) / n.csd], 1)
    def c(self, win, caps): return self.C.coef(self.x(self.C, win, caps))
    def w(self, win, caps, c): return c + self.W.coef(self.x(self.W, win, caps)) + feat(win) @ self.adj.T
    def val(self, co, caps): return (3.0e4 * (co @ self.C.basis(self.C.xy).T) + caps[:, 4:5].float() * self.C.c0).view((-1,) + self.C.shape)


def feat(win):
    """past-weather groups as numbers: 1, wind of the last 3 / 12 / 48 h, sun of 24 h, season and clock"""
    w, s = win[..., 0], win[..., 1]; return torch.stack([torch.ones_like(w[:, 0]), w[:, -3:].mean(1), w[:, -12:].mean(1), w.mean(1), s[:, -24:].mean(1), win[:, -1, 4], win[:, -1, 5], win[:, -1, 2], win[:, -1, 3]], 1)


def metric(net, G, Ch):
    B = net.basis(net.xy).view(G.shape + (64,)) * 3.0e4; f = G.f; a = (B[1:] - B[:-1]) / ((f[1:] - f[:-1]) * Ch)[:, None, None, None, None] / 20.0; b = (B[:, 1:] - B[:, :-1]) / 200.0; c = (B[:, :, 1:] - B[:, :, :-1]) / 100.0
    g = lambda z: (lambda y: y.T @ y / len(y))(z.reshape(-1, 64).double()); return (g(a) + 0.02 * g(b) + 0.005 * g(c)).float()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("what"); ap.add_argument("--ck", default="E_joint_snap"); ap.add_argument("--set", default="held"); ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--T", type=int, default=8760); ap.add_argument("--nocharge", action="store_true")
    a = ap.parse_args(); from .data import load
    from .fair import virtual
    pk = load(); st0 = Store(dev, pk); sy = pk["source_year"]; real = torch.nonzero(pk["is_real"] & ~pk["is_val"]).flatten().tolist(); first = [int(torch.nonzero(st0.design == x).flatten()[0]) for x in torch.unique(st0.design)]; seen = [r for r in first if int(pk["design_id"][r]) not in P.HELD_OUT]
    alld = torch.unique(st0.design); caps = st0.caps64[torch.tensor(first, device=dev)]; dmap = torch.full((int(alld.max()) + 1,), -1, device=dev); dmap[alld] = torch.arange(len(alld), device=dev); pl = Plants(caps); G = Grid(pl, 48, joint=True); capf = caps.float()
    ck = torch.load(OUT / f"{a.ck}.pt", map_location=dev); net = VNet(G, ck["model"]["cmu"], ck["model"]["csd"]).to(dev); net.load_state_dict({k: v for k, v in ck["model"].items() if k in net.state_dict()}); pr = Pair(net).to(dev); f = OUT / f"W_{a.ck}.pt"
    M = metric(net, G, float(capf[:, 4].mean())); ex = torch.tensor(HELD + (2014, 2015), device=dev); wid = torch.nonzero(~st0.w_val & ~(st0.source_year[st0.w_run][:, None] == ex[None]).any(1)).flatten(); trd = dmap[torch.unique(st0.design[~st0.is_val])]
    if a.what == "fit":
        ps = [p for p in pr.W.parameters() if p.requires_grad]; opt = torch.optim.AdamW(ps, lr=1e-3, weight_decay=1e-3); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=a.steps, pct_start=0.05); g = torch.Generator(device=dev).manual_seed(0); hr = torch.tensor([r for r in real if int(sy[r]) in HELD], device=dev); tic = time.time(); l0 = l1 = 0.0
        def batch(rows, B):
            r = rows[torch.randint(len(rows), (B,), generator=g, device=dev)]; t = (torch.rand(B, generator=g, device=dev) * st0.n[r]).long(); d = trd[torch.randint(len(trd), (B,), generator=g, device=dev)]; w0, w1 = window(st0, r, t), window(st0, r, (t + 1) % st0.n[r]); cp = capf[d]
            with torch.no_grad(): c0, c1 = pr.c(w0, cp), pr.c(w1, cp)
            e = pr.w(w0, cp, c0) - c1; q = lambda z: ((z @ M) * z).sum(1).mean(); return q(e), q(c0 - c1), e
        for i in range(a.steps):
            l, b, _ = batch(st0.w_run[wid], 4096); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(ps, 1.0); opt.step(); sch.step(); l0 += float(b); l1 += float(l)
            if (i + 1) % 500 == 0:
                with torch.no_grad(): z = [batch(hr, 8192) for _ in range(8)]
                print(f"{i + 1}: error of W / error of 'no change', train {l1 / l0:.3f}, left-out years {sum(float(x[0]) for x in z) / sum(float(x[1]) for x in z):.3f} | {time.time() - tic:.0f} s", flush=True); l0 = l1 = 0.0
        torch.save(dict(model=pr.state_dict(), ck=a.ck), f); return
    pr.load_state_dict(torch.load(f, map_location=dev)["model"]); pr.eval()
    if a.what == "climate":                                                  # error of W against the mean next coefficients of the same month and clock hour (train series)
        g = torch.Generator(device=dev).manual_seed(1); hr = torch.tensor([r for r in real if int(sy[r]) in HELD], device=dev); cpm = capf[trd[:1]]
        def smp(rows, B):
            r = rows[torch.randint(len(rows), (B,), generator=g, device=dev)]; t = (torch.rand(B, generator=g, device=dev) * st0.n[r]).long(); u = (t + 1) % st0.n[r]; return window(st0, r, t), window(st0, r, u), (st0.month[r, t] * 24 + st0.hod[r, t].long())
        su, nu = torch.zeros(288, 64, device=dev), torch.zeros(288, device=dev); q = lambda z: ((z @ M) * z).sum(1).mean().item()
        with torch.no_grad():
            for _ in range(60): w0, w1, k = smp(st0.w_run[wid], 8192); c1 = pr.c(w1, cpm.expand(8192, 5)); su.index_add_(0, k, c1); nu.index_add_(0, k, torch.ones(8192, device=dev))
            mu = su / nu.clamp(min=1)[:, None]; E = torch.zeros(3)
            for _ in range(10): w0, w1, k = smp(hr, 8192); cc = cpm.expand(8192, 5); c0, c1 = pr.c(w0, cc), pr.c(w1, cc); E += torch.tensor([q(pr.w(w0, cc, c0) - c1), q(c0 - c1), q(mu[k] - c1)])
        print(f"left-out years, one plant: error of W / no change {E[0] / E[1]:.3f}, W / climate of month and hour {E[0] / E[2]:.3f}, no change / climate {E[1] / E[2]:.3f}"); return
    if a.set == "val": st, rows = st0, torch.nonzero(st0.is_val).flatten()
    elif a.set == "sib":                                       # every train series of the left-out source years (synthetic siblings too), one run of each, its own plant: many more years of weather that W never saw
        w = torch.nonzero(~st0.w_val & (st0.source_year[st0.w_run][:, None] == torch.tensor(HELD, device=dev)[None]).any(1)).flatten(); st, rows = st0, st0.w_run[w]; print(len(rows), "series")
    else:
        wr = [r for r in real if int(sy[r]) in HELD]; v = virtual(pk, torch.tensor(wr), torch.tensor(seen))[0]; v["n_hours"] = v["n_hours"].clamp(max=8760); st = Store(dev, v); rows = torch.arange(len(st.n), device=dev)
    d = dmap[st.design[rows]]; W, S = st.cf_wind[rows, :a.T], st.cf_pv[rows, :a.T]; cp = capf[d]; T = a.T; l = lambda k: getattr(st, k)[rows, st.n[rows] - 1].double(); s0 = dict(E=l("E_bess"), H=l("H_tank"), m=l("m_MeOH"), n_on=l("n_on"), n_sb=l("n_sb"), prod=torch.zeros(len(rows), device=dev, dtype=torch.float64)); tt = lambda t: torch.full((len(rows),), t, device=dev)
    if a.what == "check":
        from .critic import Year, COUT
        yr = Year.from_state(st, torch.load(COUT / "year_F0_tb72_600.pt", map_location=dev)); ch, fe, hold = [], [], {}
        def pick(t, s):
            wn = window(st, rows, tt(t)); c = pr.c(wn, cp); V = rel(pr.val(c, cp)); vt = P.C_SHORT * yr.Pshort(st.caps[rows], tt(t), yr.req[rows] - s["prod"].float())
            if t > 0:                                                       # charge of the state reached after the hour before
                z = Fo.start_value(G, V - hold["W"], s["H"], s["m"], s["n_on"] + s["n_sb"], pl, d); ch.append(z.float()); fe.append(hold["f"])
            hold["W"] = rel(pr.val(pr.w(wn, cp, c), cp)); hold["f"] = feat(wn)[:, 1:]; return G.act(d, s, W[:, t], S[:, t], V, vt).double()
        o = Fo.play(pl, d, W, S, s0, pick); Z, X = torch.stack(ch, 1), torch.stack(fe, 1); y = st.source_year[rows]           # Z [B,T-1,6]
        print(f"{a.set}: charge along E's own policy (settled {o['settled'].mean():.1f}), USD/t per year, prices {[int(q) for q in G.q]}"); tot = Z.double().sum(1) / 8760; R3 = lambda z: [round(float(q), 2) for q in z]
        print(f"   all {R3(tot.mean(0))}, spread over runs at 5000 {tot[:, -1].std():.1f}, standard error if the {len(torch.unique(st.wid[rows]))} weather series are independent {torch.stack([tot[st.wid[rows] == k, -1].mean() for k in torch.unique(st.wid[rows])]).std() / len(torch.unique(st.wid[rows])) ** 0.5:.1f}"); [print(f"   {int(k)}: {R3(tot[y == k].mean(0))}") for k in y.unique()]
        for nm, x in (("wind of the last 3 h", X[..., 0]), ("wind of the last 48 h", X[..., 2]), ("sun of the last 24 h", X[..., 3])):
            q = torch.quantile(x.flatten()[::7], torch.tensor([0.2, 0.4, 0.6, 0.8], device=dev)); g = torch.bucketize(x.contiguous(), q); print(f"   by {nm}, fifths low to high, contribution at 5000: {R3(torch.stack([(Z[..., -1].double() * (g == k)).sum(1).mean() / 8760 for k in range(5)]))}")
        mo = st.month[rows, 0:T - 1]; print(f"   by month at 5000: {R3(torch.stack([(Z[..., -1].double() * (mo == k)).sum(1).mean() / 8760 for k in range(12)]))}"); torch.save(dict(Z=Z.cpu(), X=X.cpu(), rows=rows.cpu()), OUT / f"charge_{a.ck}_{a.set}.pt"); return
    if a.what == "bound3":
        # one charge for all sweep prices: at E's own price of that hour (known at that hour); then the best sweep price of every run is allowed (weak duality)
        from .critic import Year, COUT
        yr = Year.from_state(st, torch.load(COUT / "year_F0_tb72_600.pt", map_location=dev)); Q = torch.zeros(len(rows), T, device=dev); Bi = torch.arange(len(rows), device=dev)
        def pick(t, s):
            Q[:, t] = P.C_SHORT * yr.Pshort(st.caps[rows], tt(t), yr.req[rows] - s["prod"].float()); return G.act(d, s, W[:, t], S[:, t], net(window(st, rows, tt(t)), cp), Q[:, t]).double()
        o = Fo.play(pl, d, W, S, s0, pick); p = torch.tensor([97.0, 110.0, 200.0, 600.0, 1500.0, 3000.0, 4000.0, 5000.0], device=dev)
        def at(V, q):
            k = torch.bucketize(q.contiguous(), G.q[1:-1].contiguous()); w = ((q - G.q[k]) / (G.q[k + 1] - G.q[k])).clamp(0, 1).view(-1, 1, 1, 1); return rel(V[Bi, ..., k] * (1 - w) + V[Bi, ..., k + 1] * w)[..., None]
        res = {}
        for nm in ("no charge", "charge"):
            qb = p[None].expand(len(rows), -1); V = Fo.endv(G, pl, d, s0["H"], qb); off = torch.zeros(len(rows), len(p), device=dev, dtype=torch.float64); cn = None; tic = time.time()
            with torch.no_grad():
                for t in range(T - 1, -1, -1):
                    if nm == "charge":
                        wn = window(st, rows, tt(t)); c = pr.c(wn, cp)
                        if cn is not None: V = V - (at(pr.val(cn, cp), Q[:, t]) - at(pr.val(pr.w(wn, cp, c), cp), Q[:, t]))
                        cn = c
                    V = G.backup(d, W[:, t], S[:, t], V, qb); r = V[:, 0, 0, 0].clone(); off += r.double(); V = V - r[:, None, None, None]
                D = (Fo.start_value(G, V, s0["H"], s0["m"], s0["n_on"] + s0["n_sb"], pl, d) + off) / T + p.double(); res[nm] = D; b = D.max(1).values; y = st.source_year[rows]
            print(f"{a.set} {nm}: grid value, best price per run {b.mean():.1f} (by year {[(int(k), round(b[y == k].mean().item(), 1)) for k in y.unique()]}), by price {[round(float(z), 1) for z in D.mean(0)]} | E settled {o['settled'].mean():.1f} | {time.time() - tic:.0f} s", flush=True)
        torch.save(dict(rows=rows.cpu(), design=st.design[rows].cpu(), year=y.cpu(), p=p.cpu(), E={k: v.cpu() for k, v in o.items()}, q=Q.mean(1).cpu(), **{k: v.cpu() for k, v in res.items()}), OUT / f"bound3_{a.ck}_{a.set}.pt"); return
    if a.what == "bound4":
        # charge relative to a middle state (tank 50 %, load 625 kg/h, all modules warm) and scaled; the factor is chosen on the left-out series
        from .critic import Year, COUT
        if a.set == "sib": g = torch.Generator(device=dev).manual_seed(4); keep = torch.cat([(lambda q: q[torch.randperm(len(q), generator=g, device=dev)[:40]])(torch.nonzero(st.source_year[rows] == k).flatten()) for k in HELD]); rows, d, W, S, cp = rows[keep], d[keep], W[keep], S[keep], cp[keep]; s0 = {k: v[keep] for k, v in s0.items()}; tt = lambda t: torch.full((len(rows),), t, device=dev)
        yr = Year.from_state(st, torch.load(COUT / "year_F0_tb72_600.pt", map_location=dev)); Q = torch.zeros(len(rows), T, device=dev); Bi = torch.arange(len(rows), device=dev); iH = int((G.f - 0.5).abs().argmin()); y = st.source_year[rows]; hold, Z = {}, []
        def at(V, q):
            k = torch.bucketize(q.contiguous(), G.q[1:-1].contiguous()); w = ((q - G.q[k]) / (G.q[k + 1] - G.q[k])).clamp(0, 1).view(-1, 1, 1, 1); V = V[Bi, ..., k] * (1 - w) + V[Bi, ..., k + 1] * w; return (V - V[:, iH:iH + 1, 2:3, 4:5])[..., None]
        def pick(t, s):
            Q[:, t] = P.C_SHORT * yr.Pshort(st.caps[rows], tt(t), yr.req[rows] - s["prod"].float()); wn = window(st, rows, tt(t)); c = pr.c(wn, cp); V = pr.val(c, cp)
            if t > 0: Z.append(Fo.start_value(G, at(V, Q[:, t - 1]) - at(hold["W"], Q[:, t - 1]), s["H"], s["m"], s["n_on"] + s["n_sb"], pl, d)[:, 0])
            hold["W"] = pr.val(pr.w(wn, cp, c), cp); return G.act(d, s, W[:, t], S[:, t], V, Q[:, t]).double()
        o = Fo.play(pl, d, W, S, s0, pick); z = torch.stack(Z, 1).sum(1) / T; zy = torch.stack([z[y == k].mean() for k in y.unique()]); my = lambda b: (torch.stack([b[y == k].mean() for k in y.unique()]).mean().item(), {int(k): round(b[y == k].mean().item(), 1) for k in y.unique()})
        print(f"{a.set}: {len(rows)} runs, E settled {my(o['settled'])}; charge along E's policy {zy.mean():+.1f} USD/t a year, standard error over source years {zy.std() / len(zy) ** 0.5:.1f}, by year {[round(float(v), 1) for v in zy]}, spread over runs {z.std():.1f}; spread of E's settled cost {o['settled'].std():.1f}, of cost minus charge {(o['settled'] - z).std():.1f}", flush=True)
        p = torch.tensor([97.0, 110.0, 200.0, 600.0, 1500.0, 3000.0, 4000.0, 5000.0], device=dev); qb = p[None].expand(len(rows), -1); res = {}
        for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
            V = Fo.endv(G, pl, d, s0["H"], qb); off = torch.zeros(len(rows), len(p), device=dev, dtype=torch.float64); cn = None; tic = time.time()
            with torch.no_grad():
                for t in range(T - 1, -1, -1):
                    if lam > 0:
                        wn = window(st, rows, tt(t)); c = pr.c(wn, cp)
                        if cn is not None: V = V - lam * (at(pr.val(cn, cp), Q[:, t]) - at(pr.val(pr.w(wn, cp, c), cp), Q[:, t]))
                        cn = c
                    V = G.backup(d, W[:, t], S[:, t], V, qb); r = V[:, 0, 0, 0].clone(); off += r.double(); V = V - r[:, None, None, None]
            res[lam] = ((Fo.start_value(G, V, s0["H"], s0["m"], s0["n_on"] + s0["n_sb"], pl, d) + off) / T + p.double()).cpu(); print(f"{a.set} factor {lam}: bound (grid) {my(res[lam].to(dev).max(1).values)} | {time.time() - tic:.0f} s", flush=True)
        torch.save(dict(rows=rows.cpu(), year=y.cpu(), p=p.cpu(), charge=z.cpu(), E={k: v.cpu() for k, v in o.items()}, res=res), OUT / f"bound4_{a.ck}_{a.set}.pt"); return
    qb = G.q[None].expand(len(rows), -1); V = Fo.endv(G, pl, d, s0["H"], qb); V2 = V.clone(); off = torch.zeros(len(rows), G.nq, device=dev, dtype=torch.float64); tic = time.time(); Cn = None
    with torch.no_grad():
        for t in range(T - 1, -1, -1):
            wn = window(st, rows, tt(t)); c = pr.c(wn, cp)
            if Cn is not None and not a.nocharge: V = V - (Cn - rel(pr.val(pr.w(wn, cp, c), cp)))
            Cn = rel(pr.val(c, cp)); V = G.backup(d, W[:, t], S[:, t], V, qb); r = V[:, 0, 0, 0].clone(); off += r.double(); V = V - r[:, None, None, None]
        D = (Fo.start_value(G, V, s0["H"], s0["m"], s0["n_on"] + s0["n_sb"], pl, d) + off) / T + G.q.double()
    torch.save(dict(rows=rows.cpu(), design=st.design[rows].cpu(), year=st.source_year[rows].cpu(), bound=D.cpu(), q=G.q.cpu()), OUT / f"bound_{a.ck}_{a.set}{'_nocharge' if a.nocharge else ''}.pt"); print(f"{a.set}: bound by price {[(int(q), round(float(b), 1)) for q, b in zip(G.q, D.mean(0))]} USD/t (grid values) | {time.time() - tic:.0f} s")


if __name__ == "__main__":
    main()
