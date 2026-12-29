"""Batch 6, F: history as the weather model, no training. For every train hour i the next hour is one of the K hours that followed the K most similar
hours of OTHER source years (same clock hour, season within 30 days): V_i(s) = min_a c(s,a,w_i) + mean_k V_{k+1}(s').
All nodes of one clock hour lead to the next clock hour, so one pass 23 -> 0 moves the horizon by a whole day.
Playing on another year: the same search with the last 48 h of that year, then the one-hour minimisation.
usage: python -m rl1.hist --plants 0,1,2 --sim emb|plain|rand [--load] [--passes 15] [--years fit|all] [--held]
"""
import argparse
import time

import torch

from . import params as P
from .store import Store
from .grid import Grid, Plants
from .qfut import Fut
from .heads import dispatch
from .qpred import load_qpred, window

HELD = (2008, 2013, 2019)            # left out of the nodes for every choice; 2014 / 2015 are never used
OUT = P.ROOT / "out" / "batch6"


def nodes(st, years):
    r = torch.nonzero(st.is_real & ~st.is_val).flatten()
    seen, rows = set(), []
    for x in r.tolist():
        y = int(st.source_year[x])
        if y in years and y not in seen:
            seen.add(y); rows.append(x)
    assert seen == set(years)
    R = torch.cat([torch.full((int(st.n[x]),), x, device=st.dev) for x in rows]); T = torch.cat([torch.arange(int(st.n[x]), device=st.dev) for x in rows])
    nxt = torch.arange(1, len(R) + 1, device=st.dev); o = 0
    for x in rows:
        nxt[o + int(st.n[x]) - 1] = o; o += int(st.n[x])
    return R, T, nxt


@torch.no_grad()
def feats(st, R, T, kind, net=None):
    if kind == "fut": return net(st, R, T)
    out = []
    for i in range(0, len(R), 4096):
        r, t = R[i:i + 4096], T[i:i + 4096]
        if kind == "emb":
            w = window(st, r, t); out.append(net.head[0](net.enc(net.inp(w) + net.pos)[:, -1]).float())
        else:
            po = torch.arange(-47, 1, device=st.dev); a, b = st.wx(r, t, po); wt = torch.exp(po / 24.0)
            out.append(torch.cat([a * wt, b * wt], 1).float())
    return torch.cat(out)


SLOW = 0.0           # weight of the slow part of the weather in the embedding distance (1 = as much as the whole embedding)


@torch.no_grad()
def slow_feats(st, R, T):
    """mean wind of the last 24 / 72 h, wind trend over 6 h, log length of the present calm (cf wind < 0.1), all from the past"""
    out = []
    for i in range(0, len(R), 4096):
        w = st.wx(R[i:i + 4096], T[i:i + 4096], torch.arange(-71, 1, device=st.dev))[0].float()
        calm = (torch.flip(w, [1]) < 0.1).int().cumprod(1).sum(1).float()
        out.append(torch.stack([w[:, -24:].mean(1), w.mean(1), w[:, -3:].mean(1) - w[:, -9:-6].mean(1), torch.log1p(calm)], 1))
    return torch.cat(out)


def feats2(st, R, T, kind, net):
    f = feats(st, R, T, kind, net)
    return torch.cat([f, slow_feats(st, R, T)], 1) if SLOW > 0 else f


def scale2(F, kind):
    mu, sd = F.mean(0), F.std(0).clamp(min=1e-6)
    if kind not in ("emb", "fut"): sd = torch.ones_like(sd)
    if SLOW > 0:
        sd = sd.clone(); sd[-4:] = F[:, -4:].std(0) / (SLOW * ((F.shape[1] - 4) / 4.0) ** 0.5)
    return mu, sd


@torch.no_grad()
def similar(st, Fq, Rq, Tq, Fn, Rn, Tn, K, kind, gen=None):
    """-> [Q,K] node indices"""
    hq, hn = st.hod[Rq, Tq].long(), st.hod[Rn, Tn].long(); out = torch.empty(len(Rq), K, dtype=torch.long, device=st.dev)
    for h in range(24):
        n = torch.nonzero(hn == h).flatten(); q = torch.nonzero(hq == h).flatten()
        for i in range(0, len(q), 2048):
            j = q[i:i + 2048]
            dd = (st.doy[Rq[j], Tq[j]][:, None] - st.doy[Rn[n], Tn[n]][None]).abs(); dd = torch.minimum(dd, 365.25 - dd)
            bad = (dd > 30) | (st.source_year[Rq[j]][:, None] == st.source_year[Rn[n]][None])
            if kind == "rand":
                bad = bad | (st.month[Rq[j], Tq[j]][:, None] != st.month[Rn[n], Tn[n]][None])
                dist = torch.rand(len(j), len(n), generator=gen, device=st.dev)
            else:
                dist = torch.cdist(Fq[j], Fn[n])
            out[j] = n[torch.where(bad, torch.full_like(dist, 1e9), dist).topk(K, 1, largest=False).indices]
    return out


def mean_next(V, ix, wt=None):
    """V [Nn,...], ix [B,K], weights wt [B,K] (None = equal) -> weighted mean over K"""
    sh = (-1,) + (1,) * (V.dim() - 1)
    f = (lambda k: 1.0 / ix.shape[1]) if wt is None else (lambda k: wt[:, k].view(sh))
    o = V[ix[:, 0]] * f(0)
    for k in range(1, ix.shape[1]): o += V[ix[:, k]] * f(k)
    return o


@torch.no_grad()
def near(sq, Fq, Rq, Tq, sn, Fn, Rn, Tn, K, kind, season, gen=None):
    """K nearest nodes: same clock hour, other source year, season = "30d" (day of year within 30 days) or "month" (same calendar month: then the
    chain cannot wander through the seasons, with 30 days it takes a random step of up to a month EVERY hour). -> [Q,K] node indices, nearest first"""
    hq, hn = sq.hod[Rq, Tq].long(), sn.hod[Rn, Tn].long(); out = torch.empty(len(Rq), K, dtype=torch.long, device=sn.dev)
    for h in range(24):
        n = torch.nonzero(hn == h).flatten(); q = torch.nonzero(hq == h).flatten()
        for i in range(0, len(q), 2048):
            j = q[i:i + 2048]
            bad = sq.source_year[Rq[j]][:, None] == sn.source_year[Rn[n]][None]
            if season == "month" or kind == "rand":
                bad = bad | (sq.month[Rq[j], Tq[j]][:, None] != sn.month[Rn[n], Tn[n]][None])
            else:
                dd = (sq.doy[Rq[j], Tq[j]][:, None] - sn.doy[Rn[n], Tn[n]][None]).abs(); dd = torch.minimum(dd, 365.25 - dd); bad = bad | (dd > 30)
            dist = torch.rand(len(j), len(n), generator=gen, device=sn.dev) if kind == "rand" else torch.cdist(Fq[j], Fn[n])
            out[j] = n[torch.where(bad, torch.full_like(dist, 1e9), dist).topk(K, 1, largest=False).indices]
    return out


DEC = 21.0           # e-folding rank of the weights before balancing


def balance(ix, N, it=300):
    """weights on the candidate lists so that every node is used equally often (rows sum to 1, columns to 1 where they can be reached)
    -> weights [N,K], column factors [N] (used for the queries of other years as well)"""
    K = ix.shape[1]
    w0 = torch.exp(-torch.arange(K, device=ix.device) / DEC).double()[None].expand(len(ix), K); v = torch.ones(N, device=ix.device, dtype=torch.float64)
    for _ in range(it):
        w = w0 * v[ix]; w = w / w.sum(1, keepdim=True)
        c = torch.zeros_like(v).index_add_(0, ix.reshape(-1), w.reshape(-1))
        v = v / c.clamp(min=0.02)
    w = w0 * v[ix]
    return (w / w.sum(1, keepdim=True)).float(), v


def chain_check(st, R, T, nxt, a, net):
    """is the climate of the chain the real one? use counts and simulated weather of the chain by month"""
    gen = torch.Generator(device=st.dev).manual_seed(0); N = len(R); w, p = st.cf_wind[R, T].float(), st.cf_pv[R, T].float(); mo = st.month[R, T]
    def runs(x):                                    # x [C,T] calm flags -> number and mean length of the calms longer than 24 h, per 1000 h
        x = torch.nn.functional.pad(x.int(), (1, 1)); dl = x[:, 1:] - x[:, :-1]; s0, e0 = torch.nonzero(dl == 1), torch.nonzero(dl == -1); L = (e0[:, 1] - s0[:, 1]).float(); L = L[L > 24]
        return len(L) / x[:, 1:-1].numel() * 1000, (L.mean().item() if len(L) else 0.0)
    def show(nm, W, S, M):
        s = f"   {nm:26s}"
        for m in (0, 3, 6, 9):
            c = M == m; k = c.float().mean(); r = runs((W < 0.1) & c) if W.dim() == 2 else (0, 0)
            s += f" | {W[c].mean():.3f} {S[c].mean():.3f} {(W[c] < 0.1).float().mean():.3f} {r[0] / max(float(k), 1e-9):.2f} {r[1]:.0f}" if c.any() else " | -"
        r = runs(W < 0.1); print(s + f" || year {W.mean():.3f} {S.mean():.3f} {(W < 0.1).float().mean():.3f} {r[0]:.2f} {r[1]:.0f}", flush=True)
    print("chain against real weather. Each cell: mean cf wind, mean cf sun, share of hours with cf wind < 0.1, calms > 24 h per 1000 h, their mean length h | Jan | Apr | Jul | Oct || year")
    Wr = torch.stack([st.cf_wind[r, :8760].float() for r in torch.unique(R)]); Sr = torch.stack([st.cf_pv[r, :8760].float() for r in torch.unique(R)]); Mr = torch.stack([st.month[r, :8760] for r in torch.unique(R)])
    show("real", Wr, Sr, Mr)
    for dec in (8.0, 3.0, 1.5):
        globals()["DEC"] = dec
        F0 = feats(st, R, T, "emb", net); Fn = (F0 - F0.mean(0)) / F0.std(0).clamp(min=1e-6)
        ix = near(st, Fn, R, T, st, Fn, R, T, 64, "emb", "month", gen); wt = balance(ix, N)[0]; use = torch.zeros(N, device=st.dev).index_add_(0, ix.reshape(-1), wt.reshape(-1))
        c = torch.randint(N, (3000,), generator=gen, device=st.dev); W, S, M = [], [], []
        for t in range(24 * 60):
            c = nxt[ix[c].gather(1, torch.multinomial(wt[c], 1, generator=gen))[:, 0]]
            if t >= 360: W.append(w[c]); S.append(p[c]); M.append(mo[c])
        print(f" emb, month, balanced, weight falls by e every {dec:g} ranks: use max {use.max():.1f}, below 0.1 {(use < 0.1).float().mean():.3f}, effective neighbours {(1 / (wt ** 2).sum(1)).mean():.0f}")
        show("chain", torch.stack(W, 1), torch.stack(S, 1), torch.stack(M, 1))
    if a.sim == "emb": return
    for kind in ("emb", "plain", "rand"):
        F0 = feats(st, R, T, kind if kind != "rand" else "plain", net); Fn = (F0 - F0.mean(0)) / (F0.std(0).clamp(min=1e-6) if kind == "emb" else 1.0)
        for season, bal in (("30d", False), ("month", False), ("month", True)):
            if kind == "rand" and (season == "30d" or bal): continue
            ix = near(st, Fn, R, T, st, Fn, R, T, 64 if bal else 32, kind, season, gen)
            wt = balance(ix, N)[0] if bal else torch.full(ix.shape, 1 / 32, device=st.dev)
            use = torch.zeros(N, device=st.dev).index_add_(0, ix.reshape(-1), wt.reshape(-1))
            print(f" {kind}, season {season}, balanced {bal}: use of an hour as neighbour (1 = fair): max {use.max():.1f}, 99 % {use.quantile(0.99) if N < 2 ** 24 else 0:.1f}, never used {(use == 0).float().mean():.3f}, below 0.1: {(use < 0.1).float().mean():.3f} | corr of use with cf wind {torch.corrcoef(torch.stack([use, w]))[0, 1]:.2f} | effective neighbours {(1 / (wt ** 2).sum(1)).mean():.0f}")
            c = torch.randint(N, (3000,), generator=gen, device=st.dev); W, S, M = [], [], []; m0 = mo[c]
            for t in range(24 * 60):                # 60 days; the first 15 are left out
                k = torch.multinomial(wt[c], 1, generator=gen); c = nxt[ix[c].gather(1, k)[:, 0]]
                if t >= 360: W.append(w[c]); S.append(p[c]); M.append(mo[c])
            show("chain", torch.stack(W, 1), torch.stack(S, 1), torch.stack(M, 1))
            fwd = []                                # drift through the year: month distance from the start after 15 days of chain time
            d = (torch.stack(M, 1)[:, 0] - m0).abs(); d = torch.minimum(d, 12 - d); print(f"   after 15 days of the chain: mean distance from the starting month {d.float().mean():.2f} months, share more than 1 month away {(d > 1).float().mean():.2f}", flush=True)


class HistActor:
    def __init__(self, st, G, V, look, yr):
        self.st, self.G, self.V, self.look, self.yr = st, G, V, look, yr

    @torch.no_grad()
    def __call__(self, roll, k):
        if k == 0: self.pv, self.pn, self.lo = 0.0, 0, 0.0
        if k == int(roll.T) - 1: self.price, self.below = (self.pv / self.pn), (self.lo / self.pn)
        st, rows = self.st, roll.rows; t = roll.t(k); d = torch.zeros_like(rows)
        made = (roll.acc["m_MeOH"] / 1000.0).float()
        vt = P.C_SHORT * self.yr.Pshort(st.caps[rows], t, self.yr.req[rows] - made)
        self.pv = getattr(self, "pv", 0.0) + vt.double(); self.pn = getattr(self, "pn", 0) + 1; self.lo = getattr(self, "lo", 0.0) + (vt < 4500).double()
        C = mean_next(self.V, *self.look(rows, t))
        w, s = st.cf_wind[rows, t], st.cf_pv[rows, t]
        a = self.G.act(d, roll.s, w, s, C, vt)
        return a.double() if self.G.joint else dispatch(roll.sim, roll.s, a.double(), w, s)


def line(o, m=None):
    g = lambda k: (o[k].double() if m is None else o[k].double()[m]).mean().item()
    return f"cost {g('cost_usd_t'):6.1f} | shortage {g('short_t'):6.1f} | unserved {g('uns_mwh'):6.1f} | empty h {g('empty_h'):6.1f} | cold {g('cold'):6.1f} | at 10000: {g('cost_usd_t') + 4 * g('uns_usd_t'):6.1f}"


@torch.no_grad()
def check2(st, R, T, nxt, net, fut=None):
    """what the tank feels: distribution of the mean wind + sun power (mean train plant, MW) over 24 / 72 / 168 h, and calms of the 6-h mean wind"""
    dev = st.dev; N = len(R); cp = st.caps[~st.is_val]; cw, cs = cp[:, 0].mean(), cp[:, 1].mean(); gen = torch.Generator(device=dev).manual_seed(0)
    w, p = st.cf_wind[R, T].float(), st.cf_pv[R, T].float(); q = torch.tensor([0.05, 0.1, 0.5, 0.9], device=dev)
    def show(nm, W, S):
        u = W * cw + S * cs; s = f"   {nm:44s}"
        for L in (24, 72, 168):
            c = torch.cat([torch.zeros_like(u[:, :1]), u.cumsum(1)], 1).double(); x = ((c[:, L:] - c[:, :-L]) / L).flatten().float(); x = x[torch.randperm(len(x), device=dev)[:1000000]]
            s += f" | {L} h: " + " / ".join(f"{z:.2f}" for z in torch.quantile(x, q).tolist())
        c = torch.cat([torch.zeros_like(W[:, :1]), W.cumsum(1)], 1); m = (c[:, 6:] - c[:, :-6]) / 6; f = torch.nn.functional.pad((m < 0.1).int(), (1, 1)); d = f[:, 1:] - f[:, :-1]
        a, b = torch.nonzero(d == 1), torch.nonzero(d == -1); L = (b[:, 1] - a[:, 1]).float(); L = L[L > 24]
        print(s + f" | calms > 24 h of the 6-h mean, per 1000 h {len(L) / m.numel() * 1000:.2f}, length {L.mean() if len(L) else 0:.0f} h | mean wind {W.mean():.3f}", flush=True)
    ur = torch.unique(R); print("mean power MW, quantiles 5 / 10 / 50 / 90 %")
    show("real", torch.stack([st.cf_wind[r, :8760].float() for r in ur]), torch.stack([st.cf_pv[r, :8760].float() for r in ur]))
    kind = "emb" if fut is None else "fut"; net = fut or net
    for slow, dec in (((0, 21), (0, 8), (0, 3), (0.5, 21), (1, 21), (2, 21), (0.5, 8), (1, 8), (2, 8)) if fut is None else ((0, 21), (0, 8), (0, 3))):
        globals()["SLOW"], globals()["DEC"] = float(slow), float(dec)
        F0 = feats2(st, R, T, kind, net); mu, sd = scale2(F0, kind); Fn = (F0 - mu) / sd
        ix = near(st, Fn, R, T, st, Fn, R, T, 64, kind, "month", gen); wt = balance(ix, N)[0]
        c = torch.arange(N, device=dev)[torch.randint(N, (1500,), generator=gen, device=dev)]; W, S = [], []
        for t in range(8760 + 360):                # a whole year, so that the seasons weigh as in the real years
            c = nxt[ix[c].gather(1, torch.multinomial(wt[c], 1, generator=gen))[:, 0]]
            if t >= 360: W.append(w[c]); S.append(p[c])
        show(f"chain {kind}, slow {slow:g}, e-fold {dec:g} ({(1 / (wt ** 2).sum(1)).mean():.0f} neighbours)", torch.stack(W, 1), torch.stack(S, 1))


SER = None


def _run(run, s, act, rows, *x):
    o = run(s, act, rows, *x, series=SER is not None)
    if SER is not None: SER.append(dict(design=o["design"], year=s.source_year[rows].cpu(), **o.pop("series")))
    if hasattr(act, "price"): print(f"      tonne price used, mean per run {[round(float(z)) for z in act.price]} USD/t; share of hours below 4500: {[round(float(z), 2) for z in act.below]}", flush=True)
    return o


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--plants", default="0"); ap.add_argument("--sim", default="emb"); ap.add_argument("--load", action="store_true")
    ap.add_argument("--passes", type=int, default=15); ap.add_argument("--K", type=int, default=32); ap.add_argument("--years", default="fit"); ap.add_argument("--held", action="store_true")
    ap.add_argument("--nH", type=int, default=48); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--bench", action="store_true"); ap.add_argument("--season", default="30d"); ap.add_argument("--bal", action="store_true"); ap.add_argument("--check", action="store_true"); ap.add_argument("--dec", type=float, default=21.0); ap.add_argument("--slow", type=float, default=0.0); ap.add_argument("--check2", action="store_true"); ap.add_argument("--benchheld", action="store_true"); ap.add_argument("--series", action="store_true", help="tank fill and load of every hour, saved beside the results")
    a = ap.parse_args(); globals()["DEC"] = a.dec; globals()["SLOW"] = a.slow; globals()["SER"] = [] if a.series else None; dev = "cuda"; OUT.mkdir(exist_ok=True)
    from .data import load
    from .eval2 import run
    from .fair import virtual
    from .critic import Year, COUT
    pk = load(); st = Store(dev, pk)
    prof = torch.load(P.ROOT / "out" / "eval_annual" / "_profile.pt"); share, rlo, rhi = prof["share"].to(dev), prof["rlo"], prof["rhi"]
    y0 = torch.load(COUT / "year_F0_tb72_600.pt", map_location=dev)
    va = torch.nonzero(st.is_val).flatten(); alld = torch.unique(st.design[va]).tolist(); pls = [alld[int(x)] for x in a.plants.split(",")] if a.plants != "all" else alld
    years = [y for y in range(2005, 2021) if y not in (2014, 2015) and (a.years == "all" or y not in HELD)]
    # validation runs of the chosen plants, and (--held) the left-out train years x the same plants
    hw = torch.tensor([next(x for x in torch.nonzero(st.is_real & ~st.is_val).flatten().tolist() if int(st.source_year[x]) == y) for y in HELD])
    dr = torch.tensor([int(va[(st.design[va] == p)][0]) for p in pls])
    stH = None
    if a.held:
        assert a.years == "fit"
        pkH, _, _ = virtual(pk, hw, dr); stH = Store(dev, pkH)
    if a.benchheld:
        from .closed import make_actor
        from .vtable import TableCtl
        rowsH = torch.arange(len(stH.n), device=dev); yrH = Year.from_state(stH, y0)
        for nm, act in (("value table (past only)", TableCtl(stH, yrH)), ("Pload_s0 (checkpoint in the package)", make_actor(stH, "Pload_s0", "none", dev)[0])):
            o = run(stH, act, rowsH, share, rlo, rhi); torch.save(o, OUT / f"benchheld_{nm.split()[0]}_{len(pls)}.pt"); print(f"BENCH left-out years, {len(pls)} plants, {nm}: {line(o)}", flush=True)
        return
    if a.bench:
        from .closed import make_actor
        from .vtable import TableCtl
        from .b4check import year_table
        from .policy import pools
        rows = torch.cat([va[st.design[va] == p] for p in pls])
        for nm, act in (("value table (past only)", TableCtl(st, year_table(st, pools(st)[0]))), ("Pload_s0 (checkpoint in the package)", make_actor(st, "Pload_s0", "none", dev)[0])):
            o = run(st, act, rows, share, rlo, rhi); torch.save(o, OUT / f"bench_{nm.split()[0]}_{len(pls)}.pt"); un = o["unseen"]
            print(f"BENCH {nm}: {line(o)}" + (f" | seen {o['cost_usd_t'][~un].mean():.1f}" if (~un).any() else "") + (f" unseen {o['cost_usd_t'][un].mean():.1f}" if un.any() else ""), flush=True)
        return
    R, T, nxt = nodes(st, years)
    if a.check2: return check2(st, R, T, nxt, load_qpred(dev), Fut(st, years) if a.sim == "fut" else None)
    if a.check: return chain_check(st, R, T, nxt, a, load_qpred(dev))
    net = load_qpred(dev) if a.sim == "emb" else Fut(st, years) if a.sim == "fut" else None; gen = torch.Generator(device=dev).manual_seed(0)
    F0 = feats2(st, R, T, a.sim, net); mu, sd = scale2(F0, a.sim)
    Fn = (F0 - mu) / sd; tic = time.time()
    if a.bal: a.K = 64
    raw = near(st, Fn, R, T, st, Fn, R, T, a.K, a.sim, a.season, gen); wtn, fac = balance(raw, len(R)) if a.bal else (None, None)
    ix = nxt[raw]                                                                    # hours that FOLLOW the similar hours
    def looker(s):
        """per weather series of store s: next-hour nodes for every hour"""
        q = torch.nonzero(torch.ones(len(s.n), device=dev, dtype=torch.bool) if s is stH else s.is_val).flatten()
        w = torch.unique(s.wid[q]); tab, wtab = {}, {}
        for x in w.tolist():
            r = int(s.w_run[x]); n = int(s.n[r]); rr = torch.full((n,), r, device=dev); tt = torch.arange(n, device=dev)
            Fq = (feats2(s, rr, tt, a.sim, net) - mu) / sd
            o = near(s, Fq, rr, tt, st, Fn, R, T, a.K, a.sim, a.season, gen)
            if a.bal:
                ww = torch.exp(-torch.arange(a.K, device=dev) / DEC).double()[None] * fac[o]; wtab[x] = (ww / ww.sum(1, keepdim=True)).float()
            tab[x] = nxt[o]
        Tm = max(len(v) for v in tab.values()); L = torch.zeros(len(tab), Tm, a.K, dtype=torch.long, device=dev); pos = torch.full((s.W,), -1, device=dev)
        for i, (x, v) in enumerate(tab.items()): L[i, :len(v)] = v; pos[x] = i
        WT = None
        if a.bal:
            WT = torch.zeros(L.shape, device=dev)
            for i, v in enumerate(wtab.values()): WT[i, :len(v)] = v
        return lambda rows, t: (L[pos[s.wid[rows]], t], None if WT is None else WT[pos[s.wid[rows]], t])
    lv = looker(st); lh = looker(stH) if a.held else None
    print(f"F {a.sim}, {'load only + layer' if a.load else 'joint action'}: {len(R)} train hours of {years}, K {a.K}, nH {a.nH}; neighbours found in {time.time() - tic:.0f} s", flush=True)
    hod = st.hod[R, T].long(); res = {}
    for pi, p in enumerate(pls):
        tic = time.time(); caps = st.caps64[dr[pi]][None]; G = Grid(Plants(caps), a.nH, joint=not a.load)
        V = torch.zeros((len(R),) + G.shape, device=dev); cw, cp = st.cf_wind[R, T], st.cf_pv[R, T]
        prev = None
        for ps in range(2 if a.smoke else a.passes):
            for h in range(23, -1, -1):
                n = torch.nonzero(hod == h).flatten()
                for i in range(0, len(n), 768):
                    j = n[i:i + 768]
                    x = G.backup(torch.zeros_like(j), cw[j], cp[j], mean_next(V, ix[j], None if wtn is None else wtn[j]))
                    V[j] = x
            c = V.mean((1, 2, 3, 4), keepdim=False)[None].mean(); V -= V[:, :1, :1, :1].mean(0, keepdim=True)
            pr = ((V[:, 0, 0, 0] - V[:, a.nH // 4, 0, 0]).mean(0) / (G.f[a.nH // 4] * caps[0, 4])).float()      # mean value of a kg in the first part of the tank
            dv = (pr - prev).abs().max().item() if prev is not None else float("nan"); prev = pr
            if ps in (0, 1, 4, 9) or ps == a.passes - 1: print(f"   plant {p} pass {ps + 1}: value of hydrogen, fill 0-{float(G.f[a.nH // 4]):.2f}, by price {[round(float(z), 2) for z in pr]} USD/kg, largest change {dv:.3f}, {time.time() - tic:.0f} s", flush=True)
        for nm, s, lk, rows in ([("val", st, lv, va[st.design[va] == p])] + ([("held", stH, lh, torch.nonzero(stH.design == p).flatten())] if a.held else [])):
            act = HistActor(s, G, V, lk, Year.from_state(s, y0)); o = _run(run, s, act, rows, share, rlo, rhi); res.setdefault(nm, []).append(o)
            print(f"   plant {p} {nm:4s} {line(o)} | {time.time() - tic:.0f} s", flush=True)
        del V; torch.cuda.empty_cache()
    tag = f"F_{a.sim}_{'load' if a.load else 'joint'}_{a.years}_{len(pls)}{'' if a.nH == 48 else f'_nH{a.nH}'}{'' if a.season == '30d' else '_month'}{f'_bal{a.dec:g}' if a.bal else ''}{f'_slow{a.slow:g}' if a.slow else ''}{'_smoke' if a.smoke else ''}"
    if SER is not None: torch.save(SER, OUT / f"{tag}_series.pt")
    for nm, L in res.items():
        o = {k: torch.cat([torch.as_tensor(x[k]).reshape(len(x["rows"]), -1).squeeze(1) if torch.is_tensor(x[k]) else x[k] for x in L]) for k in L[0] if torch.is_tensor(L[0][k])}
        torch.save(o, OUT / f"{tag}_{nm}.pt"); un = o["unseen"]
        print(f"RESULT {tag} {nm}: {line(o)}" + (f" || seen {line(o, ~un)}" if (~un).any() else "") + (f" || unseen {line(o, un)}" if un.any() else ""), flush=True)


if __name__ == "__main__":
    main()
