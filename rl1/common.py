"""Batch 8, common test: four folds of source years, siblings with their year; nothing fitted on all years.
Score: 14 real years + 10 siblings each, plants 0, 3, 9, 15, 24; mean within a source year, then over the years. Start: tank 75 %, battery 50 %, load 1000 kg/h,
all modules warm (as the foresight sweep); years cut to 8760 h; settled cost.
Price of a tonne, every method: 5000 x P(short) from its OWN closed-loop years of the same plant on the training years (same series list), the played source year left
out. Pass 1 on the training years with 5000, pass 2 with the table of pass 1, then the test years with the table of pass 2.
usage: python -m rl1.common --stage series | fore --part i/n | enc | F | stop | score | table   --fold 1..4 [--inner] [--ck TAG] [--kind E|G6] [--smoke]"""
import argparse
import json
import shutil
import time

import torch
import torch.nn as nn

from . import params as P
from .store import Store
from .grid import Grid, Plants
from .fores import foresight, play
from .hist import OUT
from .qpred import window

FOLD = {1: (2005, 2009, 2013, 2018), 2: (2008, 2012, 2016, 2020), 3: (2007, 2011, 2019), 4: (2006, 2010, 2017)}
ALL = sorted(y for f in FOLD.values() for y in f)
PL = (0, 3, 9, 15, 24)
KEYS = ("settled", "plain", "made", "short", "uns", "coldc", "run", "cold", "dH")


def inner_years(k): return tuple(sorted(FOLD[j][0] for j in FOLD if j != k))          # the first year of every training fold: only for the stop point
def train_years(k, inner=False): return [y for y in ALL if y not in FOLD[k] and not (inner and y in inner_years(k))]


def series(st, y, m=10):
    """real year first, then m siblings (fixed draw, the same on every server with the same package)"""
    a = (st.source_year == y) & ~st.is_val; r0 = torch.nonzero(a & st.is_real).flatten()[:1]; w = st.w_run[~st.w_val]; s = w[(st.source_year[w] == y) & ~st.is_real[w]].sort().values.cpu()
    return torch.cat([r0, s[torch.randperm(len(s), generator=torch.Generator().manual_seed(y))[:m]].to(st.dev)])


def start(caps):
    f = lambda x: torch.full((len(caps),), float(x), device=caps.device, dtype=torch.float64)
    return dict(E=0.5 * caps[:, 3], H=0.75 * caps[:, 4], m=f(1000), n_on=f(0), n_sb=caps[:, 2].clone(), prod=f(0))


class Own:
    """F [plant, series, day]: production from that day on; ys: source year of every series"""
    def __init__(self, F, ys, pos, y):
        self.F, self.pos = F, pos; self.w = (ys[None] != y[:, None]).float(); assert (self.w.sum(1) > 0).all()

    def __call__(self, day, need): return torch.where(need > 0, (self.w * (self.F[self.pos, :, day] < need[:, None])).sum(1) / self.w.sum(1), torch.zeros_like(need))


@torch.no_grad()
def operate(st, G, val, r, d, psh, T):
    """val(r, t) -> value of every grid state after the hour, from past weather only"""
    W, S = st.cf_wind[r, :T], st.cf_pv[r, :T]; cum = torch.zeros(len(r), T // 24 + 1, device=st.dev)
    def pick(t, s):
        H0.append(s["H"].clone()) if t == 0 else None; made = s["prod"] + ((s["H"] - H0[0]) / P.GAMMA / 1000 if NET else 0)
        if t % 24 == 0: cum[:, t // 24] = made.float()
        need = (T - made).float(); p = psh(t // 24, need) if psh else (need > 0).float(); return G.act(d, s, W[:, t], S[:, t], val(r, d, t), P.C_SHORT * p).double()
    H0 = []; o = play(G.pl, d, W, S, start(G.pl.caps[d]), pick); m = o["made"] + (o["dH"] / P.GAMMA / 1000 if NET else 0); cum[:, -1] = m.float(); o["F"] = m.float()[:, None] - cum; return o


def grid_run(st, G, val, plants, R, own, B, T, nm):
    """plants (index in G) x series R; own = (F, ys) or None"""
    D, Y = len(plants), len(R); d = plants.repeat_interleave(Y); r = R.repeat(D); pos = torch.arange(D, device=st.dev).repeat_interleave(Y); out = []; tic = time.time()
    for x in torch.arange(D * Y, device=st.dev).split(B):
        o = operate(st, G, val, r[x], d[x], None if own is None else own(pos[x], st.source_year[r[x]], x % Y) if callable(own) else Own(*own, pos[x], st.source_year[r[x]]), T); out.append({q: o[q].cpu() for q in KEYS + ("F",)})
    z = {q: torch.cat([o[q] for o in out]).view((D, Y) + out[0][q].shape[1:]) for q in out[0]}; print(f"   {nm}: {D * Y} years, {time.time() - tic:.0f} s, settled {z['settled'].mean():.1f} short {z['short'].mean():.1f} uns {z['uns'].mean():.1f} cold {z['cold'].mean():.0f}", flush=True); return z


def three(st, G, val, plants, tr, te, B, T):
    ys = st.source_year[tr]; a = grid_run(st, G, val, plants, tr, None, B, T, "training years, price 5000"); b = grid_run(st, G, val, plants, tr, (a["F"].to(st.dev), ys), B, T, "training years, own table")
    c = grid_run(st, G, val, plants, te, (b["F"].to(st.dev), ys), B, T, "test years"); return {q: c[q] for q in KEYS}, {q: b[q] for q in KEYS}


NET = False          # tonnes owed counted with the tank: 8760 - made - (H - H0) / 195.76 kg/t, as the settlement does; the price table in the same way
SRC = "module"       # N4 only: local | module | truth
def table(st, G, val, pt, tr, name, T=8760):
    """remaining production of the method's own training-year runs (pass 2), kept in a file: price table for the tests that only change the decision"""
    f = OUT / f"Ftable_{name}.pt"
    if f.exists(): o = torch.load(f, map_location=st.dev); assert torch.equal(o["rows"], tr); return o["F"]
    ys = st.source_year[tr]; a = grid_run(st, G, val, pt, tr, None, 512, T, "training, 5000"); F = grid_run(st, G, val, pt, tr, (a["F"].to(st.dev), ys), 512, T, "training, own table")["F"].to(st.dev); torch.save(dict(F=F, rows=tr), f); return F


STRICT = False       # N2 only: long past before 1 January from the previous source year or the training mean, never from the end of the same year


def hours(r, t): return t if torch.is_tensor(t) else torch.full((len(r),), t, device=r.device)


def netval(st, G, tag, k=0):
    from .vnet import VNet
    ck = torch.load(OUT / f"{tag}.pt", map_location=st.dev); lg = ck.get("long", 0); ow = ck.get("own", 0); from .longview import Long; net = (lambda *q: __import__("rl1.n6", fromlist=["N6"]).N6(*q[:3])) if ck.get("bat") else VNet; net = net(G, ck["model"]["cmu"], ck["model"]["csd"], False, Long.DIM if lg else (133 if ck.get("seven") else 109 if ck.get("two") else 36) if ow else 0).to(st.dev); net.load_state_dict(ck["model"]); net.eval(); cap = G.pl.caps.float()
    if ck.get("bat"): from .bat4 import Bat; G.act = Bat(G).act                     # N6: battery level as a state, keep-warm from the battery
    if lg:
        assert lg == k; ys = [int(y) for y in ck["years"].split(",")]; tw = torch.nonzero(~st.w_val & torch.isin(st.source_year[st.w_run], torch.tensor(ys, device=st.dev))).flatten(); W = st.wid[torch.cat([series(st, y) for y in ALL])]; X = Long(st, W, G.pl.caps, tw, k, ys, STRICT); print("strict past" if STRICT else "circular past", getattr(X, "prev", ""), flush=True)
        return (lambda r, d, t: (lambda tt: net(window(st, r, tt), cap[d], X(r, tt, d)))(hours(r, t))), ck
    if ow:                                                  # N4, input SRC: local = only the own past, module = real module on real years / drawn at its quality on siblings, truth
        if ck.get("seven"): from .n7 import Outlook
        elif ck.get("two"): from .n5 import Outlook
        else: from .n4 import Outlook
        assert ow == k; ys = [int(y) for y in ck["years"].split(",")]; O = Outlook(st, st.wid[torch.cat([series(st, y) for y in ALL])], k, ys, seed=1); q = {"local": 0.0, "module": 0.5, "truth": 1.0, "near": 0.5, "far": 0.5, "nearm": 0.5}[SRC]; print("outlook:", SRC, "net" if NET else "", flush=True)
        if SRC in ("near", "far", "nearm"):                          # N4: the truth (wind, no range) only in the windows up to 24 h / only beyond 24 h, the module elsewhere
            assert not ck.get("two") and not ck.get("seven"); far = torch.tensor([0] * 4 + [1] * 5, dtype=torch.bool, device=st.dev).repeat(4); use = far if SRC == "far" else ~far
            def g(r, d, t):
                tt = hours(r, t); p = O.S.pos[st.wid[r]]; h = lambda v, real: O(p, tt, torch.full((len(r),), v, device=st.dev), torch.zeros_like(tt), real); a = h(0.5, O.S.real[p]); b = h(1.0, torch.zeros(len(r), dtype=torch.bool, device=st.dev)); b = b if SRC != "nearm" else torch.cat([b[:, :9], (b[:, :9] + a[:, 9:18] - a[:, :9]).clamp(-1, 2), (b[:, :9] + a[:, 18:27] - a[:, :9]).clamp(-1, 2), a[:, 27:]], 1); return net(window(st, r, tt), cap[d], torch.where(use[None], b, a))      # nearm: true mean, the module's usual distance of the 10 / 90 % from it
            return g, ck
        def f(r, d, t): tt = hours(r, t); p = O.S.pos[st.wid[r]]; return net(window(st, r, tt), cap[d], O(p, tt, torch.full((len(r),), q, device=st.dev), torch.zeros_like(tt), O.S.real[p] if SRC == "module" else torch.zeros(len(r), dtype=torch.bool, device=st.dev), *([d] if ck.get("seven") else [])))
        return f, ck
    return (lambda r, d, t: net(window(st, r, hours(r, t)), cap[d])), ck


def enc(st, k, inner, smoke):
    """the own predictor (qpred.cmd_train), fitted on the training years of the fold only; early stop on 5 % of their series"""
    from .qpred import QPred, rand, fut_of, OUT as FO
    dev = st.dev; torch.manual_seed(0); ys = train_years(k, inner); w = torch.nonzero(~st.w_val & torch.isin(st.source_year[st.w_run], torch.tensor(ys, device=dev))).flatten(); w = w[torch.randperm(len(w), generator=torch.Generator().manual_seed(0)).to(dev)]; n = max(8, len(w) // 20); w_ho, w_fit = w[:n], w[n:]
    gen = torch.Generator(device=dev).manual_seed(0); hg = torch.Generator(device=dev).manual_seed(1); held = [rand(st, w_ho, 8192, hg) for _ in range(6)]; m = QPred().to(dev); steps = 60 if smoke else 15000; opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.01); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps, pct_start=0.05); best, bad, tic = 1e9, 0, time.time(); f = FO / f"Qc{k}{'i' if inner else ''}{'_smoke' if smoke else ''}.pt"
    for s in range(1, steps + 1):
        r, t = rand(st, w_fit, 1024, gen)
        with torch.autocast("cuda", dtype=torch.float16): l = m.loss(window(st, r, t), fut_of(st, r, t))
        opt.zero_grad(set_to_none=True); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
        if s % 500 == 0 or s == steps:
            m.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16): h = sum(m.loss(window(st, r, t), fut_of(st, r, t)).item() for r, t in held) / 6
            m.train()
            if h < best - 1e-6: best, bad = h, 0; torch.save(dict(model=m.state_dict(), step=s, held=h, years=ys), f)
            else: bad += 1
            if bad >= 6: break
    print(f"encoder {f.stem}: years {ys}, {len(w_fit)} series, stopped at {s}, best {best:.5f}, {time.time() - tic:.0f} s", flush=True)


def history(st, k, R, plants, tr, te, a):
    """method F as chosen before: outlook match, e-fold 8, same month, 64 candidates, balanced, 48 levels, 15 passes; library and outlook network from the training years"""
    from . import hist as H
    from .qfut import Fut
    H.DEC = 8.0; dev = st.dev; ys = train_years(k); net = Fut(st, ys, name=f"c{k}", steps=50 if a.smoke else 5000) if not a.smoke else Fut(st, ys, name="c_smoke", steps=50); Rn, Tn, nxt = H.nodes(st, ys); F0 = H.feats2(st, Rn, Tn, "fut", net); mu, sd = H.scale2(F0, "fut"); Fn = (F0 - mu) / sd; raw = H.near(st, Fn, Rn, Tn, st, Fn, Rn, Tn, 64, "fut", "month"); wt, fac = H.balance(raw, len(Rn)); fac = fac.clamp(max=100.0); ix = nxt[raw]
    assert not torch.isin(st.source_year[Rn], torch.tensor(FOLD[k], device=dev)).any(); L = torch.zeros(len(R), 8784, 64, dtype=torch.int32, device=dev); WT = torch.zeros(len(R), 8784, 64, device=dev); pos = torch.full((st.R,), -1, device=dev); pos[R] = torch.arange(len(R), device=dev); w0 = torch.exp(-torch.arange(64, device=dev) / 8.0).double()
    for i, r in enumerate(R.tolist()):
        n = int(st.n[r]); rr = torch.full((n,), r, device=dev); tt = torch.arange(n, device=dev); o = H.near(st, (H.feats2(st, rr, tt, "fut", net) - mu) / sd, rr, tt, st, Fn, Rn, Tn, 64, "fut", "month"); assert (st.source_year[Rn[o]] != st.source_year[r]).all(); w = w0[None] * fac[o]; L[i, :n] = nxt[o].int(); WT[i, :n] = (w / w.sum(1, keepdim=True)).float()
    print(f"F fold {k}: {len(Rn)} hours of {ys}, neighbours of {len(R)} series ready", flush=True); hod = st.hod[Rn, Tn].long(); cw, cp = st.cf_wind[Rn, Tn], st.cf_pv[Rn, Tn]; A, B_ = [], []; caps = Plants_caps(st)
    for p in plants:
        G = Grid(Plants(caps[p][None]), 48, joint=True); V = torch.zeros((len(Rn),) + G.shape, device=dev); tic = time.time()
        with torch.no_grad():
            for ps in range(1 if a.smoke else 15):
                for h in range(23, -1, -1):
                    n = torch.nonzero(hod == h).flatten()
                    for j in n.split(768): V[j] = G.backup(torch.zeros_like(j), cw[j], cp[j], H.mean_next(V, ix[j], wt[j]))
                V -= V[:, :1, :1, :1].mean(0, keepdim=True)
        print(f"   plant {p}: values in {time.time() - tic:.0f} s", flush=True); val = lambda r, d, t: H.mean_next(V, L[pos[r], t].long(), WT[pos[r], t])
        if a.ck:                                            # N3: mean of the values of F and of a network, each relative to the same state
            v2, ck = netval(st, G, a.ck, k); assert not set(int(y) for y in ck["years"].split(",")) & set(FOLD[k]); v1 = val; rel = lambda x: x - x[:, :1, :1, :1]; val = lambda r, d, t: 0.5 * (rel(v1(r, d, t)) + rel(v2(r, d, t)))
        c, b = three(st, G, val, torch.zeros(1, dtype=torch.long, device=dev), tr, te, 192, a.T); A.append(c); B_.append(b); del V; torch.cuda.empty_cache()
    return {q: torch.cat([x[q] for x in A]) for q in KEYS}, {q: torch.cat([x[q] for x in B_]) for q in KEYS}


def Plants_caps(st): return st.caps64[torch.stack([torch.nonzero(st.design == x).flatten()[0] for x in torch.unique(st.design)])]


def calms(st, R):
    """longest calm [5, series]: hours in a row in which the 24-h mean power is below 35 % of the year's mean"""
    C = Plants_caps(st)[list(PL)]; o = torch.zeros(len(PL), len(R))
    for i in range(len(PL)):
        p = st.cf_wind[R, :8760].double() * C[i, 0] + st.cf_pv[R, :8760].double() * C[i, 1]; s = torch.cat([torch.zeros(len(R), 1, device=st.dev, dtype=torch.float64), p.cumsum(1)], 1); v = ((s[:, 24:] - s[:, :-24]) / 24 < 0.35 * p.mean(1, keepdim=True)).int(); run = torch.zeros(len(R), device=st.dev); best = run.clone()
        for t in range(v.shape[1]): run = (run + 1) * v[:, t]; best = torch.maximum(best, run)
        o[i] = best.cpu()
    return o


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True); ap.add_argument("--fold", type=int, default=1); ap.add_argument("--inner", action="store_true"); ap.add_argument("--ck", default=""); ap.add_argument("--kind", default="E"); ap.add_argument("--part", default="0/1"); ap.add_argument("--src", default="module", choices=("local", "module", "truth", "near", "far", "nearm")); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--names", default="F,E,G6"); ap.add_argument("--base", default="E"); ap.add_argument("--strict", action="store_true")
    a = ap.parse_args(); globals()["STRICT"] = a.strict; globals()["SRC"] = a.src; st = Store("cuda"); dev = st.dev; k = a.fold; a.T = 720 if a.smoke else 8760; m = 1 if a.smoke else 10; S = {y: series(st, y, m) for y in ALL}; cat = lambda ys, n=99: torch.cat([S[y][:n] for y in ys]); plants = PL[:1] if a.smoke else PL; pt = torch.tensor(plants, device=dev)
    if a.stage == "series":
        from .data import load
        tj = load()["traj_id"]; (OUT / "common_series.json").write_text(json.dumps({y: [str(tj[int(r)]) for r in S[y]] for y in ALL}, indent=0)); R = cat(ALL); c = calms(st, R); torch.save(dict(rows=R.cpu(), years=st.source_year[R].cpu(), calm=c), OUT / "common_calm.pt"); print("longest calm above 85 h: share of the series by year", {y: round((c[:, st.source_year[R].cpu() == y] > 85).double().mean().item(), 2) for y in ALL}, "real years, plant 0", {y: int(c[0, i * (m + 1)]) for i, y in enumerate(ALL)}); return
    if a.stage == "enc": return enc(st, k, a.inner, a.smoke)
    if a.stage == "fore":
        i, n = [int(x) for x in a.part.split("/")]; R = cat(ALL); G = Grid(Plants(Plants_caps(st)), 48, joint=True); d = pt.repeat_interleave(len(R)); r = R.repeat(len(pt)); x_ = torch.arange(len(d), device=dev)[i::n]; x_ = x_[:4] if a.smoke else x_; out = []; tic = time.time()
        for x in x_.split(48): o = foresight(G, G.pl, d[x], st.cf_wind[r[x], :a.T], st.cf_pv[r[x], :a.T], start(G.pl.caps[d[x]])); out.append({q: o[q].cpu() for q in KEYS}); torch.cuda.empty_cache(); print(f"   {len(out) * 48} of {len(x_)}, {time.time() - tic:.0f} s, settled {o['settled'].mean():.1f}", flush=True)
        if not a.smoke: torch.save(dict(idx=x_.cpu(), res={q: torch.cat([o[q] for o in out]) for q in KEYS}), OUT / f"common_fore_{i}of{n}.pt")
        return
    if a.stage == "F":
        tr, te = cat(train_years(k)), cat(FOLD[k]); c, b = history(st, k, torch.cat([tr, te]), plants, tr, te, a)
        if not a.smoke: torch.save(dict(rows=te.cpu(), test=c, train=b, train_rows=tr.cpu()), OUT / f"common_{a.kind if a.ck else 'F'}_{k}.pt")
        return
    if a.stage in ("score", "stop"): G = Grid(Plants(Plants_caps(st)), 48, joint=True)
    if a.stage == "score":
        val, ck = netval(st, G, a.ck, k); ys = [int(y) for y in ck["years"].split(",")]; assert not set(ys) & set(FOLD[k]); tr, te = cat(ys), cat(FOLD[k]); print(a.ck, "update", ck["u"], "trained on", ys, flush=True); c, b = three(st, G, val, pt, tr, te, 512, a.T)
        if not a.smoke: torch.save(dict(rows=te.cpu(), test=c, train=b, train_rows=tr.cpu(), u=ck["u"]), OUT / f"common_{a.kind}_{k}.pt")
        return
    if a.stage == "stop":
        us = sorted(int(f.stem.split("_u")[1]) for f in OUT.glob(f"c{k}i{a.kind}_u*.pt")); us = [u for u in us if a.kind != "E" or u >= 1000 or a.smoke]; tr, te = cat(train_years(k, True), 5), cat(inner_years(k)); sc = {}
        for u in us:
            val, ck = netval(st, G, f"c{k}i{a.kind}_u{u}"); assert not set(int(y) for y in ck["years"].split(",")) & (set(FOLD[k]) | set(inner_years(k))); c, _ = three(st, G, val, pt, tr, te, 512, a.T); by = c["settled"].view(len(pt), len(inner_years(k)), -1).mean((0, 2)); sc[u] = by.mean().item(); print(f"fold {k} {a.kind} update {u}: inner years {sc[u]:.1f} {dict(zip(inner_years(k), [round(x, 1) for x in by.tolist()]))}", flush=True)
        b = min(sc, key=sc.get); print(f"fold {k} {a.kind}: stop point {b}", flush=True)
        for s in ("", "i"): shutil.copy(OUT / f"c{k}{s}{a.kind}_u{b}.pt", OUT / f"c{k}{s}{a.kind}.pt")
        (OUT / f"common_stop_{a.kind}_{k}.json").write_text(json.dumps(sc)); return
    # table: [5 plants, 14 years, 11 series]
    z = torch.load(OUT / "common_calm.pt"); rows = z["rows"].tolist(); calm = z["calm"].view(len(PL), 14, 11); T_ = {}
    for nm in a.names.split(","):
        x = {q: torch.full((len(PL), len(rows)), float("nan"), dtype=torch.float64) for q in KEYS}
        for f in FOLD:
            if (OUT / f"common_{nm}_{f}.pt").exists():
                o = torch.load(OUT / f"common_{nm}_{f}.pt"); j = torch.tensor([rows.index(r) for r in o["rows"].tolist()])
                for q in KEYS: x[q][:, j] = o["test"][q].double()
        T_[nm] = {q: v.view(len(PL), 14, 11) for q, v in x.items()}
    L = [torch.load(f) for f in sorted(OUT.glob("common_fore_*of*.pt"))]
    if L: i = torch.cat([o["idx"] for o in L]); assert len(i) == 770; T_["foresight"] = {q: torch.zeros(770, dtype=torch.float64).index_copy_(0, i, torch.cat([o["res"][q] for o in L]).double()).view(len(PL), 14, 11) for q in KEYS}
    ok = torch.stack([~torch.isnan(x["settled"]).any(0).any(1) for x in T_.values()]).all(0); Y = [y for y, g in zip(ALL, ok.tolist()) if g]; print("source years scored for every method:", Y); al = torch.ones_like(calm, dtype=torch.bool); GR = (("all", al), ("calm < 85 h", calm < 85), ("calm 85-130 h", (calm >= 85) & (calm <= 130)), ("calm > 130 h", calm > 130))       # groups fixed on 27 Dec before any result was seen
    def by(v, mk): return torch.stack([v[:, i][mk[:, i]].mean() if mk[:, i].any() else torch.tensor(float("nan"), dtype=torch.float64) for i in range(14)])[ok]
    B = T_[a.base]; hard = torch.tensor([y in (2007, 2008) for y in Y]); pick = torch.tensor([y in (2008, 2013, 2019) for y in Y]); cm = by(calm.double(), al); n7 = torch.tensor([y != 2007 for y in Y]); slope = lambda c, d: (((c - c.mean()) * (d - d.mean())).sum() / ((c - c.mean()) ** 2).sum()).item()
    print("mean longest calm by source year, h:", dict(zip(Y, [round(q) for q in cm.tolist()])))
    for nm, x in T_.items():
        print(f"\n{nm}")
        for s, mk in GR:
            v, d = by(x["settled"], mk), by(x["settled"] - B["settled"], mk); g = lambda q: by(x[q], mk).nanmean().item(); print(f"  {s:16s} n {int(mk[:, ok].sum()):4d} years {int((~torch.isnan(v)).sum()):2d} | settled {v.nanmean():.1f} | minus {a.base} {d.nanmean():+.1f}, cheaper in {int((d < 0).sum())} years, without 2007 / 2008 {d[~hard].nanmean():+.1f}{"" if int((~torch.isnan(v)).sum()) >= 4 else " (fewer than 4 source years: no claim)"} | plain {g('plain'):.1f} running {g('run'):.1f} shortage {g('short'):.1f} unserved {g('uns'):.1f} cold {g('coldc'):.1f} ({g('cold'):.0f} starts)")
        d = by(x["settled"] - B["settled"], al); print(f"   slope against the longest calm, source-year means, per 100 h: {100 * slope(cm, d):+.1f}, without 2007 {100 * slope(cm[n7], d[n7]):+.1f} | mean without 2008 / 2013 / 2019: settled {by(x['settled'], al)[~pick].mean():.1f}, minus {a.base} {d[~pick].mean():+.1f}")
        print("   by year, minus", a.base, dict(zip(Y, [round(q, 1) for q in d.tolist()])), "| real years only", round((x["settled"] - B["settled"])[:, ok, 0].mean().item(), 1))

    print("\nfootnote: F's settings (e-fold 8, outlook match) and E's design were picked on 2008 / 2013 / 2019 in earlier batches; E's price table comes from years it trained on, F's does not.")


if __name__ == "__main__":
    main()
