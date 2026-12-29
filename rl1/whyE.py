"""Why is E dearer than F.
facts : real / generated share of E's paths, plants, calms >= 48 h per year in the generated and the real training years, saved points of E on the real plant-years, paired
swap  : --fold k: F is fitted again as in the common test; E and F each played on the real left-out plant-years with their own and with the other's table of remaining production (tonne price). Tank level at the start of calms >= 48 h for both.
A calm: from an hour at which the cumulated plant energy minus the need at minimum load is at its highest so far to the lowest point before it comes back to that value; length = start to lowest point. Same start rule as rl1/calmcheck.py.
usage: python -m rl1.whyE facts | swap --fold 1"""
import argparse
import json

import torch

from . import common as C
from . import fores, params as P
from .common import ALL, FOLD, KEYS, OUT, Own, PL, Plants_caps, series, start, table, train_years
from .grid import Grid, Plants
from .store import Store

NEED = P.SP_MEOH * P.M_MIN + 0.0475 * P.GAMMA * P.M_MIN


def calms(e, least=48):
    """e [T] plant power, MW -> list of (start hour index = last hour before the shortfall, lowest hour, depth MWh)"""
    c = (e - NEED).double().cumsum(0).cpu().tolist(); out = []; t = 0; T = len(c)
    while t < T - 1:
        if c[t + 1] >= c[t]: t += 1; continue
        j = t + 1; lo = j
        while j < T and c[j] < c[t]: lo = j if c[j] < c[lo] else lo; j += 1
        if lo - t >= least: out.append((t, lo, c[t] - c[lo]))
        t = j
    return out


def power(st, caps, d, r, T=8760): return st.cf_wind[r, :T].float() * caps[d, 0].float() + st.cf_pv[r, :T].float() * caps[d, 1].float()


@torch.no_grad()
def facts(a):
    st = Store("cuda"); caps = Plants_caps(st); des = torch.unique(st.design); seen = torch.unique(st.design[~st.is_val]); print(f"E trains on {len(seen)} plants {seen.tolist()}; test plants {[int(des[p]) for p in PL]} among them: {[bool((seen == des[p]).any()) for p in PL]}")
    for k in FOLD:
        ys = train_years(k); wid = torch.nonzero(~st.w_val & torch.isin(st.source_year[st.w_run], torch.tensor(ys, device=st.dev))).flatten(); re = st.is_real[st.w_run[wid]]; print(f"fold {k}: {len(wid)} weather series drawn with equal chance, {int(re.sum())} real = {re.float().mean():.3f} of the paths, {32 * re.float().mean():.2f} of 32 per update; series per source year {torch.unique(st.source_year[st.w_run[wid]], return_counts=True)[1].tolist()}")
    w = torch.nonzero(~st.w_val & torch.isin(st.source_year[st.w_run], torch.tensor(ALL, device=st.dev))).flatten(); r = st.w_run[w]; g = torch.Generator().manual_seed(0); rows = {}
    for p in PL:
        o = {True: [], False: []}; by = {}
        for real in (True, False):
            q = r[st.is_real[r] == real]; q = q if real else q[torch.randperm(len(q), generator=g)[:210].to(q.device)]
            for x in q.tolist(): z = calms(power(st, caps, p, x)); o[real] += [z]; by.setdefault((int(st.source_year[x]), real), []).append(z)
        f = lambda L: (len(L), sum(len(z) for z in L) / len(L), sum(c[1] - c[0] for z in L for c in z) / max(1, sum(len(z) for z in L)), sum(c[1] - c[0] >= 96 for z in L for c in z) / len(L), sum(max([c[2] for c in z] + [0]) for z in L) / len(L) / 0.0475 / caps[p, 4].item()); rows[p] = {n: f(o[n]) for n in o}
        for n in (True, False): v = rows[p][n]; print(f"plant {p} {'real' if n else 'generated'}: {v[0]} years, calms >= 48 h per year {v[1]:.1f}, mean length {v[2]:.0f} h, >= 96 h per year {v[3]:.1f}, deepest shortfall of the year as share of the tank {v[4]:.2f}")
        print("   deepest shortfall by source year, real / mean of generated:", " ".join(f"{y}: {max([c[2] for c in by[(y, True)][0]] + [0]) / 0.0475 / caps[p, 4].item():.2f}/{(sum(max([c[2] for c in z] + [0]) for z in by.get((y, False), [[]])) / max(1, len(by.get((y, False), [])))) / 0.0475 / caps[p, 4].item():.2f}" for y in ALL))


@torch.no_grad()
def swap(a):
    from .vnet import VNet
    from .qpred import window_of
    st = Store("cuda"); dv = st.dev; k = a.fold; u = min(json.load(open(OUT / f"common_stop_E_{k}.json")).items(), key=lambda q: q[1])[0]; T = 8760; ys = train_years(k); tr = torch.cat([series(st, y) for y in ys]); te1 = torch.cat([series(st, y)[:1] for y in FOLD[k]]); pt = torch.tensor(PL, device=dv); G = Grid(Plants(Plants_caps(st)), 48, joint=True)
    val, ck = C.netval(st, G, f"c{k}E_u{u}", k); FE = table(st, G, val, pt, tr, f"c{k}E_u{u}", T); keep = {}; old = C.three; res = {}; caps = Plants_caps(st); i0 = [0]
    def rec(f): fores.REC = []; o = f(); x = torch.stack(fores.REC, 2).float(); fores.REC = None; return {**{q: o[q].cpu() for q in KEYS}, "track": x}
    def three(st, G1, v1, plants, tr_, te, B, T_):
        """called by history once per plant with a one-plant grid: F's own table as there, then the four plays on the real years"""
        assert torch.equal(tr_, tr); i = i0[0]; i0[0] += 1; ys_ = st.source_year[tr]; x = C.grid_run(st, G1, v1, plants, tr, None, B, T_, "training years, price 5000"); b = C.grid_run(st, G1, v1, plants, tr, (x["F"].to(dv), ys_), B, T_, "training years, own table"); FF = b["F"].to(dv); z = torch.zeros(len(te1), dtype=torch.long, device=dv); y = st.source_year[te1]; dE = torch.full_like(z, PL[i])
        for nm, F in (("F", FF), ("E", FE[i:i + 1])):
            res[(i, "F", nm)] = rec(lambda: C.operate(st, G1, v1, te1, z, Own(F, ys_, z, y), T_)); res[(i, "E", nm)] = rec(lambda: C.operate(st, G, val, te1, dE, Own(F, ys_, z, y), T_))
        print("   plant", PL[i], {f"{m} with {n}'s table": round(res[(i, m, n)]["settled"].mean().item(), 1) for m in "EF" for n in "EF"}, flush=True); torch.save(dict(res=res, FF={**keep.get("FF", {}), i: FF.cpu()}), OUT / f"whyE_{k}.pt"); keep.setdefault("FF", {})[i] = FF.cpu(); e = {q: x[q][:, :1] for q in KEYS}; return e, e
    C.three = three; a.ck = ""; a.smoke = False; a.T = T; te = torch.cat([series(st, y) for y in FOLD[k]]); C.history(st, k, torch.cat([tr, te]), PL, tr, te, a); C.three = old
    s0 = torch.load(OUT / f"common_F_{k}.pt")["test"]["settled"].view(5, len(FOLD[k]), 11)[..., 0]; print("check, F with its own table against the stored score:", [round((res[(i, 'F', 'F')]["settled"] - s0[i]).abs().max().item(), 2) for i in range(5)])
    print(f"fold {k}, E at {u}; settled on the real plant-years"); [print(f"   {PL[i]:2d} {y}: " + "  ".join(f"{m}/{n} {res[(i, m, n)]['settled'][j]:7.1f}" for m in "EF" for n in "EF")) for i in range(5) for j, y in enumerate(FOLD[k])]
    R = []
    for i, p in enumerate(PL):
        for j in range(len(te1)):
            for t, lo, dp in calms(power(st, caps, p, int(te1[j]))): R.append([p, FOLD[k][j], lo - t, dp / 0.0475 / caps[p, 4].item()] + [v for m in "EF" for x in [res[(i, m, m)]["track"][:, j]] for v in (x[0, t].item() / caps[p, 4].item(), x[1, max(0, t - 72):t + 1].mean().item(), x[1, t + 1:t + 25].mean().item(), x[1, t + 1:lo + 1].mean().item(), x[2, t + 1:lo + 1].sum().item())])
    Q = torch.tensor(R, dtype=torch.float64); torch.save(Q, OUT / f"whyE_calms_{k}.pt"); print(f"{len(Q)} calms >= 48 h; mean of E | F: tank at the start, load 72 h before, load in the first 24 h, load in the calm, unserved MWh per calm")
    for nm, m in (("all", Q[:, 2] > 0), ("48-96 h", Q[:, 2] < 96), (">= 96 h", Q[:, 2] >= 96)): print(f"   {nm:8s} n {int(m.sum())}: " + " | ".join(" ".join(f"{v:.2f}" for v in Q[m][:, a_:a_ + 5].mean(0).tolist()) for a_ in (4, 9)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--fold", type=int, default=1); a = ap.parse_args(); dict(facts=facts, swap=swap)[a.cmd](a)
