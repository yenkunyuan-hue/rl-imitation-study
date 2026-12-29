"""Where the gap to foresight arises. For every hour of a run: r_t = cost of the hour + J(state after) - J(state before), J = backward sweep of that plant-year with the weather known, at ONE fixed tonne price per plant-year: the dual price q of the foresight run
(the price at which the year just reaches 8760 t; 5000 if it cannot). Sum over the year = Lagrangian gap; settled gap = that + price term (missing tonnes x (5000 - q), or surplus x (q - 97)) - the same of foresight. J has no battery state, as the foresight itself.
rec  --fold k --kind fore|N4|S1|S1min : plays the run and keeps states and hourly cost -> out/gap/{kind}_{k}.pt     split --folds 2 3 : the tables
file format for others: H [kg], m [kg/h], A = warm modules, cost [USD, without tonne price], made [t], each [plant-years, 8760] after the hour, order plants x years of the fold"""
import argparse, types
import numpy as np
import torch
from . import common as C, fores as F_, params as P, s1 as M
from .common import FOLD, PL, Own, Plants_caps, series, start, train_years
from .fores import endv, start_value
from .grid import Grid, Plants
from .outlook import OUT as OO
from .settle import settle
from .sim import Sim
from .store import Store

T = 8760; GO = P.ROOT / "out" / "gap"; R = []; STOP = {1: 3500, 2: 3000, 3: 4500, 4: 2500}


@torch.no_grad()
def play2(pl, d, W, S, s, pick):
    B, T_ = W.shape; sim = Sim(pl.caps[d], hard=True); H0 = s["H"].clone(); acc = {k: torch.zeros(B, device=W.device, dtype=torch.float64) for k in ("c_run", "c_uns", "c_cold", "m_MeOH", "n_up", "P_uns")}; L = []
    for t in range(T_):
        s, i = sim.step(s, pick(t, s), W[:, t].double(), S[:, t].double())
        for k in acc: acc[k] += i[k]
        L.append(torch.stack([s["H"], s["m"], s["n_on"] + s["n_sb"], i["c_run"] + i["c_uns"] + i["c_cold"], i["m_MeOH"] / 1000]).cpu())
    R.append(torch.stack(L, 2)); made = acc["m_MeOH"] / 1000; req = float(T_); sh = (req - made).clamp(min=0); plain = (acc["c_run"] + acc["c_uns"] + acc["c_cold"] + P.C_SHORT * sh) / req; dH = s["H"] - H0; return dict(plain=plain, settled=settle(plain, made, req, dH), made=made, short=P.C_SHORT * sh / req, uns=acc["c_uns"] / req, coldc=acc["c_cold"] / req, run=acc["c_run"] / req, cold=acc["n_up"], H0=H0, dH=dH)


def rec(a):
    GO.mkdir(exist_ok=True); k = a.fold; keep = {}
    if a.kind in ("S1", "S1min"):
        M.play = lambda *q: keep.update(play2(*q)) or keep; M.MIN = a.kind == "S1min"
        M.run(argparse.Namespace(fold=k, ck=f"c{k}E_u{STOP[k]}", gen="GMcf", hours=24, smoke=False, floor=False, one=0, min=M.MIN, late=False, lptable=False, net=False, reserve=0, cfit="")); o = keep; r = R[-1]
    else:
        st = Store("cuda"); dv = st.dev; G = Grid(Plants(Plants_caps(st)), 48, joint=True); te = torch.cat([series(st, y)[:1] for y in FOLD[k]]); pt = torch.tensor(PL, device=dv); d = pt.repeat_interleave(len(te)); rr = te.repeat(5); W, S = st.cf_wind[rr, :T], st.cf_pv[rr, :T]
        if a.kind == "fore":
            F_.play = play2; o = F_.foresight(G, G.pl, d, W, S, start(G.pl.caps[d])); z = R[-1]; made = z[4].sum(1).view(-1, 2); j = (made - o["made"].cpu()[:, None]).abs().argmin(1); r = z.view(5, len(d), 2, T)[:, torch.arange(len(d)), j]
        else: ck = f"c{k}N4_u{STOP[k]}"; val, _ = C.netval(st, G, ck, k); tr = torch.cat([series(st, y) for y in train_years(k)]); own = Own(C.table(st, G, val, pt, tr, ck), st.source_year[tr], torch.arange(5, device=dv).repeat_interleave(len(te)), st.source_year[rr]); o = play2(G.pl, d, W, S, start(G.pl.caps[d]), lambda t, s: G.act(d, s, W[:, t], S[:, t], val(rr, d, t), P.C_SHORT * own(t // 24, (T - s["prod"]).float())).double()); r = R[-1]
    torch.save(dict(H=r[0].float(), m=r[1].float(), A=r[2].float(), cost=r[3], made=r[4], **{q: o[q].cpu() for q in ("settled", "dH", "made") if q != "made"}, total=o["made"].cpu(), **({"q": o["q"].cpu()} if "q" in o else {})), GO / f"{a.kind}_{k}.pt"); print(a.kind, k, "settled", round(o["settled"].mean().item(), 2), flush=True)


@torch.no_grad()
def regret(st, G, k, kinds):
    dv = st.dev; te = torch.cat([series(st, y)[:1] for y in FOLD[k]]); d = torch.tensor(PL, device=dv).repeat_interleave(len(te)); rr = te.repeat(5); W, S = st.cf_wind[rr, :T], st.cf_pv[rr, :T]; s0 = start(G.pl.caps[d]); f = torch.load(GO / f"fore_{k}.pt"); q = f["q"].to(dv).float()[:, None]; V = endv(G, G.pl, d, s0["H"], q); off = torch.zeros(len(d), device=dv, dtype=torch.float64); Z = {n: torch.load(GO / f"{n}_{k}.pt") for n in kinds}; at = lambda V, H, m, A: start_value(G, V, H, m, A, G.pl, d)[:, 0]; J = {n: torch.zeros(len(d), T + 1, dtype=torch.float64) for n in kinds}
    for t in range(T, -1, -1):
        for n, z in Z.items(): J[n][:, t] = (at(V, *([z[c][:, t - 1].to(dv) for c in ("H", "m", "A")] if t else [s0["H"], s0["m"], s0["n_on"] + s0["n_sb"]])) + off).cpu()
        if t: V = G.backup(d, W[:, t - 1], S[:, t - 1], V, q); c = V[:, :1, :1, :1].clone(); off += c.flatten().double(); V = V - c
    return {n: (Z[n]["cost"] - q.double().cpu() * Z[n]["made"] + J[n][:, 1:] - J[n][:, :-1]) / T for n in kinds}, Z, d.cpu(), (W * G.pl.caps[d, :1].float() + S * G.pl.caps[d, 1:2].float()).cpu(), q.cpu()[:, 0].double()


NAMES = ("below all", "lowest tenth", "middle", "highest tenth", "above all")
def classes(E, k, src, h):
    """class of the true energy of the next h hours among the 17 courses of the issue in force, per decision hour [plant-years, T]; -1 in the last days"""
    out = torch.full((len(E), T), -1); cap = Plants_caps(Store("cpu"))[list(PL)].float() if not hasattr(classes, "cap") else classes.cap; classes.cap = cap; cs = torch.cat([torch.zeros(len(E), 1), E.double().cumsum(1)], 1); n = len(FOLD[k])
    for j, y in enumerate(FOLD[k]):
        z = np.load(OO / f"courses17_GMcf_{y}.npz" if src == "old" else P.ROOT / "out" / "share" / "p15" / f"courses17_new_{y}.npz"); w, s = [torch.from_numpy(z[x][..., :h]).float().sum(3) / 250 for x in ("wind", "sun")]; wt = torch.from_numpy(z["weight"]).float(); t0 = torch.arange(0, T - h - 1, 3)
        for i in range(5): e = w[t0 // 3, i] * cap[i, 0] + s[t0 // 3, i] * cap[i, 1]; x = (cs[i * n + j, t0 + 1 + h] - cs[i * n + j, t0 + 1]).float()[:, None]; u = wt[t0 // 3, i] if wt.dim() > 1 else wt[None]; F = (u * (e < x)).sum(1); c = torch.where(F <= 0.1, 1, torch.where(F >= 0.9, 3, 2)); c = torch.where(x[:, 0] < e.amin(1), 0, torch.where(x[:, 0] > e.amax(1), 4, c)); out[i * n + j, (t0[:, None] + torch.arange(3)).flatten()] = c.repeat_interleave(3)
    return out


def split(a):
    st = Store("cuda"); G = Grid(Plants(Plants_caps(st)), 48, joint=True); K = ["fore"] + a.kinds; X = {n: [] for n in K}; CL = {q: [] for q in (("old", 24), ("new", 24), ("new", 72))}; plant = []
    for k in a.folds:
        r, Z, d, E, q = regret(st, G, k, K); plant.append(d); print(f"fold {k}: price q of the plant-years: mean {q.mean():.0f}, at 5000 in {(q > 4990).sum()} of {len(q)}")
        for n in K: X[n].append(r[n]); g = Z[n]["settled"] - Z["fore"]["settled"]; s = r[n].sum(1); m = -Z[n]["dH"] / P.GAMMA / 1000; ms = T - Z[n]["total"] + m; pt = torch.where(ms > 0, ms * (P.C_SHORT - q), -ms * (q - 97)) / T; print(f"   {n:7s} settled {Z[n]['settled'].mean():.1f}, gap {g.mean():.2f} | sum of r {s.mean():.2f}, price term {pt.mean():.2f}; foresight's own {r['fore'].sum(1).mean():.2f} USD/t | hours with r < -1e-3 USD/t: {(r[n] < -1e-3).double().mean() * 100:.2f} %, their sum {r[n][r[n] < 0].sum() / len(r[n]):.2f}", flush=True)
        for q_ in CL: CL[q_].append(classes(E, k, *q_))
    for (src, h), c in CL.items():
        c = torch.cat(c); print(f"\ntrue energy of the next {h} h in the 17 {src} courses, folds {a.folds}, {len(c)} plant-years | share of hours, then per run: share of the sum of r, r per hour in USD/t of the year x 1000 (mean over all hours = 1 x)")
        for i, nm in enumerate(NAMES): u = c == i; print(f"   {nm:14s} {u.double().mean() * 100:5.1f} % " + " ".join(f"| {n} {100 * torch.cat(X[n])[u].sum() / torch.cat(X[n]).sum():5.1f} %, {1000 * torch.cat(X[n])[u].mean():6.2f} ({torch.cat(X[n])[u].mean() / torch.cat(X[n]).mean():.1f} x)" for n in a.kinds), flush=True)
        u = c < 0; print(f"   last hours, no class {u.double().mean() * 100:.1f} %")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--fold", type=int, default=3); ap.add_argument("--folds", type=int, nargs="+", default=[2, 3]); ap.add_argument("--kind", default="N4"); ap.add_argument("--kinds", nargs="+", default=["N4", "S1", "S1min"]); a = ap.parse_args(); dict(rec=rec, split=split)[a.cmd](a)
