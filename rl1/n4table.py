"""Price of a missing tonne = 5000 x chance that the plant cannot make the rest. Two tables of 'production still to come' from the method's own training-year runs:
now: runs with the price table of a first pass (they throttle once ahead) | full: runs at 5000 until the year's 8760 t are made (still cut off by the target) | cap: runs at 5000 to the last day, target or not (what the plant CAN make).
1. squared error of both against 'the year ended short' along the played training years, own source year left out; 2. both played on the real left-out years.
usage: python -m rl1.n4table --fold 3 --ck c3N4_u4500 --name N4"""
import argparse, torch
from . import common as C
from .common import ALL, FOLD, KEYS, Own, PL, Plants_caps, series, train_years
from .grid import Grid, Plants
from .hist import OUT
from .store import Store


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--fold", type=int, required=True); ap.add_argument("--ck", required=True); ap.add_argument("--name", default="N4"); a = ap.parse_args()
    st = Store("cuda"); dv = st.dev; k = a.fold; T = 8760; G = Grid(Plants(Plants_caps(st)), 48, joint=True); val, ck = C.netval(st, G, a.ck, k); assert not set(int(y) for y in ck["years"].split(",")) & set(FOLD[k]); pt = torch.tensor(PL, device=dv); tr = torch.cat([series(st, y) for y in train_years(k)]); ys = st.source_year[tr]; f = OUT / f"twotables_{a.ck}.pt"
    if f.exists(): o = torch.load(f, map_location=dv); full, now = o["full"], o["now"]
    else:
        x = C.grid_run(st, G, val, pt, tr, None, 512, T, "training years, price 5000"); full = x["F"].to(dv); y = C.grid_run(st, G, val, pt, tr, (full, ys), 512, T, "training years, table of full price"); now = y["F"].to(dv); torch.save(dict(full=full, now=now, rows=tr, years=ys), f)
    g = OUT / f"captable_{a.ck}.pt"
    if g.exists(): cap = torch.load(g, map_location=dv)["cap"]
    else: cap = C.grid_run(st, G, val, pt, tr, lambda p, y, i: (lambda day, need: torch.ones_like(need)), 512, T, "training years, 5000 to the last day")["F"].to(dv); torch.save(dict(cap=cap, rows=tr, years=ys), g)
    TB = (("now", now), ("full", full), ("cap", cap)); print("whole year made at 5000 to the last day, t: mean / sd / .1 quantile by plant", [(p, round(cap[i, :, 0].mean().item()), round(cap[i, :, 0].std().item()), round(cap[i, :, 0].quantile(0.1).item())) for i, p in enumerate(PL)], flush=True)
    N, D = len(tr), now.shape[2]; W = (ys[None] != ys[:, None]).float(); print("squared error against 'the year ended short', played training years, own source year left out: plant, share of short years, table now | full, and by quarter of the year")
    for i, p in enumerate(PL):
        need = T - (now[i, :, :1] - now[i]); short = (now[i, :, 0] < T - 1).float(); e = {}
        for nm, F in ((n_, t_[i]) for n_, t_ in TB):
            q = torch.stack([torch.where(need[:, d] > 0, (W * (F[None, :, d] < need[:, d, None])).sum(1) / W.sum(1), torch.zeros(N, device=dv)) for d in range(0, 364, 7)], 1); e[nm] = ((q - short[:, None]) ** 2, q)
        s = lambda v: " ".join(f"{x.mean():.3f}" for x in v.split(13, 1)); print(f"   {p:2d} short {short.mean():.2f} | " + " || ".join(f"{n_} {e[n_][0].mean():.4f}, by quarter {s(e[n_][0])}, mean chance {s(e[n_][1])}" for n_, _ in TB), flush=True)
    n = len(FOLD[k]); te = torch.cat([series(st, y)[:1] for y in FOLD[k]]); r = te.repeat(5); d = pt.repeat_interleave(n); pos = torch.arange(5, device=dv).repeat_interleave(n); R = {}
    for nm, F in TB:
        o = C.operate(st, G, val, r, d, Own(F, ys, pos, st.source_year[r]), T); R[nm] = {q: o[q].double().cpu().view(5, n) for q in KEYS}; res = {q: torch.full((5, n, 11), float("nan"), dtype=torch.float64) for q in KEYS}
        for q in KEYS: res[q][:, :, 0] = R[nm][q]
        torch.save(dict(test={q: v.flatten() for q, v in res.items()}), OUT / f"common_{a.name}t{nm}_{k}.pt")
    b = torch.load(OUT / f"common_{a.name}_{k}.pt")["test"]["settled"].view(5, n, 11)[..., 0]; print(f"fold {k}: check now against the stored score, largest difference {(R['now']['settled'] - b).abs().max():.2f}")
    for nm, _ in TB: z = R[nm]["settled"] - R["now"]["settled"]; print(f"fold {k} {nm}: settled {R[nm]['settled'].mean():.1f}, minus now {z.mean():+.1f}, by plant {[round(v, 1) for v in z.mean(1).tolist()]} by year {dict(zip(FOLD[k], [round(v, 1) for v in z.mean(0).tolist()]))}; missing t {R[nm]['short'].mean() * 1.752:.1f} unserved MWh {R[nm]['uns'].mean() * 4.38:.2f} starts {R[nm]['cold'].mean():.0f}", flush=True)


if __name__ == "__main__":
    main()
