"""Batch 33, teacher only: 156 known plants on plant 0's years, 2005-2020 real (A) and the 16 synthetic years behind plant 0 (B). Explains only, chooses no frozen plant.
python -m rl1.design.teach33 check                 plant 0 and 301 on the 14 real exam years against the stored rows (exam_F.pt); writes out/design/d33_ok or stops
python -m rl1.design.teach33 run --set real --part 0/4
python -m rl1.design.teach33 extra --set real       surface as rl1/design/fit.py, then the 8 plants of S3 around its optimum (pattern of 300-307), played on the same 16 years
python -m rl1.design.teach33 rows                   both sets -> out/share/design27/d33_rows_teacher.csv, d33_plants_extra.csv"""
import argparse, csv, time
import numpy as np, torch
from . import fit as FT, plants as Q
from .. import fores
from ..common import KEYS, start as start_state
from ..grid import Grid, Plants
from ..store import D0, Store
O = Q.O; N0 = {128: 0, **{129 + i: 200 + i for i in range(12)}, **{142 + i: 300 + i for i in range(8)}, **{150 + i: 400 + i for i in range(7)}}; POS = list(range(129 - 1)) + sorted(N0); no = lambda p: N0.get(p, None) if p >= 128 else p


def weather(s): z = np.load(O / "d33_weather.npz"); k = "real" if s == "real" else "syn"; return z["years"].tolist(), torch.from_numpy(z[f"{k}_wind"]).cuda(), torch.from_numpy(z[f"{k}_sun"]).cuda()


@torch.no_grad()
def play(caps, W, S, part=96):
    """caps [P,5], W S [Y,8760] -> scores [P,Y]"""
    Grid.LOW = True; fores.FULLREC = True; c = caps.cuda().double(); pl = Plants(c); G = Grid(pl, 48, joint=True); n = len(W); d = torch.arange(len(c), device="cuda").repeat_interleave(n); y = torch.arange(n, device="cuda").repeat(len(c)); Z = []; tic = time.time()
    for i in torch.arange(len(d), device="cuda").split(part): Z.append({k: v.cpu() for k, v in fores.foresight(G, pl, d[i], W[y[i]], S[y[i]], start_state(pl.caps[d[i]])).items() if k in KEYS}); torch.cuda.empty_cache(); print(f"   {sum(len(z['made']) for z in Z)} of {len(d)}, {time.time() - tic:.0f} s, peak {torch.cuda.max_memory_reserved() / 1e9:.1f} GB", flush=True)
    return {k: torch.cat([z[k] for z in Z]).view(len(c), n) for k in Z[0]}


def check():
    Y, W, S = weather("real"); st = Store("cuda"); old = {(q["plant"], q["year"]): q["settled"] for q in torch.load(O / "exam_F.pt")}; ys = [y for y in Y if (128, y) in old]; assert len(ys) == 14 and Y == list(range(2005, 2021)); m = 0
    for y in ys: r = int(torch.nonzero((st.source_year == y) & st.is_real)[0]); a, b = (W[Y.index(y)] - st.cf_wind[r, :8760]).abs(), (S[Y.index(y)] - st.cf_pv[r, :8760]).abs(); m = max(m, a.max().item(), b.max().item()); print(y, "weather against ours, largest difference wind, sun", a.max().item(), b.max().item(), flush=True)
    T = Q.table(); i = [Y.index(y) for y in ys]; o = play(T[[128, 157]], W[i], S[i])["settled"]; e = o - torch.tensor([[old[p, y] for y in ys] for p in (128, 301)]); print("plant 0 minus stored", [round(v, 4) for v in e[0].tolist()], "\n301 minus stored", [round(v, 4) for v in e[1].tolist()]); c = {int(r["plant"]): [float(r[k]) for k in ("wind_MW", "PV_MW", "modules", "battery_MWh", "tank_t")] for r in csv.DictReader(open(O / "d33_plants.csv"))}; h = lambda p: 128 if p == 128 else no(p)
    q = 0
    for p in POS: v = c[128 if p == 128 and 128 in c and p not in c else (p if p < 129 else no(p))]; x = T[p].tolist(); q = max(q, *[abs(u - w) for u, w in zip(v, x[:4] + [x[4] / 1000])])
    print("plants", len(POS), "largest difference of the list to our table", q); assert len(POS) == len(c) == 156 and q < .02 and e.abs().max() < .02 and m < 1e-4, "CHECK FAILED"; (O / "d33_ok").write_text("ok\n"); print("CHECK OK")


def load(s):
    f = [torch.load(O / f"d33_{s}_{i}.pt") for i in range(4)]; R = {}
    for o in f:
        for j, p in enumerate(o["pos"]): R[p] = {k: v[j] for k, v in o["res"].items()}
    assert sorted(R) == POS; return R


def extra(s):
    R = load(s); x = Q.table()[POS].double(); m = torch.stack([R[p]["settled"].double().mean() for p in POS]); tot = m + Q.fixed(x); g = FT.GP(x, m); e = (g.loo - m).abs(); near = tot < tot.min() + 60; b, c, lo, hi = FT.best(g); print(f"{s}: surface left-one-out error all {e.mean():.2f}, near the best {e[near].mean():.2f}; lowest total by the surface {c:.2f} at {FT.show(b)}; within 1 USD/t: wind {lo[0]:.1f}-{hi[0]:.1f}, PV {lo[1]:.1f}-{hi[1]:.1f}, modules {lo[2]:.0f}-{hi[2]:.0f}, battery {lo[3]:.2f}-{hi[3]:.2f}, tank {lo[4] / 1000:.1f}-{hi[4] / 1000:.1f} t", flush=True)
    w, p, n, _, t = b.tolist(); L = [(w, p, n, t), (w, p, n, .87 * t), (w, p, n, 1.13 * t), (w - 2, p + 4, n, t), (w + 2, p - 4, n, t), (.96 * w, .96 * p, n, t), (1.05 * w, 1.05 * p, n, t), (w, p, n - 1, t)]; X = torch.tensor([[round(a, 1), max(0., round(q, 1)), k, 1., round(h / 100) * 100.] for a, q, k, h in L], dtype=torch.float64); Y, W, S = weather(s); o = play(X, W, S); torch.save(dict(res=o, caps=X, surface=(b, c, lo, hi)), O / f"d33_{s}_extra.pt"); print("EXTRA DONE")


def rows():
    K = ("run", "short", "uns", "coldc", "settled", "made"); L = ["weather,plant,year,running_USD_per_t,shortage_USD_per_t,unserved_USD_per_t,cold_start_USD_per_t,settled_operating_USD_per_t,methanol_t"]; E = ["weather,plant,wind_MW,PV_MW,modules,battery_MWh,tank_t"]
    for s, b in (("real", 500), ("syn", 520)):
        R = {128 if p == 128 else no(p): v for p, v in load(s).items()}; x = torch.load(O / f"d33_{s}_extra.pt"); C = {128 if p == 128 else no(p): Q.table()[p].double() for p in POS}
        for j, c in enumerate(x["caps"]): R[b + 10 + j] = {k: v[j] for k, v in x["res"].items()}; C[b + 10 + j] = c; E.append(f"{s},{b + 10 + j}," + ",".join(f"{v:g}" for v in c[:4].tolist()) + f",{c[4] / 1000:g}")
        Y = weather(s)[0]; [L.append(f"{s},{p},{y}," + ",".join(f"{R[p][k][i]:.4f}" for k in K)) for p in sorted(R) for i, y in enumerate(Y)]; T = {p: R[p]["settled"].double() + Q.fixed(C[p][None]).item() for p in R}; o = sorted(T, key=lambda p: T[p].mean()); z = T[o[0]] - T[128]; print(f"== {s}: plant 0 (128) total {T[128].mean():.2f}; best {o[0]} minus plant 0 {z.mean():+.2f} +- {z.std() / 4:.2f}, lower {(z < 0).sum()}/16; 301 minus plant 0 {(T[301] - T[128]).mean():+.2f}")
        for p in o[:12]: d = T[p] - T[128]; print(f"   {p}: total {T[p].mean():.2f} ({d.mean():+.2f} +- {d.std() / 4:.2f}) {FT.show(C[p])}")
        print("   within 1 USD/t of the best:", [p for p in o if T[p].mean() < T[o[0]].mean() + 1])
    g = O.parent / "share" / "design27"; (g / "d33_rows_teacher.csv").write_text("\n".join(L) + "\n"); (g / "d33_plants_extra.csv").write_text("\n".join(E) + "\n"); print("ROWS DONE", len(L) - 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--set"); ap.add_argument("--part"); a = ap.parse_args()
    if a.cmd == "run": assert (O / "d33_ok").exists(), "check first"; i, n = map(int, a.part.split("/")); f = O / f"d33_{a.set}_{i}.pt"; assert n == 4 and not f.exists(); q = POS[i::n]; Y, W, S = weather(a.set); torch.save(dict(res=play(Q.table()[q], W, S), pos=q), f); print("RUN DONE", f.name)
    else: dict(check=check, extra=lambda: extra(a.set), rows=rows)[a.cmd]()
