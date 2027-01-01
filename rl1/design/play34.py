"""Batch 34, J (48 h, 256 merged to 16, Et, r of 1981-2004) and the teacher on the 40 candidates. Plants: out/c34/d34_plants.csv (plant, wind_MW, PV_MW, modules, battery_MWh, tank_t).
P15=p15wh3_b100 python -m rl1.design.play34 F --part 0/4                teacher, 40 plants x 2005-2015 -> out/c34/F_{i}.pt
... table --part 0/2                                                    Et's tonne price per plant from its own plays 1981-2004 -> out/c34/tab_{plant}.pt
... J [--hours-left 11]                                                 worker: takes (year, five plants) not yet taken -> out/c34/J_{year}_{g}.pt
... same                                                                test of this code: plant 0 and 202 in 1989 with old Ew, old r, old table against the rows of 30 Dec"""
import argparse, csv, json, os, time
import torch
from .. import common as C, fores, fuse as F, p15 as M, params as P
from ..common import KEYS, Own, start as start_state
from ..grid import Grid, Plants
from ..hist import OUT
from ..p15gen import OLD
from ..qpred import window
from ..vnet import VNet
from . import plants as Q
from .clean34 import C as DIR, W34, real
from .years34 import DESIGN, EXAM, TRAIN, guard
G5 = 5; FROZEN = "d34_frozen.csv"          # written by hand from the brief, after we have frozen the plants; without it no exam year can be played


def plants(f="d34_plants.csv"): r = list(csv.DictReader(open(DIR / f))); return [int(x["plant"]) for x in r], torch.tensor([[float(x["wind_MW"]), float(x["PV_MW"]), float(x["modules"]), float(x["battery_MWh"]), 1000 * float(x["tank_t"])] for x in r], dtype=torch.float64)


def upd(m=""): return json.loads((DIR / f"steps{m}.json").read_text())["updates"]


def etnet(G, dv, u=0, m=""):
    """m = "g": Et2, trained half on generated years 1981-2004 (side question)"""
    u = u or upd(m); f = OUT / f"Et34{m}all_u{u}.pt"; ck = torch.load(f, map_location=dv); ys = [int(y) for y in ck["years"].split(",")]; assert ys == list(TRAIN) and ck["u"] == u; n = VNet(G, ck["model"]["cmu"], ck["model"]["csd"]).to(dv).eval(); n.load_state_dict(ck["model"]); print("value network", f.name, flush=True); return n.requires_grad_(False), ys


def go(k): assert (DIR / f"GO{k}").exists(), "STOP: the release for this step is not here"


GEN = [f"{y}_{c:02d}" for y in range(2021, 2026) for c in range(50)]


def teacher(i, n, f, t, X=False, gen=False):
    from .teach33 import play
    years = GEN if gen else EXAM if X else DESIGN; assert (X or gen) == (f == FROZEN); X = X or gen; X and go(2 if gen else 1); guard(f"teacher on {f}", (), [int(str(y)[:4]) for y in years], "exam" if X else "design"); no, cp = plants(f); w = torch.stack([real(y) for y in years]).cuda(); q = list(range(len(no)))[i::n]; torch.save(dict(res=play(cp[q], w[:, 0], w[:, 1], 72), plants=[no[j] for j in q], caps=cp[q], years=years), DIR / f"{t}_{i}.pt"); print("F DONE", i)


def frows(n, f, t, X=False, gen=False):
    import hashlib
    from .clean34 import O
    no, cp = plants(f); YS = GEN if gen else EXAM if X else DESIGN; R = {p: {k: v[j] for k, v in o["res"].items()} for i in range(n) for o in [torch.load(DIR / f"{t}_{i}.pt")] for j, p in enumerate(o["plants"])}; assert sorted(R) == sorted(no); fx = Q.fixed(cp); K = ("run", "short", "uns", "coldc", "settled", "made"); L = ["plant,year,running_USD_per_t,shortage_USD_per_t,unserved_USD_per_t,cold_start_USD_per_t,settled_operating_USD_per_t,methanol_t,fixed_USD_per_t,wind_MW,PV_MW,modules,battery_MWh,tank_t"]
    for j, p in enumerate(no): L += [f"{p},{y}," + ",".join(f"{R[p][k][i]:.4f}" for k in K) + f",{fx[j]:.4f}," + ",".join(f"{v:.5g}" for v in cp[j, :4].tolist()) + f",{cp[j, 4] / 1000:.5g}" for i, y in enumerate(YS)]
    g = O / f"d34_{'gen' if gen else 'exam' if X else 'rows'}_teacher_{t}.csv"; g.write_text("\n".join(L) + "\n"); m = torch.stack([R[p]["settled"].double().mean() for p in no]) + fx; print("lowest mean totals:", [(no[j], round(m[j].item(), 1), [round(v, 1) for v in cp[j].tolist()]) for j in m.argsort()[:12].tolist()]); print(hashlib.sha256(g.read_bytes()).hexdigest(), g.name, len(L) - 1, "rows\nROWS DONE")


@torch.no_grad()
def table(i, n, u=0, m="", only=0):
    from .et34 import Wx
    no, cp = plants(); q = [j for j in range(len(no))[i::n] if (not only or no[j] == only) and not (DIR / f"tab{m}_{no[j]}.pt").exists()]; st = Wx(TRAIN); st.source_year = torch.tensor(TRAIN, device="cuda"); G = Grid(Plants(cp.cuda()), 48, joint=True); net, ys = etnet(G, "cuda", u, m); u = u or upd(m); guard("tonne price of Et", ys, TRAIN, "train"); cap = G.pl.caps.float(); val = lambda r, d, t: net(window(st, r, torch.full((len(r),), t, device="cuda")), cap[d]); tr = torch.arange(len(TRAIN), device="cuda")
    for a in range(0, len(q), 20):
        pt = torch.tensor(q[a:a + 20], device="cuda"); f0 = C.grid_run(st, G, val, pt, tr, None, 512, 8760, "Et, 1981-2004, price 5000")["F"].cuda(); z = C.grid_run(st, G, val, pt, tr, (f0, st.source_year), 512, 8760, "Et, 1981-2004, table of full price"); [torch.save(dict(now=z["F"][j].clone(), settled=z["settled"][j].clone(), plant=no[p], caps=cp[p], years=list(TRAIN), u=u), DIR / f"tab{m}_{no[p]}.pt") for j, p in enumerate(q[a:a + 20])]
    print("TABLE DONE", i, flush=True)


@torch.no_grad()
def one(W, me, F_, ys, d, y, part, name):
    """plants d (rows of the capacity table) in year y, or in the years of the list y, one for each"""
    st, dv = W.st, W.dv; m = len(d); yy = torch.tensor([W.ix[v] for v in (y if isinstance(y, list) else [y] * m)], device=dv); r = W.row[yy]; own = Own(F_, ys, torch.arange(m, device=dv), st.source_year[r]); fores.FULLREC, fores.REC = True, []; tic = time.time(); T = 8760
    def pick(t, s):
        if t % 1460 == 1459: print(f"   {name} hour {t}, {time.time() - tic:.0f} s", flush=True)
        vt = P.C_SHORT * own(t // 24, (8800 - s["prod"]).float()); tt = torch.full((m,), t, device=dv); V = me.renew(yy, tt, d, vt, part=part)[0]; return W.G.act(d, s, st.cf_wind[r, t], st.cf_pv[r, t], V[..., None], vt).double()
    o = {z: q.cpu() for z, q in fores.play(W.G.pl, d, st.cf_wind[r, :T], st.cf_pv[r, :T], start_state(W.G.pl.caps[d]), pick).items() if z in KEYS}; x = torch.stack(fores.REC, 2); fores.REC = None; return o, x, time.time() - tic


def world(cp, years): M.Plants_caps = lambda st: cp.to(st.dev); W = W34(list(years)); assert len(W.cap) == len(cp); Grid.LOW = True; return W


class Alone:
    """in the place of the roll-out: the value network by itself, no forecast"""
    def __init__(self, W): self.W = W
    def renew(self, yy, tt, d, vt, part=0): W = self.W; return (W.at(W.E(window(W.st, W.row[yy], tt), W.cap[d]), vt),)


def single(a):
    """batch 35: plant --only on 2005-2015 with network --mix. alone: the network by itself; roll: J (five years side by side). Aim, B1, tonne price as in J"""
    m = a.mix; no, cp = plants(); j = no.index(a.only); W = world(cp, DESIGN); W.E, ys = etnet(W.G6, W.dv, 0, m); z = torch.load(DIR / "fuse34.pt"); guard(f"{a.cmd}{m}, plant {a.only}", set(ys) | set(z["years"]), DESIGN, "design"); t = torch.load(DIR / f"tab{m}_{a.only}.pt", map_location=W.dv); assert t["u"] == upd(m) and t["years"] == list(TRAIN) and torch.equal(t["caps"].cpu(), cp[j]); yt = torch.tensor(TRAIN, device=W.dv); R = []
    if a.cmd == "alone": me = Alone(W)
    else: me = F.Roll(W, z["r"], nc=1016); me.hours = 48
    k = 11 if a.cmd == "alone" else 5
    for i in range(0, len(DESIGN), k):
        y = list(DESIGN[i:i + k]); n = len(y); o, _, s = one(W, me, t["now"][None].expand(n, -1, -1), yt, torch.full((n,), j, device=W.dv), y, a.part_, f"{a.cmd}{m} {y[0]}+"); R.append(o); print(y, [round(v, 2) for v in o["settled"].tolist()], f"{s:.0f} s", flush=True)
    R = {q: torch.cat([o[q] for o in R]) for q in R[0]}; torch.save(dict(res=R, plant=a.only, years=DESIGN, caps=cp[j]), DIR / f"{a.cmd}{m}_{a.only}.pt"); print(f"mean settled {R['settled'].double().mean():.2f}\nSINGLE DONE", a.cmd, m)


def order(cp): return sorted(range(len(cp)), key=lambda j: (not 7000 <= cp[j, 4].item() <= 10500, j))  # tanks of 7 to 10.5 t first


def pick_(z, sub):
    """only the plants of the list sub ("614,602"), in this order"""
    if not sub: return z
    no, cp = z; k = [no.index(int(p)) for p in sub.split(",")]; return [no[i] for i in k], cp[k]


def jrows(m="", X=False, gen=False, sub=""):
    import hashlib
    from .clean34 import O
    no, cp = pick_(plants(FROZEN if X or gen else "d34_plants.csv"), sub); YS = GEN if gen else EXAM if X else DESIGN; pre = "JG" if gen else "JX" if X else "J"; R = {}
    for f in DIR.glob(f"{pre}{m}_*.pt"):
        o = torch.load(f)
        for j, p in enumerate(o["plants"]): y = o["year"][j] if isinstance(o["year"], list) else o["year"]; assert (p, y) not in R and torch.equal(o["caps"][j], cp[no.index(p)]); R[p, y] = {k: v[j].item() for k, v in o["res"].items()}
    lack = [(p, y) for p in no for y in YS if (p, y) not in R]; assert not lack and len(R) == len(no) * len(YS), f"STOP: {len(lack)} plant years lacking"; fx = Q.fixed(cp); K = ("run", "short", "uns", "coldc", "settled", "made"); me = {"": "J-A", "g": "J-B", "h": "J-C"}[m]; L = ["method,plant,year,running_USD_per_t,shortage_USD_per_t,unserved_USD_per_t,cold_start_USD_per_t,settled_operating_USD_per_t,methanol_t,fixed_USD_per_t,wind_MW,PV_MW,modules,battery_MWh,tank_t"]
    for j, p in enumerate(no): L += [f"{me},{p},{y}," + ",".join(f"{R[p, y][k]:.4f}" for k in K) + f",{fx[j]:.4f}," + ",".join(f"{v:.5g}" for v in cp[j, :4].tolist()) + f",{cp[j, 4] / 1000:.5g}" for y in YS]
    g = O / f"d34_{'gen' if gen else 'exam'}_{me}.csv" if X or gen else O / ("d34_rows_J.csv" if not m else dict(g="d35_rows_JB.csv", h="d35_rows_JC.csv")[m]); assert not g.exists(); g.write_text("\n".join(L) + "\n"); m = torch.tensor([sum(R[p, y]["settled"] for y in YS) / len(YS) for p in no]) + fx; print("lowest mean totals:", [(no[j], round(m[j].item(), 1), [round(v, 1) for v in cp[j].tolist()]) for j in m.argsort()[:12].tolist()]); print(hashlib.sha256(g.read_bytes()).hexdigest(), g.name, len(L) - 1, "rows\nROWS DONE")


def J(a):
    X, m = a.exam, a.mix; years, part, pre = (EXAM, "exam", f"JX{m}") if X else (DESIGN, "design", f"J{m}"); X and go(1); no, cp = pick_(plants(FROZEN if X else "d34_plants.csv"), a.plants if X else ""); tic = time.time(); W = world(cp, years); W.E, ys = etnet(W.G6, W.dv, 0, m); z = torch.load(DIR / "fuse34.pt"); guard("J: Et, r, tonne price, sun days", set(ys) | set(z["years"]), years, part); tb = [torch.load(DIR / f"tab{m}_{p}.pt", map_location=W.dv) for p in no]; u = upd(m); assert all(t["u"] == u for t in tb), "STOP: price tables of another point of Et"; assert all(t["years"] == list(TRAIN) and torch.equal(t["caps"].cpu(), c) for t, c in zip(tb, cp)); F_ = torch.stack([t["now"] for t in tb]); yt = torch.tensor(TRAIN, device=W.dv); me = F.Roll(W, z["r"], nc=1016); me.hours = 48; last = 0.
    od = order(cp); mid = sum(7000 <= v <= 10500 for v in cp[:, 4].tolist()); gs = list(range(0, len(no), G5)); print("order of plants", [no[j] for j in od], flush=True)
    for y, g in [(y, g) for half in ([g for g in gs if g < mid], [g for g in gs if g >= mid]) for y in years for g in half]:
        if True:
            f = DIR / f"{pre}_{y}_{g // G5}.pt"; lock = DIR / f"{pre}_{y}_{g // G5}.lock"
            if f.exists() or (DIR / f"PAUSE_{pre}").exists() or time.time() - tic + 1.2 * last > a.left * 3600: continue
            try: os.mkdir(lock)
            except FileExistsError: continue
            d = torch.tensor(od[g:g + G5], device=W.dv); o, x, last = one(W, me, F_[d], yt, d, y, a.part_, f"J {y} plants {no[od[g]]}+"); torch.save(dict(res=o, x=x, plants=[no[i] for i in d.tolist()], caps=cp[d.cpu()], year=y), f.with_suffix(".tmp")); f.with_suffix(".tmp").rename(f); print(f"SAVED {f.name} {last:.0f} s, settled {[round(v, 1) for v in o['settled'].tolist()]}", flush=True)
    print("WORKER DONE", len(list(DIR.glob(f'{pre}_*.pt'))), flush=True)


def parts(a, cp, no, items):
    """world of these years with network, tonne prices and roll-out as in J"""
    m = a.mix; W = world(cp, items); W.E, ys = etnet(W.G6, W.dv, 0, m); z = torch.load(DIR / "fuse34.pt"); tb = [torch.load(DIR / f"tab{m}_{p}.pt", map_location=W.dv) for p in no]; assert all(t["u"] == upd(m) and t["years"] == list(TRAIN) and torch.equal(t["caps"].cpu(), c) for t, c in zip(tb, cp)); me = F.Roll(W, z["r"], nc=1016); me.hours = 48; return W, me, torch.stack([t["now"] for t in tb]), torch.tensor(TRAIN, device=W.dv), sorted(set(ys) | set(z["years"]))


def gen(a, test=None):
    """second test set: generated years in ONE plant, five copies side by side; worker as J"""
    m = a.mix; test or go(2); no, cp = pick_(plants("d34_plants.csv" if test else FROZEN), a.plants); assert len(no) == 1; tic = time.time(); last = 0.
    for c in range(0, 50, 5):
        for y in ([0] if test else range(2021, 2026)):
            it = test or [f"{y}_{k:02d}" for k in range(c, c + 5)]; f = DIR / (f"testgen{m}.pt" if test else f"JG{m}_{no[0]}_{y}_{c:02d}.pt"); lock = f.with_suffix(".lock")
            if f.exists() or (DIR / f"PAUSE_JG{m}").exists() or time.time() - tic + 1.2 * last > a.left * 3600: continue
            try: os.mkdir(lock)
            except FileExistsError: continue
            W, me, F_, yt, ys = parts(a, cp, no, it); guard(f"J{m} on generated copies {it[0]}+", ys, [int(q[:4]) for q in it], "design" if test else "exam"); n = len(it); o, x, last = one(W, me, F_.expand(n, -1, -1), yt, torch.zeros(n, dtype=torch.long, device=W.dv), it, a.part_, f"JG{m} {it[0]}+"); torch.save(dict(res=o, x=x, plants=no * n, caps=cp.expand(n, -1), year=it), f.with_suffix(".tmp")); f.with_suffix(".tmp").rename(f); del W, me; torch.cuda.empty_cache(); print(f"SAVED {f.name} {last:.0f} s", flush=True)
    print("GEN WORKER DONE", flush=True)


@torch.no_grad()
def dry(a):
    """load everything the exam needs and take trajectories at some hours; no play, no cost"""
    from ..fuse import chosen
    no, cp = pick_(plants(), "614,602"); T = torch.arange(100, 8760, 611)
    def look(W, y): i = torch.full((len(T),), W.ix[y], device=W.dv); w, s, p = chosen(W, i, T.to(W.dv), torch.zeros_like(i), 1016); assert torch.isfinite(w).all() and torch.isfinite(s).all() and w.min() >= 0 and w.max() <= 1.001 and s.max() <= 1.001 and (p.sum(1) - 1).abs().max() < 1e-4; r = W.row[W.ix[y]]; h = (T[:, None].to(W.dv) + 1 + torch.arange(24, device=W.dv)) % 8760; return tuple(w.shape), round(((w[..., :24].mean(2) * p).sum(1) - W.st.cf_wind[r, h].mean(1)).pow(2).mean().sqrt().item(), 3)
    for m in ("", "g"): a.mix = m; W, me, F_, yt, ys = parts(a, cp, no, EXAM); guard(f"dry load J{m}", ys, EXAM, "exam"); print("tables", tuple(F_.shape), "| real years, trajectories and 24-h wind error:", {y: look(W, y) for y in EXAM}, flush=True); del W, me; torch.cuda.empty_cache()
    e = {}
    for c in range(0, 250, 5): W = world(cp, GEN[c:c + 5]); e.update({q: look(W, q)[1] for q in GEN[c:c + 5]}); del W; torch.cuda.empty_cache(); print(GEN[c], "ok", flush=True) if c % 50 == 0 else None
    assert len(e) == 250; print("generated: 250 loaded, 24-h wind error mean", round(sum(e.values()) / 250, 3), "worst", max(e.values())); print("DRY DONE")


def same(a):
    f = next(q for q in sorted((P.ROOT / "out" / "design").glob("J_2_128_*.pt")) if 1989 in torch.load(q)["years"]); o = torch.load(f); print(f.name, o["plants"], o["years"], o["hours"], o["nc"]); assert o["hours"] == 48 and o["nc"] == 1016; ps = [128, 131]; cp = Q.table()[ps]; W = world(cp, [1989]); ck = torch.load(OUT / "c2Ew_u3000.pt", map_location=W.dv); W.E = VNet(W.G6, ck["model"]["cmu"], ck["model"]["csd"]).to(W.dv).eval().requires_grad_(False); W.E.load_state_dict(ck["model"]); T, yt = {}, None
    for g in sorted((P.ROOT / "out" / "design").glob("tablew_2_*.pt")): z = torch.load(g, map_location=W.dv); yt = z["years"]; T.update({p: z["now"][i] for i, p in enumerate(z["plants"])})
    me = F.Roll(W, torch.load(F.FAM / "fuse_2.pt")["r"], nc=1016); me.hours = 48; n = len(o["years"]); r, _, s = one(W, me, torch.stack([T[p] for p in ps]), yt, torch.arange(2, device=W.dv), 1989, a.part_, "test"); b = o["res"]["settled"].view(-1, n)[[o["plants"].index(p) for p in ps], o["years"].index(1989)]; print("new code", r["settled"].tolist(), "stored", b.tolist(), f"{s:.0f} s"); assert (r["settled"] - b).abs().max() < .3, "STOP"; print("SAME OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--part", default="0/1"); ap.add_argument("--file", default="d34_plants.csv"); ap.add_argument("--tag", default="S2"); ap.add_argument("--chunk", dest="part_", type=int, default=25); ap.add_argument("--hours-left", dest="left", type=float, default=11.); ap.add_argument("--u", type=int, default=0, help="table: point of the final run, before the check has ended"); ap.add_argument("--mix", default="", help="g: Et2"); ap.add_argument("--only", type=int, default=0); ap.add_argument("--plants", default=""); ap.add_argument("--gen", action="store_true"); ap.add_argument("--exam", action="store_true"); a = ap.parse_args(); i, n = map(int, a.part.split("/")); dict(F=lambda: teacher(i, n, a.file, a.tag, a.exam, a.gen), rows=lambda: frows(n, a.file, a.tag, a.exam, a.gen), table=lambda: table(i, n, a.u, a.mix, a.only), J=lambda: J(a), alone=lambda: single(a), gen=lambda: gen(a), testgen=lambda: gen(a, ["2010_00"]), dry=lambda: dry(a), roll=lambda: single(a), jrows=lambda: jrows(a.mix, a.exam, a.gen, a.plants), same=lambda: same(a))[a.cmd]()
