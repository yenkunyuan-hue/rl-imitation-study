"""Batch 24 plays, same rules as rl1/gapmap/play.py (rule B1, due 8760 t, aim 8800 t, start of the common test), on the selection years.
python -m rl1.design.play table --fold 2 --plants 0:32          Ew's price of a tonne for these plants, from its own plays on its training years -> out/design/tablew_{fold}_{a}_{b}.pt
P15=p15wh3_b100 python -m rl1.design.play F|E|J --fold 2 --plants 0:16 [--years 1989,1994,2000] -> out/design/{arm}_{fold}_{a}_{b}{_tag}.pt          plants = positions in plants.table()"""
import argparse, time
import torch
from . import plants as Q
Q.install()
from .. import common as C, fores, fuse as F, params as P
from ..common import KEYS, Own, series, start as start_state
from ..grid import Grid, Plants
from ..p15 import PO, STOP
from .world import Sel
from .years import HALF, SEL, SIX, check
D = P.ROOT / "out" / "design"
import os
NETV = os.environ.get("NETV", "Ew"); TB = "tablew" if NETV == "Ew" else f"tab{NETV}"          # batch 28: the value network that closes J, with its own price table


def tables(k, ps, dv):
    T, ys = {}, None
    for f in sorted(D.glob(f"{TB}_{k}_*.pt")): z = torch.load(f, map_location=dv); ys = z["years"]; T.update({p: z["now"][i] for i, p in enumerate(z["plants"])})
    return torch.stack([T[p] for p in ps]), ys


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("arm"); ap.add_argument("--fold", type=int, required=True); ap.add_argument("--plants", required=True); ap.add_argument("--years", default=""); ap.add_argument("--part", type=int, default=25); ap.add_argument("--split", type=int, default=6); ap.add_argument("--hours", type=int, default=24); ap.add_argument("--nc", type=int, default=17); ap.add_argument("--T", type=int, default=8760); ap.add_argument("--tag", default=""); a = ap.parse_args(); k = a.fold; pl = [int(x) for x in a.plants.split(",")] if "," in a.plants else None; u, v = [int(x) for x in a.plants.split(":")] if pl is None else (pl[0], pl[-1]); ps = list(range(u, v)) if "," not in a.plants else pl; rows = [Q.FIRST + p for p in ps]; tic = time.time(); name = f"{k}_{u}_{v}{a.tag}.pt"
    if a.arm == "table":
        from ..gapmap.wide import years; from ..store import Store
        st = Store("cuda"); G = Grid(Plants(Q.caps(st)), 48, joint=True); val, ck = C.netval(st, G, f"c{k}{NETV}_u{STOP[k]}", k); Y = years(k); assert sorted(int(y) for y in ck["years"].split(",")) == Y; pt = torch.tensor(rows, device=st.dev); tr = torch.cat([series(st, y) for y in Y]); ys = st.source_year[tr]
        full = C.grid_run(st, G, val, pt, tr, None, 512, a.T, "Ew, training years, price 5000")["F"].to(st.dev); z = C.grid_run(st, G, val, pt, tr, (full, ys), 512, a.T, "Ew, training years, table of full price"); torch.save(dict(now=z["F"].cpu(), settled=z["settled"].cpu(), plants=ps, rows=tr.cpu(), years=ys.cpu()), D / f"{TB}_{name}"); print("table saved", name, f"{time.time() - tic:.0f} s", flush=True); return
    yn = [int(y) for y in a.years.split(",")] if a.years else list(SIX[k]); assert set(yn) <= (set(SEL) if a.arm == "F" else set(HALF[k])); W = Sel(k, only=yn, courses=a.arm == "J"); st, dv = W.st, W.dv; n, m = len(yn), len(ps); y = torch.tensor([W.years.index(q) for q in yn], device=dv).repeat(m); d = torch.tensor(rows, device=dv).repeat_interleave(n); r = W.row[y]; Grid.LOW = True; T = a.T; fores.FULLREC, fores.REC = True, None if a.arm == "F" else []
    if a.arm == "F":
        Z = []
        for i in torch.arange(len(d), device=dv).split(a.split): Z.append({z: q.cpu() for z, q in fores.foresight(W.G6, W.G.pl, d[i], st.cf_wind[r[i], :T], st.cf_pv[r[i], :T], start_state(W.G.pl.caps[d[i]])).items()}); torch.cuda.empty_cache(); print(f"   teacher: {sum(len(q['made']) for q in Z)} of {len(d)}, {time.time() - tic:.0f} s", flush=True)
        o = {z: torch.cat([q[z] for q in Z]) for z in KEYS}
    else:
        W.nets(f"c{k}{NETV}_u{STOP[k]}"); F_, ys = tables(k, ps, dv); check(k, yn, {"tonne price": set(ys.tolist())}); own = Own(F_, ys, torch.arange(m, device=dv).repeat_interleave(n), st.source_year[r]); me = F.Roll(W, torch.load(F.FAM / f"fuse_{k}.pt")["r"], nc=a.nc) if a.arm == "J" else None; me and setattr(me, "hours", a.hours)
        def pick(t, s):
            if t % 730 == 729: print(f"   {a.arm} fold {k} plants {u}:{v} hour {t}, {time.time() - tic:.0f} s", flush=True)
            vt = P.C_SHORT * own(t // 24, (8800 - s["prod"]).float()); tt = torch.full((len(r),), t, device=dv); V = W.cbar(y, tt, d, vt) if a.arm == "E" else me.renew(y, tt, d, vt, part=a.part)[0]; return W.G.act(d, s, st.cf_wind[r, t], st.cf_pv[r, t], V[..., None], vt).double()
        o = {z: q.cpu() for z, q in fores.play(W.G.pl, d, st.cf_wind[r, :T], st.cf_pv[r, :T], start_state(W.G.pl.caps[d]), pick).items() if z in KEYS}
    f = D / (f"{a.arm}_{name}" if NETV == "Ew" else f"{a.arm}{NETV}_{name}"); torch.save(dict(res=o, x=torch.stack(fores.REC, 2) if fores.REC else None, plants=ps, caps=Q.table()[ps], years=yn, arm=a.arm, hours=a.hours, nc=a.nc), f); print(f"SAVED {f.name}: settled by plant {[round(q, 1) for q in o['settled'].view(m, n).mean(1).tolist()]} | {time.time() - tic:.0f} s, peak {torch.cuda.max_memory_reserved() / 1e9:.1f} GB", flush=True)


if __name__ == "__main__": main()
