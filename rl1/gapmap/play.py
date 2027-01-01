"""Batch 23 plays on the withheld years, as rl1/fuse.py score (aim 8800 t, N4's price table, rule B1, start of the common test).
P15=p15wh3_b100 python -m rl1.gapmap.play --arm F|E|J --fold 2 --plants 0:5 [--pay] [--years 2018] [--T 720 --test]
--plants a:b = positions in plants.LIST; --pay: every plant twice, hydrogen at the end of the courses -2 and +2 USD/kg  -> out/gapmap/{level}_{arm}_{fold}_{a}_{b}{_pay}.pt (results and hourly records)"""
import argparse, os, time
import torch
from .. import fores, params as P
from . import plants as Q
import sys
if "--noext" not in sys.argv: Q.install()
from .. import fuse as F
from ..common import KEYS, PL, Own, start as start_state
from ..grid import Grid
from ..hist import OUT
from ..p15 import HELD15, PO, STOP, World
GM = P.ROOT / "out" / "gapmap"


def tables(k, rows, dv, wide=False):
    if wide: Z = [torch.load(f, map_location=dv) for f in sorted(GM.glob(f"tablew_{k}_*of*.pt"))]; T = {p: z["now"][i] for z in Z for i, p in enumerate(z["plants"])}; return torch.stack([T[p] for p in rows]), Z[0]["years"]          # Ew: the price of a tonne from its own plays, all sizes
    o = torch.load(OUT / f"twotables_c{k}N4_u{STOP[k]}.pt", map_location=dv); T = {p: o["now"][i] for i, p in enumerate(PL)}
    for f in sorted(GM.glob(f"table_{k}_*of*.pt")): z = torch.load(f, map_location=dv); assert torch.equal(z["years"], o["years"]); T.update({p: z["now"][i] for i, p in enumerate(z["plants"])})
    return torch.stack([T[p] for p in rows]), o["years"]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arm", required=True); ap.add_argument("--fold", type=int, required=True); ap.add_argument("--plants", default="0:30"); ap.add_argument("--pick", default=""); ap.add_argument("--noext", action="store_true", help="test: the 31 designs only"); ap.add_argument("--wide", action="store_true", help="Ew in the place of E, prices from its own plays"); ap.add_argument("--five", action="store_true", help="test: the five plants of the stored plays in one batch"); ap.add_argument("--pay", action="store_true"); ap.add_argument("--years", default=""); ap.add_argument("--T", type=int, default=8760); ap.add_argument("--test", action="store_true"); ap.add_argument("--part", type=int, default=25); ap.add_argument("--tag", default=""); a = ap.parse_args(); k = a.fold; u, v = [int(x) for x in a.plants.split(":")]
    pos = [int(x) for x in a.pick.split(",")] if a.pick else list(range(u, v)); rows = list(PL) if a.five else [Q.ROW[i] for i in pos]; a.wide and os.environ.__setitem__("ENET", f"c{k}Ew_u{STOP[k]}"); W = World(k, only=HELD15[k]); W.nets(); st, dv = W.st, W.dv; yn = [int(x) for x in a.years.split(",")] if a.years else list(HELD15[k]); assert set(yn) <= set(HELD15[k]); te = torch.tensor([W.years.index(y) for y in yn], device=dv); n = len(te); m = len(rows); g = 2 if a.pay else 1
    d = torch.tensor(rows, device=dv).repeat_interleave(n).repeat(g); y = te.repeat(m).repeat(g); r = W.row[y]; Grid.LOW = True; T = a.T; tic = time.time(); fores.FULLREC, fores.REC = True, None if a.arm == "F" else []
    if a.arm == "F":
        Z = []
        for i in torch.arange(len(d), device=dv).split(5): Z.append({z: q.cpu() for z, q in fores.foresight(W.G6, W.G.pl, d[i], st.cf_wind[r[i], :T], st.cf_pv[r[i], :T], start_state(W.G.pl.caps[d[i]])).items()}); torch.cuda.empty_cache(); print(f"   teacher fold {k}: {sum(len(q['made']) for q in Z)} of {len(d)}, {time.time() - tic:.0f} s", flush=True)
        o = {z: torch.cat([q[z] for q in Z]) for z in KEYS}
    else:
        F_, ys = tables(k, rows, dv, a.wide); from ..lists import check; check(k, yn, {("Ew" if a.wide else "E"): torch.load(OUT / (os.environ.get("ENET", f"c{k}E") + ".pt"), map_location="cpu")["years"].split(","), "tonne price": set(ys.tolist())}, strict=a.wide); own = Own(F_, ys, torch.arange(m, device=dv).repeat_interleave(n).repeat(g), st.source_year[r]); me = F.Roll(W, torch.load(F.FAM / f"fuse_{k}.pt")["r"]); me.pay = torch.tensor([-2., 2.], device=dv).repeat_interleave(n * m).repeat_interleave(17).view(-1, 1, 1, 1) if a.pay else 0.0
        if a.pay: assert len(d) <= a.part          # the price per row is only right when all rows are computed in one piece
        def pick(t, s):
            if t % 730 == 729: print(f"   {a.arm} {PO.name} fold {k} plants {rows} hour {t}, {time.time() - tic:.0f} s", flush=True)
            vt = P.C_SHORT * own(t // 24, (8800 - s["prod"]).float()); tt = torch.full((len(r),), t, device=dv); V = W.cbar(y, tt, d, vt) if a.arm == "E" else me.renew(y, tt, d, vt, part=a.part)[0]; return W.G.act(d, s, st.cf_wind[r, t], st.cf_pv[r, t], V[..., None], vt).double()
        o = {z: q.cpu() for z, q in fores.play(W.G.pl, d, st.cf_wind[r, :T], st.cf_pv[r, :T], start_state(W.G.pl.caps[d]), pick).items() if z in KEYS}
    x = torch.stack(fores.REC, 2) if fores.REC else None
    if a.test and T == 8760:
        h = torch.load(P.ROOT / "out" / dict(E="p15w2_b100", F="p15", J=PO.name)[a.arm] / f"held_{a.arm}_{k}_rlow.pt", map_location="cpu"); Yo = list(h["years"]); ix = [(i * n + j, list(PL).index(p) * len(Yo) + Yo.index(yy)) for i, p in enumerate(rows) if p in PL for j, yy in enumerate(yn)]; print(f"{a.arm} fold {k}, whole years against the stored play, {len(ix)} plant-years, largest difference:", {q: round(float((o[q][[i for i, _ in ix]].double() - h["res"][q][[j for _, j in ix]].double()).abs().max()), 5) for q in KEYS}, f"| {time.time() - tic:.0f} s"); return
    if a.test:
        from pathlib import Path
        h = torch.load(P.ROOT / "out" / ("p15w2_b100" if a.arm == "E" else PO.name) / f"hours_held_{a.arm}_{k}_rlow.pt", map_location="cpu"); Yo = list(h["years"]); ix = [(i * n + j, list(PL).index(p) * len(Yo) + Yo.index(yy)) for i, p in enumerate(rows) if p in PL for j, yy in enumerate(yn)]; e = (x[:, [i for i, _ in ix], :T] - h["x"][:, [j for _, j in ix], :T]).abs(); print("against the stored play, first", T, "h, largest difference (tank kg, methanol kg, unserved kWh, cold starts, battery, load, warm):", [round(float(q), 4) for q in e[:7].amax((1, 2))], "hours with another load", int((e[1] > .5).sum()), "of", e[1].numel(), "| methanol sum", float(x[1, [i for i, _ in ix]].sum()), float(h["x"][1, [j for _, j in ix], :T].sum())); print(f"{time.time() - tic:.0f} s"); return
    f = GM / f"{PO.name}_{a.arm}{'w' if a.wide else ''}_{k}_{a.tag or f'{u}_{v}'}{'_pay' if a.pay else ''}.pt"; torch.save(dict(res=o, x=x, pos=pos, rows=rows, years=yn, pay=[-2, 2] if a.pay else None, arm=a.arm, level=PO.name), f); print(f"SAVED {f.name}: settled by plant {[round(q, 1) for q in o['settled'].view(g, m, n).mean(2).flatten().tolist()]} | {time.time() - tic:.0f} s, peak {torch.cuda.max_memory_reserved() / 1e9:.1f} GB", flush=True)


if __name__ == "__main__": main()
