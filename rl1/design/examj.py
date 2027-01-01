"""Batch 27, set A: J 48 h / merged 16 on the 14 real exam years (b = 1), own frozen plant (157 = 301) and plant 0 (128), Ew and price table of the fold that saw none of them. Once.
P15=p15wh3_b100 ENET=c{k}Ew_u{STOP} python -m rl1.design.examj --fold K --years A,B --tag _a -> out/design/examJ_{fold}{tag}.pt"""
import argparse, os, time
import torch
from . import plants as Q
Q.install()
from .. import fores, fuse as F, params as P
from ..common import FOLD, KEYS, Own, start as start_state
from ..grid import Grid
from ..p15 import PO, STOP, World
from .play import tables


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--fold", type=int, required=True); ap.add_argument("--years", required=True); ap.add_argument("--tag", default=""); ap.add_argument("--plants", default="157,128"); ap.add_argument("--pre", default=""); a = ap.parse_args(); k = a.fold; tic = time.time(); f = Q.O / f"{a.pre}examJ_{k}{a.tag}.pt"; assert not f.exists(), "played once"; yn = [int(v) for v in a.years.split(",")]; assert set(yn) <= set(FOLD[k]) and PO.name == "p15wh3_b100" and os.environ["ENET"] == f"c{k}Ew_u{STOP[k]}"
    ps = [int(p) for p in a.plants.split(',')]; m = len(ps); W = World(k, only=yn); st, dv = W.st, W.dv; W.nets(); n = len(yn); y = torch.tensor([len(W.train) + list(FOLD[k]).index(v) for v in yn], device=dv).repeat(m); d = torch.tensor([Q.FIRST + p for p in ps], device=dv).repeat_interleave(n); r = W.row[y]; assert st.source_year[r].tolist() == yn * m and bool(st.is_real[r].all()); Grid.LOW = True; fores.FULLREC, fores.REC = True, []
    F_, ys = tables(k, ps, dv); assert not set(ys.tolist()) & set(FOLD[k]); own = Own(F_, ys, torch.arange(m, device=dv).repeat_interleave(n), st.source_year[r]); me = F.Roll(W, torch.load(F.FAM / f"fuse_{k}.pt")["r"], nc=1016); me.hours = 48
    def pick(t, s):
        if t % 730 == 729: print(f"   exam J fold {k} {a.tag} hour {t}, {time.time() - tic:.0f} s", flush=True)
        vt = P.C_SHORT * own(t // 24, (8800 - s["prod"]).float()); tt = torch.full((len(r),), t, device=dv); return W.G.act(d, s, st.cf_wind[r, t], st.cf_pv[r, t], me.renew(y, tt, d, vt, part=25)[0][..., None], vt).double()
    o = {z: q.cpu() for z, q in fores.play(W.G.pl, d, st.cf_wind[r, :8760], st.cf_pv[r, :8760], start_state(W.G.pl.caps[d]), pick).items() if z in KEYS}
    torch.save(dict(res=o, x=torch.stack(fores.REC, 2), plants=ps, caps=Q.table()[ps], years=yn, fold=k), f); print(f"SAVED {f.name} {time.time() - tic:.0f} s", flush=True)


if __name__ == "__main__": main()
