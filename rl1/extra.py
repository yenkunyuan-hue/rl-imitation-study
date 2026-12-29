"""Reporting-only columns for every structure (never used to choose a checkpoint, multiplier or setting):
  U: the 315 train-split runs that no training read (unseen weather, unseen plants, own plant, label start) -> cost and gap to the LP label
  Y: real 2014 + 2015 x 31 plants (virtual runs, start half full)
Annual settlement, unserved 2000, shortage 5000; month target by seasonal shares (x1.0) and x1.1.
usage: python -m rl1.extra --policies a,b,c
"""
import argparse

import torch

from . import params as P
from . import data
from .store import Store
from .closed import make_actor, LabelActor
from .eval2 import run, AOUT
from .fair import virtual
from .fair2 import pack_unused


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--policies", required=True); ap.add_argument("--mults", default="1.0,1.1"); a = ap.parse_args()
    dev = "cuda"
    pk, pu = data.load(), pack_unused()
    R, U = len(pk["n_hours"]), len(pu["n_hours"])
    mg = {k: (torch.cat([v, pu[k]]) if torch.is_tensor(v) and v.shape[:1] == (R,) else v) for k, v in pk.items()}
    mg["traj_id"] = list(pk["traj_id"]) + list(pu["traj_id"])
    prof = torch.load(P.ROOT / "out" / "eval_annual" / "_profile.pt"); share, rlo, rhi = prof["share"].to(dev), prof["rlo"], prof["rhi"]
    va = torch.nonzero(mg["is_val"]).flatten(); sy = mg["source_year"]; drows = va[sy[va] == sy[va].min()]
    urows = torch.arange(R, R + U)
    pk2, wi, di = virtual(mg, urows[mg["is_real"][urows]], drows)
    stU, stY = Store(dev, mg), Store(dev, pk2)
    rU, rY = urows.to(dev), torch.arange(len(wi), device=dev)
    fl = AOUT / "extra_label.pt"
    lab = torch.load(fl, weights_only=False) if fl.exists() else run(stU, LabelActor(stU), rU, share, rlo, rhi)
    if not fl.exists(): torch.save(lab, fl)
    lc = lab["cost_usd_t"].double()
    print(f"LP label replay on the {U} unused runs: {lc.mean():.1f} USD/t")
    print("policy | month target | U: cost | gap to LP | shortage | unserved | cold | empty h || Y (real 2014, 2015 x 31 plants): cost | shortage | unserved | cold | empty h")
    for what in a.policies.split(","):
        if not (P.ROOT / "out" / "policy" / f"{what}.pt").exists():
            continue
        actU = actY = None
        for mult in [float(x) for x in a.mults.split(",")]:
            f = AOUT / f"extra_{what}__x{mult:g}.pt"
            if f.exists():
                o = torch.load(f, weights_only=False)
            else:
                if actU is None:
                    actU, _ = make_actor(stU, what, "none", dev); actY, _ = make_actor(stY, what, "none", dev)
                o = dict(U=run(stU, actU, rU, share, rlo, rhi, mult), Y=run(stY, actY, rY, share, rlo, rhi, mult)); torch.save(o, f)
            u, y = o["U"], o["Y"]
            m = lambda d, k: d[k].double().mean().item()
            print(f"{what:30s} | x{mult:g} | {m(u, 'cost_usd_t'):6.1f} | {(u['cost_usd_t'].double() - lc).mean():+6.1f} | {m(u, 'short_t'):6.1f} | {m(u, 'uns_mwh'):6.1f} | {m(u, 'cold'):6.1f} | {m(u, 'empty_h'):6.1f} || "
                  f"{m(y, 'cost_usd_t'):6.1f} | {m(y, 'short_t'):6.1f} | {m(y, 'uns_mwh'):6.1f} | {m(y, 'cold'):6.1f} | {m(y, 'empty_h'):6.1f}", flush=True)


if __name__ == "__main__":
    main()
