"""Second part of the equal-footing check: the train-split runs that were never packed (their plant is one of the 6 held-out designs:
315 runs = real 2014, real 2015 and 313 synthetic trajectories). They were not read by any training, normalisation or selection code,
so their weather is unseen. Evaluation only.
View 1b (same 31 plants, start half full): real 2014 + 2015 | 40 unused synthetic trajectories | 40 synthetic trajectories used in training.
View 2b (own plant = unseen design, label start, with the LP label): the 315 unused runs | the 18 val runs of the 6 unseen designs.
usage: python -m rl1.fair2
"""
import numpy as np
import pandas as pd
import torch

from . import params as P
from . import data
from .store import Store
from .eval2 import AOUT
from .fair import virtual, table


def pack_unused():
    f = P.CACHE / "pack_unused.pt"
    if f.exists():
        return torch.load(f, weights_only=False)
    idx = pd.read_csv(P.DATA / "index.csv")
    idx = idx[(idx.split == "train") & idx.design_id.isin(P.HELD_OUT)].reset_index(drop=True)      # split == test is not touched
    assert not idx.source_year.isin([2024, 2025]).any()
    idx["part"] = "train"
    orig = data.index
    data.index = lambda: idx
    try:
        return data.pack(out=f)
    finally:
        data.index = orig


def main():
    dev = "cuda"
    pk, pu = data.load(), pack_unused()
    R, U = len(pk["n_hours"]), len(pu["n_hours"])
    print(f"unused train-split runs: {U} (real years {sorted(pu['source_year'][pu['is_real']].tolist())}, synthetic {int((~pu['is_real']).sum())}); designs {sorted(set(pu['design_id'].tolist()))}")
    mg = {k: (torch.cat([v, pu[k]]) if torch.is_tensor(v) and v.shape[:1] == (R,) else v) for k, v in pk.items()}
    mg["traj_id"] = list(pk["traj_id"]) + list(pu["traj_id"])
    assert len(set(pk["traj_id"]) & set(pu["traj_id"])) == 0, "an unused trajectory is also in the pack"
    prof = torch.load(P.ROOT / "out" / "eval_annual" / "_profile.pt")
    real, val, sy = mg["is_real"], mg["is_val"], mg["source_year"]
    unused = torch.arange(R + U) >= R
    g = torch.Generator().manual_seed(0)
    pick = lambda m, k: (lambda ix: ix[torch.randperm(len(ix), generator=g)[:k]])(torch.nonzero(m).flatten())
    w_real = torch.nonzero(unused & real).flatten()
    w_us = pick(unused & ~real, 40); w_ts = pick(~unused & ~real & ~val, 40)
    va = torch.nonzero(val).flatten(); drows = va[sy[va] == sy[va].min()]
    pk2, wi, di = virtual(mg, torch.cat([w_real, w_us, w_ts]), drows)
    nD = len(drows); grp = torch.arange(len(wi)) // nD
    held = torch.tensor(P.HELD_OUT); uns = (pk2["design_id"][:, None] == held[None]).any(1)
    a, b, c = grp < len(w_real), (grp >= len(w_real)) & (grp < len(w_real) + 40), grp >= len(w_real) + 40
    groups = {"real 2014 + 2015 (unseen) x 31 plants": a, "  of it the 25 seen plants": a & ~uns,
              "40 unused synthetic trajectories x 31 plants": b, "  of it the 25 seen plants ": b & ~uns, "  of it the 6 unseen plants": b & uns,
              "40 synthetic trajectories of training x 31": c, "  of it the 25 seen plants  ": c & ~uns, "  of it the 6 unseen plants ": c & uns}
    st2 = Store(dev, pk2)
    print("\n=== view 1b: same 31 plants, start half full (annual USD/t) ===")
    r1 = table(st2, torch.arange(len(wi), device=dev), groups, prof, dev, False)
    torch.save({k: {q: v for q, v in o.items() if torch.is_tensor(v)} for k, o in r1.items()} | {"_wi": wi, "_design": pk2["design_id"]}, AOUT / "fair_view1b.pt")
    del st2
    st = Store(dev, mg)
    vu = va[(mg["design_id"][va][:, None] == held[None]).any(1)]
    rows = torch.cat([torch.nonzero(unused).flatten(), vu]); ar = torch.arange(len(rows)); rl = real[rows]
    g2 = {"315 unused train-split runs (unseen plants)": ar < U, "  real 2014, 2015 (plant 25)": (ar < U) & rl, "  313 unused synthetic": (ar < U) & ~rl, "18 val runs of the 6 unseen plants": ar >= U}
    print("\n=== view 2b: own runs with unseen plants, start = label state, with the LP label (annual USD/t) ===")
    r2 = table(st, rows.to(dev), g2, prof, dev, True)
    torch.save({k: {q: v for q, v in o.items() if torch.is_tensor(v)} for k, o in r2.items()} | {"_rows": rows}, AOUT / "fair_view2b.pt")


if __name__ == "__main__":
    main()
