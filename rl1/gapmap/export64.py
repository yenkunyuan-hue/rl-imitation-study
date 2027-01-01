"""64 courses (65 with the worst one, own weights) of the exam years for the LP side, first 48 h (as J 48 h plays them). P15=p15wh3_b100 python -m rl1.gapmap.export64 --fold 1 -> out/share/c64/courses64_w3_{level}_{year}_p{1-6}.npz"""
import argparse, hashlib, os
import numpy as np, torch
from .. import params as P
from ..common import FOLD, PL
from ..fuse import chosen
from ..p15 import PO, World
if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--fold", type=int, required=True); a = a.parse_args(); O = P.ROOT / "out" / "share" / "c64"; O.mkdir(exist_ok=True); L = PO.name.split("_")[1]
    with torch.no_grad():
        W = World(a.fold, only=FOLD[a.fold]); dv = W.dv; pt = torch.tensor(PL, device=dv); f8 = lambda x: (x * 250).round().byte().cpu().numpy(); q = 8760 // 6
        for yy in FOLD[a.fold]:
            for b in range(6):
                T = torch.arange(b * q, (b + 1) * q, device=dv); o = [[], [], []]
                for t in T.split(24): n = len(t); y = torch.full((n * 5,), W.years.index(yy), device=dv); v = chosen(W, y, t.repeat_interleave(5), pt.repeat(n), 64); [z.append((x[..., :48] if i < 2 else x).reshape((n, 5) + (x[..., :48] if i < 2 else x).shape[1:])) for i, (z, x) in enumerate(zip(o, v))]
                w, s, wt = [torch.cat(z) for z in o]; f = O / f"courses64_w3_{L}_{yy}_p{b + 1}.npz"; g = O / (f.name + ".part.npz"); np.savez_compressed(g, wind=f8(w), sun=f8(s), weight=wt.float().cpu().numpy(), issue_hour=T.cpu().numpy(), lead_hours=np.arange(1, 49), plants=np.array(PL), scale=250, axes=np.array(["issue", "plant", "course", "lead"])); os.rename(g, f); x = f"{f.name} {f.stat().st_size} {hashlib.sha256(f.read_bytes()).hexdigest()}"; print(x, tuple(w.shape), "sum of weights", float(wt.sum(-1).min()), float(wt.sum(-1).max()), flush=True); open(O / f"sums64_{L}_fold{a.fold}.txt", "a").write(x + "\n")
