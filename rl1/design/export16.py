"""The 16 kept trajectories of J 48 h / merged 16 for the LP side (batch 24, 27): the 256 of every hour reduced by rl1/reduce.py exactly as J plays them, first 48 h, own weights. The choice does not depend on the plant, so the plant axis has length 1.
P15=p15wh3_b100 python -m rl1.design.export16 -> out/share/c16/courses16_w3_b100_{year}.npz, selection years"""
import hashlib, os
import numpy as np, torch
from .. import params as P
from ..fuse import chosen
from ..p15 import PO
from .world import Sel
from .years import SEL
O = P.ROOT / "out" / "share" / "c16"; f8 = lambda x: (x * 250).round().byte().cpu().numpy()


def one(W, y, name):
    T = torch.arange(8760, device=W.dv); o = [[], [], []]
    for t in T.split(96):
        v = chosen(W, torch.full_like(t, y), t, torch.zeros_like(t), 1016); [z.append(x[..., :48] if i < 2 else x.float()) for i, (z, x) in enumerate(zip(o, v))]
    w, s, wt = [torch.cat(z)[:, None] for z in o]; assert w.shape == (8760, 1, 16, 48) and (wt.sum(-1) - 1).abs().max() < 1e-5 and wt.min() >= 1 / 256 - 1e-6; f = O / name; g = O / (name + ".part.npz")
    np.savez_compressed(g, wind=f8(w), sun=f8(s), weight=wt.cpu().numpy(), issue_hour=T.cpu().numpy(), lead_hours=np.arange(1, 49), plants=np.array([0]), all_plants=True, scale=250, axes=np.array(["issue", "plant", "course", "lead"])); os.rename(g, f); x = f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}"; print(x, f.stat().st_size, "largest weight", round(wt.amax(-1).mean().item(), 3), flush=True); return x


if __name__ == "__main__":
    with torch.no_grad():
        ys = [y for y in SEL if y != 1981]; W = Sel(2, only=ys); assert PO.name == "p15wh3_b100"; r = [one(W, W.years.index(y), f"courses16_w3_b100_{y}.npz") for y in ys]; (O / "sums16_b100_selection.txt").write_text("\n".join(r) + "\n"); print("ALL WRITTEN", len(r))
