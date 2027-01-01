"""Batch 27, for the rolling LP: mean wind and sun of the 256 trajectories (24 h, as rl1/design/export.py) and the actual weather of set B
python -m rl1.design.means --items A,B --out NAME  -> out/share/design27/d27_means_w3_{b100|b000}_{item}.npz, d27_weather_NAME.npz, sums_NAME.txt"""
import argparse, hashlib
import numpy as np, torch
from .. import params as P
from ..fuse import chosen
from .setb import SetB, label, real
O = P.ROOT / "out" / "share" / "design27"; O.mkdir(parents=True, exist_ok=True); f8 = lambda x: (x * 250).round().byte().cpu().numpy(); a = argparse.ArgumentParser(); a.add_argument("--items"); a.add_argument("--out"); a = a.parse_args(); it = a.items.split(","); L, wind, sun = [], [], []


def save(n, **o): np.savez_compressed(O / n, **o); L.append(f"{hashlib.sha256((O / n).read_bytes()).hexdigest()}  {n}"); print(L[-1], flush=True)


with torch.no_grad():
    for c in range(0, len(it), 5):
        W = SetB(2, it[c:c + 5]); dv = W.dv; T = torch.arange(8760, device=dv)
        for q in it[c:c + 5]:
            i = W.years.index(q); r = W.row[i]; m = [], []
            for t in T.split(64): v = chosen(W, torch.full((len(t),), i, device=dv), t, torch.zeros(len(t), dtype=torch.long, device=dv), 256); [z.append(v[j][..., :24].mean(1)) for j, z in enumerate(m)]
            x = not real(q); save(f"d27_means_{label(q)}.npz", mean_wind=f8(torch.cat(m[0])), mean_sun=f8(torch.cat(m[1])), issue_hour=np.arange(8760), lead_hours=np.arange(1, 25), scale=250, source_year=int(q[:4]), copy=int(q[5:]) if x else -1); wind.append(W.st.cf_wind[r, :8760].float().cpu().numpy()); sun.append(W.st.cf_pv[r, :8760].float().cpu().numpy())
        del W; torch.cuda.empty_cache()
    save(f"d27_weather_{a.out}.npz", wind=np.stack(wind), sun=np.stack(sun), items=np.array(it), source_year=np.array([int(q[:4]) for q in it]), copy=np.array([-1 if real(q) else int(q[5:]) for q in it])); (O / f"sums_{a.out}.txt").write_text("\n".join(L) + "\n"); print("MEANS DONE", a.out)
