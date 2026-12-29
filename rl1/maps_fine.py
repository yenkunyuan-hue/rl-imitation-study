"""Batch 10, module v3: every cell (0.5 x 0.625 degrees, hourly) of U50M, V50M, SLP within about 800 km of Kasso, NASA POWER (MERRA-2). Time chunks 0-4 only (to 30 Dec 2020); chunk 5 is never requested (cube() refuses it).
-> maps/fine_{var}_{t}.npy int16 x 100 [70128, lat, lon], maps/fine_grid.npz. usage: python -m rl1.maps_fine"""
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .maps_get import R, TC, arr, cube

LAT, LON = (47.7, 62.3), (-3.3, 21.9)


def main():
    lat, lon = arr("lat", "0"), arr("lon", "0"); inside = lambda v, r: v.min() <= r[1] and v.max() >= r[0]; LI = [i for i in range(72) if inside(lat[5 * i:5 * i + 5], LAT)]; LJ = [j for j in range(115) if inside(lon[5 * j:5 * j + 5], LON)]
    g = np.load(R / "grid.npz"); la, lo = np.concatenate([lat[5 * i:5 * i + 5] for i in LI]), np.concatenate([lon[5 * j:5 * j + 5] for j in LJ]); np.savez(R / "fine_grid.npz", lat=la, lon=lo, site=g["site"]); print("cells", len(la), "x", len(lo), "chunks", len(LI) * len(LJ), "lat", la.min(), la.max(), "lon", lo.min(), lo.max(), flush=True); tic = time.time()
    for t in range(5):
        for v, off in (("U50M", 0.0), ("V50M", 0.0), ("SLP", 1000.0)):
            f = R / f"fine_{v}_{t}.npy"
            if f.exists(): continue
            out = np.empty((TC, len(la), len(lo)), np.int16)
            def one(a):
                x = cube(v, t, LI[a[0]], LJ[a[1]]); assert np.isfinite(x).all(), (v, t, a); out[:, 5 * a[0]:5 * a[0] + 5, 5 * a[1]:5 * a[1] + 5] = np.round((x - off) * 100).clip(-32000, 32000)
            with ThreadPoolExecutor(8) as ex: list(ex.map(one, [(a, b) for a in range(len(LI)) for b in range(len(LJ))]))
            np.save(R / f"tmp_fine_{v}_{t}.npy", out); (R / f"tmp_fine_{v}_{t}.npy").rename(f); print(v, t, f"{time.time() - tic:.0f} s, mean {out.mean() / 100 + off:.2f} sd {out.std() / 100:.2f}", flush=True)


if __name__ == "__main__":
    main()
