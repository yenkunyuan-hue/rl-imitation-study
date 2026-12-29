"""Batch 9: hourly U50M, V50M, SLP of NASA POWER (MERRA-2), centre cell of every 5 x 5 chunk in 60 W - 35 E, 35 - 72 N, and Kasso's own cell. Time chunks 0-4 only
(1980-12-31 .. 2020-12-30); chunk 5 holds 2024-2025 and is never requested. usage: python -m rl1.maps_get [--site]"""
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2] / "maps"; sys.path.insert(0, str(R / "py"))
import numcodecs

B = "https://nasa-power.s3.us-west-2.amazonaws.com/merra2/temporal/power_merra2_hourly_temporal_utc.zarr"
MD = json.loads((R / "zmetadata.json").read_text())["metadata"]; TC = 70128


def get(key):
    for a in range(6):
        try:
            with urllib.request.urlopen(f"{B}/{key}", timeout=120) as f: return f.read()
        except Exception as e:
            if a == 5: raise
            time.sleep(3 * (a + 1))


def arr(var, idx):
    z = MD[f"{var}/.zarray"]; x = numcodecs.get_codec(z["compressor"]).decode(get(f"{var}/{idx}"))
    for f in reversed(z["filters"] or []): x = numcodecs.get_codec(f).decode(np.frombuffer(x, dtype=f["astype"]) if not isinstance(x, np.ndarray) else x)
    return np.frombuffer(x, dtype=z["dtype"]) if not isinstance(x, np.ndarray) else x


def cube(var, t, i, j):
    assert t in range(5), "time chunk 5 is never read"
    return arr(var, f"{t}.{i}.{j}").reshape(TC, 5, 5)


def main():
    lat, lon = arr("lat", "0"), arr("lon", "0"); LI = [i for i in range(72) if 35 <= lat[5 * i + 2] <= 72]; LJ = [j for j in range(115) if -60 <= lon[5 * j + 2] <= 35]
    si, sj = int(abs(lat - 55.0).argmin()), int(abs(lon - 9.3).argmin()); print("cells", len(LI), "x", len(LJ), "| nearest cell to Kasso", lat[si], lon[sj], flush=True)
    np.savez(R / "grid.npz", lat=lat[[5 * i + 2 for i in LI]], lon=lon[[5 * j + 2 for j in LJ]], site=np.array([lat[si], lon[sj]]))
    for t in range(5):                                                  # Kasso's 5 x 5 chunk in full
        f = R / f"site_{t}.npz"
        if not f.exists(): np.savez(f, lat=lat[si // 5 * 5:si // 5 * 5 + 5], lon=lon[sj // 5 * 5:sj // 5 * 5 + 5], **{v: cube(v, t, si // 5, sj // 5) for v in ("U50M", "V50M", "SLP", "WS50M")})
    if "--site" in sys.argv: return
    tic = time.time(); n = 0
    for t in range(5):
        for v, off in (("U50M", 0.0), ("V50M", 0.0), ("SLP", 1000.0)):
            f = R / f"{v}_{t}.npy"
            if f.exists(): continue
            out = np.empty((TC, len(LI), len(LJ)), np.int16)
            def one(a):
                x = cube(v, t, LI[a[0]], LJ[a[1]])[:, 2, 2]; assert np.isfinite(x).all(), (v, t, a); out[:, a[0], a[1]] = np.round((x - off) * 100).clip(-32000, 32000)
            with ThreadPoolExecutor(16) as ex: list(ex.map(one, [(a, b) for a in range(len(LI)) for b in range(len(LJ))]))
            np.save(R / f"tmp_{v}_{t}.npy", out); (R / f"tmp_{v}_{t}.npy").rename(f); n += 1; print(v, t, f"{time.time() - tic:.0f} s, mean {out.mean() / 100 + off:.2f} sd {out.std() / 100:.2f}", flush=True)


if __name__ == "__main__":
    main()
