"""Batch 12, head A: hourly sun of Kasso before 2005, as pv capacity factor 0.86 GHI / 1000. NASA POWER archive: CERES hourly time chunk 0 (2001-01 .. 2011-12, only 2001-2004 is used, 2005 only compared with our own series)
and SRB daily time chunks 0, 1 (1984-2015, only 1984-2004 is used). No chunk with 2024-2025 is requested. 1984-2000: daily sum of SRB, with the archive's own correction to CERES, spread over the day like the clear sky of the same day of the year.
usage: python -m rl1.sun_get -> ../maps/sun.npz: cf from 1980-12-31T00 on, hourly, nan before 1984 and from 2005 on"""
import json
import sys

import numpy as np

from .maps_get import R, get
import numcodecs

A = "https://nasa-power.s3.us-west-2.amazonaws.com/"


def cut(kind, var, t, la, lo):
    m = json.loads((R / f"zmeta_{'syn1deg' if kind == 'c' else 'srb'}.json").read_text())["metadata"][f"{var}/.zarray"]; ch = m["chunks"]; p = {"c": "syn1deg/temporal/power_syn1deg_hourly_temporal_utc.zarr", "s": "srb/temporal/power_srb_daily_temporal_utc.zarr"}[kind]
    assert (kind, t) in (("c", 0), ("s", 0), ("s", 1)), "chunk not allowed"; from . import maps_get as G; G.B = A + p; x = numcodecs.get_codec(m["compressor"]).decode(get(f"{var}/{t}.{la // ch[1]}.{lo // ch[2]}"))
    for f in reversed(m["filters"] or []): x = numcodecs.get_codec(f).decode(np.frombuffer(x, dtype=f["astype"]))
    return np.asarray(x).reshape(ch)[:, la % ch[1], lo % ch[2]].astype("f8")


def main():
    lo = 189; H = lambda s, b: int((np.datetime64(s) - np.datetime64(b)) / np.timedelta64(1, "h")); own = np.load(R / "own_sun_2005.npy") if (R / "own_sun_2005.npy").exists() else None; a = H("2001-01-01", "2000-12-31"); z = H("2005-01-01", "2000-12-31"); best = None
    for la in (144, 145):
        c = np.nan_to_num(cut("c", "ALLSKY_SFC_SW_DWN", 0, la, lo)); d = 9.0 if own is None else np.abs((0.86 * c[z:z + 8760] / 1000).clip(0, 1) - own[:8760]).mean(); print("lat", -89.5 + la, "mean cf 2001-2004", 0.86 * c[a:z].mean() / 1000, "mean distance to our own series in 2005", d)
        if best is None or d < best[0]: best = (d, la, c)
    d, la, c = best; clr = np.nan_to_num(cut("c", "CLRSKY_SFC_SW_DWN", 0, la, lo))[a:z]; s = np.concatenate([cut("s", "ALLSKY_SFC_SW_DWN", t, la, lo) for t in (0, 1)]); day0 = np.datetime64("1984-01-01"); n = int((np.datetime64("2005-01-01") - day0) / np.timedelta64(1, "D")); s = s[:n]; days = day0 + np.arange(n); doy = (days - days.astype("datetime64[Y]").astype("datetime64[D]")).astype(int); mon = days.astype("datetime64[M]").astype(int) % 12
    cd = (np.datetime64("2001-01-01") + np.arange((z - a) // 24)); cdoy = (cd - cd.astype("datetime64[Y]").astype("datetime64[D]")).astype(int); C = c[a:z].reshape(-1, 24); K = clr.reshape(-1, 24); print("missing days in SRB", int(np.isnan(s).sum()), "missing hours CERES", int((c[a:z] < 0).sum()))
    shape = np.stack([K[np.minimum(abs(cdoy - q), 366 - abs(cdoy - q)) <= 7].mean(0) for q in range(366)]); shape /= shape.mean(1, keepdims=True); i = int((np.datetime64("2001-01-01") - day0) / np.timedelta64(1, "D")); g0 = np.array([np.nanmean(s[:i][mon[:i] == m]) for m in range(12)]); cm = np.array([C.mean(1)[mon[i:] == m].mean() for m in range(12)]); fix = s; print("SRB is empty from 2001 on and already carries the archive's own correction to CERES (metadata), so no factor. Mean by month, SRB 1984-2000 / CERES 2001-2004:", (g0 / cm).round(3), "year", (g0.mean() / cm.mean()).round(3), "missing days before 2001", int(np.isnan(s[:i]).sum()))
    b = "1980-12-31"; o = np.full(H("2021-01-01", b), np.nan, "f4"); g = (0.86 * fix[:i, None] * shape[doy[:i]] / 1000).clip(0, 1).ravel(); h = H("1984-01-01", b); o[h:h + len(g)] = g; h = H("2001-01-01", b); o[h:h + z - a] = (0.86 * c[a:z] / 1000).clip(0, 1); np.savez_compressed(R / "sun.npz", cf=o); print("mean cf 1984-2000", np.nanmean(g).round(4), "2001-2004", np.nanmean(o[h:h + z - a]).round(4), "written")


if __name__ == "__main__":
    main()
