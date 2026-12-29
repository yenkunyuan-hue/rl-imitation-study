"""Forecast files for the rolling LP from the mean of the clean courses: one source for every method, nothing changed afterwards.
usage: clean_mean.py OUTFOLDER FOLDER TAG   reads courses17_TAG_YEAR.npz; mean_wind / mean_sun [issues, 72] (mean of all 256) if the file has them, else the weighted mean of the 17.
Written under the names M / sunM [8760, 34]: column 0 = the present hour (measured), 1-23 hourly, 24-27 6-h and 28-29 12-h means to hour 72, 30-33 not used (nan)."""
import sys, os, glob, numpy as np
out, D, T = sys.argv[1:4]; os.makedirs(out, exist_ok=True); E = [24, 30, 36, 42, 48, 60, 72]
for y in [*range(2005, 2014), *range(2016, 2021)]:
    o = np.load(f"work/rl2/f{y}.npz"); z = np.load(f"{D}/courses17_{T}_{y}.npz"); ih = z["issue_hour"]; pos = np.maximum(np.searchsorted(ih, np.arange(8760), "right") - 1, 0); lead = np.arange(8760) - ih[pos]; R = {}
    for a, b in (("wind", "w"), ("sun", "p")):
        if "mean_" + a in z: m = z["mean_" + a].astype(float); m = m[:, 0] if m.ndim == 3 else m; m = m / 250 if z["mean_" + a].dtype == np.uint8 else m
        else: q = z["weight"].astype(float); q = np.repeat(q[None], len(ih), 0) if q.ndim == 1 else q[:, 0]; m = (z[a][:, 0] / 250. * q[:, :, None]).sum(1) / q.sum(1)[:, None]
        n = m.shape[1]; X = np.full((8760, 34), np.nan, "f4"); X[:, 0] = o[b]; r = np.arange(8760)
        for h in range(1, 24): X[:, h] = m[pos, np.clip(h + lead - 1, 0, n - 1)]
        for k, (s, e) in enumerate(zip(E[:-1], E[1:])): c = np.clip(np.arange(s, e)[None] + lead[:, None], 0, n - 1); X[:, 24 + k] = m[pos[:, None], c].mean(1) if n >= 72 else np.nan
        R["M" if a == "wind" else "sunM"] = X
    np.savez(f"{out}/f{y}.npz", w=o["w"], p=o["p"], **R)
print("written", out)
