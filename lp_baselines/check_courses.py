"""Wind error and spread of a set of courses before any LP run. usage: check_courses.py FOLDER TAG [YEARS]"""
import sys, os, numpy as np
D, T = sys.argv[1:3]; Y = [y for y in range(2005, 2021) if os.path.exists(f"{D}/courses17_{T}_{y}.npz")]; L = [1, 2, 3, 6, 12, 24]; R = {k: [] for k in ("no change", "error", "spread", "24 h mean")}
for y in Y:
    w = np.load(f"work/rl2/f{y}.npz")["w"]; z = np.load(f"{D}/courses17_{T}_{y}.npz"); ih = z["issue_hour"]; u = np.arange(20, 2880); q = z["weight"]; q = (q / q.sum())[None, None] if q.ndim == 1 else q[u]; W = z["wind"][u][..., :24] / 250.; X = np.stack([w[(ih[u] + l) % 8760] for l in range(1, 25)], 1)
    m = (W * q[..., None]).sum(2); s = ((W - m[:, :, None]) ** 2 * q[..., None]).sum(2); r = lambda e: [round(float(v), 3) for v in e]
    R["no change"].append([((w[ih[u]] - X[:, l - 1]) ** 2).mean() ** .5 for l in L]); R["error"].append([((m[..., l - 1] - X[:, None, l - 1]) ** 2).mean() ** .5 for l in L]); R["spread"].append([s[..., l - 1].mean() ** .5 for l in L]); R["24 h mean"].append([((m.mean(2) - X.mean(1)[:, None]) ** 2).mean() ** .5])
print(T, len(Y), "years, leads", L)
for k, v in R.items(): print(f"{k:10s}", np.mean(v, 0).round(3))
