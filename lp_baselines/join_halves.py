"""Join the two half-year course files into one per year. usage: join_halves.py TAG OUTFOLDER [INFOLDER]
reads INFOLDER/courses17_TAG_YEAR_h1.npz and _h2.npz, writes OUTFOLDER/courses17_TAG_YEAR.npz; values are not changed."""
import sys, os, zipfile, numpy as np
T, out = sys.argv[1:3]; D = sys.argv[3] if len(sys.argv) > 3 else "data/lp"; os.makedirs(out, exist_ok=True)
for y in [*range(2005, 2014), *range(2016, 2021)]:
    p = [f"{D}/courses17_{T}_{y}_h{k}.npz" for k in (1, 2)]
    if not all(map(os.path.exists, p)): print("missing", y); continue
    if os.path.exists(f"{out}/courses17_{T}_{y}.npz"): continue
    if not all(map(zipfile.is_zipfile, p)): print("damaged", y); continue
    a, b = [dict(np.load(q)) for q in p]; n, m = len(a["issue_hour"]), len(b["issue_hour"]); assert a.keys() == b.keys(), (y, a.keys() ^ b.keys())
    z = {k: np.concatenate([a[k], b[k]]) if a[k].ndim and len(a[k]) == n and len(b[k]) == m else a[k] for k in a}
    for k in a: assert len(np.atleast_1d(z[k])) == n + m or np.array_equal(a[k], b[k]), (y, k)
    ih = z["issue_hour"]; assert (np.diff(ih) > 0).all(), y
    np.savez(f"{out}/courses17_{T}_{y}.npz", **z); print(y, len(ih), ih[0], ih[-1], "steps", np.unique(np.diff(ih)), {k: v.shape for k, v in z.items()} if y == 2005 else "", flush=True)
