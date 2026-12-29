"""Read-only check of what is really loaded (pack.pt, Store pools, exported prediction files)."""
import re, glob
import numpy as np, pandas as pd, torch
from . import params as P
from .data import load, index
from .store import Store
from .policy import pools
raw = pd.read_csv(P.DATA / "index.csv")
print("index.csv rows by split/type:", raw.groupby(["split", "type"]).size().to_dict())
print("index.csv source years: test", sorted(raw[raw.split == "test"].source_year.unique()), "| val", sorted(raw[raw.split == "val"].source_year.unique()),
      "| train real", sorted(raw[(raw.split == "train") & (raw.type == "real")].source_year.unique()),
      "| train synthetic min..max", raw[(raw.split == "train") & (raw.type == "synthetic")].source_year.min(), raw[(raw.split == "train") & (raw.type == "synthetic")].source_year.max())
pk = load()
sy, real, val, des = pk["source_year"].numpy(), pk["is_real"].numpy(), pk["is_val"].numpy(), pk["design_id"].numpy()
print("pack.pt runs", len(sy), "| traj ids containing 2024/2025 as real:", [t for t in pk["traj_id"] if t in ("real_2024", "real_2025")])
print("pack.pt real years with is_val:", sorted(set(sy[val & real])), "| any synthetic in val:", bool((val & ~real).any()))
print("pack.pt train real years:", sorted(set(sy[~val & real])), "| train synthetic source years:", sorted(set(sy[~val & ~real])))
print("pack.pt train designs:", sorted(set(des[~val])), "| held-out in train:", sorted(set(des[~val]) & set(P.HELD_OUT)), "| val designs:", len(set(des[val])))
print("pack.pt max source year real", sy[real].max(), "synthetic", sy[~real].max())
st = Store("cpu", pk)
tr, vs, vu = pools(st)
f = lambda r: (sorted(set(sy[r.numpy()][real[r.numpy()]])), int((~real[r.numpy()]).sum()), sorted(set(des[r.numpy()])))
for n, r in (("policy train pool", tr), ("policy val seen", vs), ("policy val unseen", vu)):
    a = f(r); print(f"{n}: runs {len(r)} | real years {a[0]} | synthetic runs {a[1]} | designs {a[2]}")
wtr, wva = torch.nonzero(~st.w_val).flatten(), torch.nonzero(st.w_val).flatten()
rt, rv = st.w_run[wtr].numpy(), st.w_run[wva].numpy()
print("forecaster train weather:", len(wtr), "years | real", sorted(set(sy[rt][real[rt]])), "| synthetic", int((~real[rt]).sum()), "source years", sorted(set(sy[rt][~real[rt]])))
print("forecaster val weather:", [pk["traj_id"][i] for i in rv])
print("train weather years not used because their run has a held-out design:", int(((raw.split == "train") & raw.design_id.isin(P.HELD_OUT)).sum()))
traj = np.array(pk["traj_id"])
for H in (24, 48):
    ids = []
    for fn in sorted(glob.glob(str(P.ROOT / "out" / "forecast" / f"wids_A{H}_s*of*.npy"))):
        if re.search(rf"wids_A{H}_s\d+of\d+\.npy$", fn): ids += np.load(fn).tolist()
    r = st.w_run[torch.tensor(ids, dtype=torch.long)].numpy() if ids else np.array([], int)
    print(f"exported A{H}: weather years {len(ids)} of {st.W} | real years {sorted(set(sy[r][real[r]]))} | val among them {int(val[r].sum())} | test names {[t for t in traj[r] if '2024' in t and t.startswith('real') or '2025' in t and t.startswith('real')]}")
# windows: indices are taken modulo the run's own length, on the run's own row
rows = torch.tensor([0, 5, len(sy) - 1]); t = torch.tensor([0, 3, 8759])
idx = (t[:, None] + torch.arange(-47, 49)[None]) % st.n[rows][:, None]
print("window hour indices stay inside the run: min", int(idx.min()), "max", int(idx.max()), "run lengths", st.n[rows].tolist())
