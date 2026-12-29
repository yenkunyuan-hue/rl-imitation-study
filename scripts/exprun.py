"""batch 23 results for the LP side: python scripts/exprun.py b100 E 2  -> rows (csv) and hourly records (npz, one per fold and base plant) in out/share/gaprun, sha256 in sums_run.txt"""
import csv, glob, hashlib, json, os, sys
import numpy as np, torch
sys.path.insert(0, "rl1/gapmap"); O = "out/share/gaprun/"; os.makedirs(O, exist_ok=True); lv, arm, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
L = [r for r in csv.DictReader(open("out/share/gapmap/plants30.csv"))]; OUTSIDE = {3, 6, 7, 12, 14, 15, 16, 19, 21, 23, 24, 25, 26, 29}
S = {}
for f in glob.glob(f"out/gapmap/p15wh3_{lv}_{arm}_{k}_*.pt"):
    if "_pay" in f: continue
    o = torch.load(f, map_location="cpu"); n = len(o["years"]); assert o["arm"] == arm and o["level"] == "p15wh3_" + lv
    for i, p in enumerate(o["pos"]):
        for j, y in enumerate(o["years"]): assert (p, y) not in S; S[p, y] = ({q: float(v[i * n + j]) for q, v in o["res"].items()}, None if o["x"] is None else o["x"][:, i * n + j].float().numpy())
pos = sorted({p for p, _ in S}); ys = sorted({y for _, y in S}); assert len(pos) == 30 and len(S) == 150, (pos, ys)
def note(f): s = f"{os.path.basename(f)} {os.path.getsize(f)} {hashlib.sha256(open(f, 'rb').read()).hexdigest()}"; print(s); open(O + "sums_run.txt", "a").write(s + "\n")
f = f"{O}rows_{arm}_{lv}_fold{k}.csv"; K = list(S[0, ys[0]][0])
with open(f, "w", newline="") as h:
    w = csv.writer(h); w.writerow(["method", "level", "fold", "number", "name", "base", "outside_training_range", "year"] + K)
    for p in pos:
        for y in ys: assert int(L[p]["number"]) == p; w.writerow([arm, lv, k, p, L[p]["name"], L[p]["base"], int(p in OUTSIDE), y] + [repr(S[p, y][0][q]) for q in K])
note(f)
if S[0, ys[0]][1] is not None:
    for b in (0, 3, 9):
        q = [p for p in pos if int(L[p]["base"]) == b]; x = np.stack([np.stack([S[p, y][1] for y in ys]) for p in q]); f = f"{O}hours_{arm}_{lv}_fold{k}_base{b}.npz"
        np.savez_compressed(f, tank_kg=x[:, :, 0], methanol_kg=x[:, :, 1], unserved_kWh=x[:, :, 2], cold_start=x[:, :, 3], battery=x[:, :, 4], load=x[:, :, 5], warm=x[:, :, 6], number=np.array(q), year=np.array(ys), axes=np.array(["number", "year", "hour"])); note(f)
if arm == "E" and lv == "b100":
    f = f"{O}outside14.csv"; open(f, "w").write("number,name,outside_training_range\n" + "".join(f"{i},{L[i]['name']},{int(i in OUTSIDE)}\n" for i in range(30)))
    if k == 2: note(f)
    f = f"{O}calm_windows_fold{k}.json"; json.dump([w for w in json.load(open(f"out/calm/windows_{k}.json")) if w["plant"] in (0, 3, 9) and w["year"] in ys], open(f, "w")); note(f)
