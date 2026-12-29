"""exam, four levels: J, S1-min, E, teacher on the 70 left-out plant-years, paired per year. python scripts/four.py"""
import csv, glob
import numpy as np
A = {}
for l in ("b100", "m06", "m12", "b000"):
    for r in csv.DictReader(open(f"out/share/rows70_w3exam_{l}.csv")): A.setdefault((l, "N4" if r["method"].startswith("N4") else r["method"].split("_")[0]), {})[int(r["year"]), int(r["plant"])] = [float(r[q]) for q in ("settled_usd_t", "shortage_usd_t", "unserved_usd_t", "coldstart_usd_t")]
print({k: len(v) for k, v in A.items()}); K = sorted(next(iter(A.values())))
def d(a, b, ps=(0, 3, 9, 15, 24)): Y = sorted({y for y, _ in K}); g = np.array([np.mean([a[y, p][0] - b[y, p][0] for p in ps]) for y in Y]); return f"{g.mean():+7.2f} +- {g.std(ddof=1) / len(g) ** .5:4.2f} ({(g < 0).sum():2d}/{len(g)})"
L = ("b100", "m06", "m12", "b000")
for r in csv.DictReader(open("out/share/rows70_w3exam_b100.csv")):
    if r["method"] == "E": [A.setdefault((l, "E"), {}).__setitem__((int(r["year"]), int(r["plant"])), [float(r[q]) for q in ("settled_usd_t", "shortage_usd_t", "unserved_usd_t", "coldstart_usd_t")]) for l in ("m06", "m12")]
for r in csv.DictReader(open("out/share/rows70_teacher_v2exam.csv")):
    if r["method"] == "foresight_ruleB1": [A.setdefault((l, "teacher"), {}).__setitem__((int(r["year"]), int(r["plant"])), [float(r[q]) for q in ("settled_usd_t", "shortage_usd_t", "unserved_usd_t", "coldstart_usd_t")]) for l in L]
for (l, m), v in A.items(): print(f"{l:5s} {m:12s}", " ".join(f"{np.mean([v[k][i] for k in K]):8.2f}" for i in range(4)))
M = sorted({m for _, m in A})
for m in M:
    for a, b in zip(L[1:], L[:-1]):
        if (a, m) in A and (b, m) in A: print(f"{m}: {a} minus {b}", d(A[a, m], A[b, m]), "| 0 3 24", d(A[a, m], A[b, m], (0, 3, 24)), "| 9 15", d(A[a, m], A[b, m], (9, 15)))
for l in L:
    for i, m in enumerate(M):
        for n in M[i + 1:]:
            if (l, m) in A and (l, n) in A: print(f"{l}: {m} minus {n}", d(A[l, m], A[l, n]))
