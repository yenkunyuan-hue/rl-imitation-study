"""paired difference of the settled cost, any folds: python scripts/pairtab.py "NAME|DIR|ARM|NAME2" ... [folds=4]; every method against the last one; word calendar: folds of the same calendar year averaged first (1984, 1993, 2002 are in both folds: 7 different years, not 10)"""
import sys, torch
KS = next((a[6:].split(",") for a in sys.argv if a.startswith("folds=")), ["2", "4"]); M = [a.split("|") for a in sys.argv[1:] if "|" in a]
Z = {}
for n, l, a, x in M: q = [torch.load(f"out/{l}/held_{a}_{k}_r{x}.pt", map_location="cpu") for k in KS]; Z[n] = {v: torch.cat([o["res"][v].double() for o in q]) for v in ("settled", "short", "uns", "coldc")}, torch.cat([torch.tensor(o["years"]).repeat(5) + (0 if "calendar" in sys.argv else 10000) * i for i, o in enumerate(q)]), torch.cat([torch.tensor((0, 3, 9, 15, 24)).repeat_interleave(len(o["years"])) for o in q])
r = Z[M[-1][0]]
for n, (v, y, d) in Z.items(): 
    s = [];
    for ps in ((0, 3, 9, 15, 24), (0, 3, 24), (9, 15)): p = torch.isin(d, torch.tensor(ps)); g = torch.stack([(v["settled"] - r[0]["settled"])[p & (y == u)].mean() for u in torch.unique(y)]); s.append(f"{g.mean():+6.2f} +- {g.std() / len(g) ** .5:4.2f} ({int((g < 0).sum())}/{len(g)})")
    print(f"{n:26s} " + " ".join(f"{v[q].mean():8.2f}" for q in v) + " | all, plants 0 3 24, 9 15: " + " | ".join(s))
