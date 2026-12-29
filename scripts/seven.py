"""withheld years: old error over ten fold-years, new over the seven different calendar years (folds of the same year averaged first). python scripts/seven.py"""
import torch
PL = torch.tensor((0, 3, 9, 15, 24)); O = "out/"
def held(l, a, x):
    v, y, d, f = [], [], [], []
    for k in (2, 4): o = torch.load(f"{O}{l}/held_{a}_{k}_r{x}.pt", map_location="cpu"); n = len(o["years"]); v.append(o["res"]["settled"].double()); y.append(torch.tensor(list(o["years"])).repeat(5)); d.append(PL.repeat_interleave(n)); f.append(torch.full((5 * n,), k))
    return torch.cat(v), torch.cat(y), torch.cat(d), torch.cat(f)
def st(D, g): z = torch.stack([D[g == u].mean() for u in torch.unique(g)]); return z.mean().item(), (z.std() / len(z) ** .5).item(), int((z < 0).sum()), len(z)
def row(n, a, b):
    assert all((p == q).all() for p, q in zip(a[1:], b[1:])); D, y, d, f = a[0] - b[0], *a[1:]; o, w = st(D, y + 10000 * f), st(D, y); s = lambda p: "%+.2f +- %.2f" % st(D[torch.isin(d, torch.tensor(p))], y[torch.isin(d, torch.tensor(p))])[:2]; print(f"| {n} | {o[0]:+.2f} +- {o[1]:.2f} ({o[2]}/{o[3]}) | {w[0]:+.2f} +- {w[1]:.2f} | {w[2]}/{w[3]} | {s((0, 3, 24))} | {s((9, 15))} |")
B, Z = "p15wh3_b100", "p15wh3_b000"; J = {l: held(l, "J", "low") for l in (B, Z)}; print("| comparison | ten fold-years (better) | seven years | better | plants 0 3 24 | plants 9 15 |\n|---|---|---|---|---|---|")
for l, t in ((B, "b=1"), (Z, "b=0")):
    for n, a, x in (("arm A net", "J", "gameA"), ("arm A bands", "J", "bandsA"), ("arm C", "S", "payC"), ("J 64", "J", "c64")) + ((("J 48 h", "J", "h48"), ("arm B", "J", "fateB")) if l == B else ()): row(f"{n} - J, {t}", held(l, a, x), J[l])
    if l == B: row("arm B - J 48 h, b=1", held(l, "J", "fateB"), held(l, "J", "h48"))
    row(f"arm A net - bands, {t}", held(l, "J", "gameA"), held(l, "J", "bandsA")); row(f"J - S1-min, {t}", J[l], held(l, "S", "low")); row(f"J - E, {t}", J[l], held("p15w2_b100", "E", "low")); row(f"J - teacher, {t}", J[l], held("p15", "F", "low"))
R = lambda f: (lambda o: (o["settled"].double(), o["year"].long(), o["plant"].long(), o["fold"].long()))(torch.load(f"{O}realplant/{f}.pt"))
for l in ("middle", "low", "high"):
    b = R(f"{l}_1234_B")
    for n, w in (("G0 = R0 - B", "R0"), ("Ha = R1a - B", "R1a"), ("Hb = R1b - B", "R1b")): row(f"batch 21 {l}, {n}", R(f"{l}_1234_{w}"), b)
row("batch 21 middle, R0 - tied n", R("middle_1234_R0"), R("middle_1234_R1b_tied")); row("batch 21 middle, tied n - free n", R("middle_1234_R1b_tied"), R("middle_1234_R1b"))
print("\nmean cost, USD/t: method | ten fold-years | seven years")
for n, l, a, x in (("teacher", "p15", "F", "low"), ("E", "p15w2_b100", "E", "low"), ("S1-min b=1", B, "S", "low"), ("J b=1", B, "J", "low"), ("J 64 b=1", B, "J", "c64"), ("J 48 h b=1", B, "J", "h48"), ("arm B b=1", B, "J", "fateB"), ("S1-min b=0", Z, "S", "low"), ("J b=0", Z, "J", "low"), ("J 64 b=0", Z, "J", "c64")): v, y, d, f = held(l, a, x); print(f"{n:12s} {st(v, y + 10000 * f)[0]:.2f} {st(v, y)[0]:.2f}")
