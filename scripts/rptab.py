"""batch 21 table: python scripts/rptab.py middle_1234 [tag]. G0 = R0 - B, Ha = R1a - B, Hb = R1b - B, paired by calendar year; beside S1-min minus the present teacher on the same years"""
import sys, torch
t, tag = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else ""); O = "out/realplant/"; X = {}
for w in ("R0", "R1a", "R1b", "B"):
    try: X[w] = torch.load(f"{O}{t}_{w}{tag}.pt")
    except FileNotFoundError: print(w, "missing")
def line(n, D, y, d):
    s = []
    for ps in ((0, 3, 9, 15, 24), (0, 3, 24), (9, 15)): p = torch.isin(d, torch.tensor(ps)); g = torch.stack([D[p & (y == u)].mean() for u in torch.unique(y)]); s.append(f"{g.mean():+7.2f} +- {g.std() / len(g) ** .5:4.2f} ({int((g > 0).sum())}/{len(g)})")
    print(f"{n:22s} all | 0 3 24 | 9 15: " + " | ".join(s))
print(t, "- B is the best planner of this kind, not a strict bound")
for w, o in X.items(): print(f"{w:4s} settled {o['settled'].mean():7.2f}  shortage {o['short'].mean():6.2f}  unserved {o['uns'].mean():5.2f}  cold {o['coldc'].mean():5.2f} | tonnes {o['made'].mean():.0f} of {o['req'].mean():.0f}, cold starts {o['cold'].mean():.0f}, kWh/kg {(o['power'] / o['h2']).mean() * 1000:.2f}, module hours {o['modh'].mean():.0f}, by plant {[round(o['settled'][o['plant'] == p].mean().item(), 1) for p in (0, 3, 9, 15, 24)]}")
if "B" in X:
    b = X["B"]; y, d = b["year"].long() + 10000 * b["fold"].long(), b["plant"].long()
    for n, w in (("G0 = R0 - B", "R0"), ("Ha = R1a - B", "R1a"), ("Hb = R1b - B", "R1b")):
        if w in X: [line(n if v == "settled" else "    " + v, X[w][v] - b[v], y, d) for v in ("settled", "short", "uns", "coldc")]
    if len(d) == 50:
        for l, nm in (("p15wh3_b100", "S1-min hourly b=1"), ("p15wh_b000", "S1-min hourly b=0 w2")):
            D = torch.cat([torch.load(f"out/{l}/held_S_{k}_rlow.pt", map_location="cpu")["res"]["settled"].double() - torch.load(f"out/p15/held_F_{k}_rlow.pt", map_location="cpu")["res"]["settled"].double() for k in (2, 4)]); line(nm + " - teacher", D, y, d)
    else:
        T = torch.load("out/p15/held_F_2_rlow.pt", map_location="cpu"); Y = [int(v) for v in T["years"]]; i = torch.tensor([(0, 3, 9, 15, 24).index(p) * len(Y) + Y.index(u) for p, u in zip(d.tolist(), b["year"].tolist())])
        for w, o in X.items(): print(f"{w} - present teacher: " + " ".join(f"{v:+.2f}" for v in (o["settled"] - T["res"]["settled"].double()[i]).tolist()))
