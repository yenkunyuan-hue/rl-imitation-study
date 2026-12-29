"""batch 20: difference of two methods on the withheld years split into calm windows (need >= 10 / 25 % of a full tank, out/calm/windows_*.json, from the weather alone) and all other hours.
cost of a group of hours = unserved + cold starts - v x (methanol made + change of the tank over these hours as methanol); v per plant-year is the secant price of a tonne with which the hours add up to the settled difference of the year (5000 USD/t to the requirement, 97 above; if the two make the same amount: 4903 or 97 by the state of the year).
python scripts/wintab.py LEVEL "A|arm|name" "B|arm|name" [folds]     -> A - B, USD per required tonne, paired; errors over fold-years"""
import json, sys, torch
from rl1 import params as P
O = P.ROOT / "out"; PL = (0, 3, 9, 15, 24); lev = sys.argv[1]; A, B = [v.split("|") for v in sys.argv[2:4]]; KS = [int(v) for v in (sys.argv[4] if len(sys.argv) > 4 else "2,4").split(",")]; REQ = 8760.
def load(m, k):
    r = torch.load(O / lev / f"held_{m[1]}_{k}_r{m[2]}.pt", map_location="cpu"); h = torch.load(O / lev / f"hours_held_{m[1]}_{k}_r{m[2]}.pt", map_location="cpu"); assert r["years"] == h["years"]; return {q: v.double() for q, v in r["res"].items()}, h["x"].double(), list(h["years"])
def parts(r, x, cap):
    H = torch.cat([(x[0, :, -1:] - r["dH"][:, None]), x[0]], 1); t = x[1] / 1000 + (H[:, 1:] - H[:, :-1]) / P.GAMMA / 1000; empty = torch.minimum(H[:, 1:], H[:, :-1]) < .001 * cap[:, None]; return t, x[2] * (r["uns"] * REQ / x[2].sum(1).clamp(min=1e-9))[:, None], x[3] * (r["coldc"] * REQ / x[3].sum(1).clamp(min=1e-9))[:, None], empty
R = []; caps = torch.load(O / "calm" / f"lab_{KS[0]}.pt", map_location="cpu")["caps"].double()
for k in KS:
    (ra, xa, Y), (rb, xb, Yb) = load(A, k), load(B, k); assert Y == Yb; n = len(Y); cap = caps[list(PL)][:, 4].repeat_interleave(n); W = torch.zeros(5 * n, 8760, dtype=torch.long)
    for w in json.load(open(O / "calm" / f"windows_{k}.json")):
        if w["year"] in Y: i = PL.index(w["plant"]) * n + Y.index(w["year"]); c = 2 if w["need"] >= .25 else 1; h = torch.arange(max(w["a"], 0), min(w["b"], 8760)); W[i, h] = W[i, h].clamp(min=c)
    a, b = parts(ra, xa, cap), parts(rb, xb, cap); dt = a[0] - b[0]; du = a[1] - b[1]; dc = a[2] - b[2]; tot = (ra["settled"] - rb["settled"]) * REQ; T = dt.sum(1); short = (rb["made"] + rb["dH"] / P.GAMMA / 1000 < REQ); v = torch.where(T.abs() > 1, -(tot - du.sum(1) - dc.sum(1)) / T, torch.where(short, 4903., 97.)).clamp(-200, 5200)
    for j, q in enumerate((W == 0, W >= 1, W == 1, W == 2, W >= 0)):
        f = lambda z: (z * q).sum(1) / REQ; R.append(torch.stack([torch.full((5 * n,), float(j)), torch.tensor(PL).repeat_interleave(n).double(), torch.tensor(Y).repeat(5) + 10000. * k, f(du + dc - v[:, None] * dt), f(du * 1.), f(a[1] * a[3]) - f(b[1] * b[3]), f(a[1] * ~a[3]) - f(b[1] * ~b[3]), f(dc), f(-v[:, None] * dt), q.double().mean(1), tot / REQ]))
R = torch.cat(R, 1)
def pm(x, y): g = torch.stack([x[y == u].mean() for u in torch.unique(y)]); return f"{x.mean():+6.2f} +- {g.std() / len(g) ** .5:4.2f}"
print(f"{lev}, withheld years, folds {KS}: {A[0]} minus {B[0]}, USD/t (parts add up over the hours)\n{'':42s} {'cost':16s} {'unserved':16s} {'.. tank empty':16s} {'.. hydrogen left':16s} {'cold starts':16s} {'methanol + tank':16s} hours")
for nm, ps in (("all five", PL), ("plants 0 3 24", (0, 3, 24)), ("plants 9 15", (9, 15))):
    p = torch.isin(R[1], torch.tensor(ps).double())
    for j, g in enumerate(("other hours", "calm windows, need >= 10 %", "   of these 10-25 %", "   of these >= 25 %", "whole year")): z = R[:, p & (R[0] == j)]; print(f"   {nm:13s} {g:26s} " + " ".join(f"{pm(z[i], z[2]):16s}" for i in range(3, 9)) + f" {z[9].mean() * 100:5.1f} %" + (f"   (settled {z[10].mean():+.2f})" if j == 4 else ""))
