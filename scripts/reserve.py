"""how much hydrogen a method keeps: mean tank level (share of the full tank) by window kind and hours with an empty tank, paired against the last method. python scripts/reserve.py LEVEL "NAME|ARM|FILE" ... (folds 2, 4)"""
import json, sys, torch
from rl1 import params as P
O = P.ROOT / "out"; PL = (0, 3, 9, 15, 24); lev = sys.argv[1]; M = [v.split("|") for v in sys.argv[2:]]; Z = {}
for n, a, x in M:
    R = []
    for k in (2, 4):
        h = torch.load(O / lev / f"hours_held_{a}_{k}_r{x}.pt", map_location="cpu"); Y = list(h["years"]); N = len(Y); cap = torch.load(O / "calm" / f"lab_{k}.pt", map_location="cpu")["caps"].double()[list(PL)][:, 4].repeat_interleave(N); q = h["x"][0].double() / cap[:, None]; m = h["x"][1].double() / 1000; W = torch.zeros(5 * N, 8760, dtype=torch.bool); S = torch.zeros_like(W)
        for w in json.load(open(O / "calm" / f"windows_{k}.json")):
            if w["year"] in Y: i = PL.index(w["plant"]) * N + Y.index(w["year"]); W[i, max(w["a"], 0):min(w["b"], 8760)] = True; S[i, max(w["a"], 0)] = True
        f = lambda c: (q * c).sum(1) / c.sum(1).clamp(min=1); R.append(torch.stack([q.mean(1), f(~W), f(W), f(S), (q < .001).double().mean(1) * 8760, m.sum(1), torch.tensor(Y).repeat(5) + 10000. * k]))
    Z[n] = torch.cat(R, 1)
r = Z[M[-1][0]]; print(f"{'':8s} mean tank | ordinary hours | calm windows | first hour of a calm | hours empty a year | methanol t")
for n, z in Z.items():
    s = []
    for i in range(6): g = torch.stack([(z[i] - r[i])[z[6] == u].mean() for u in torch.unique(z[6])]); s.append(f"{z[i].mean():8.3f} ({g.mean():+.3f} +- {g.std() / len(g) ** .5:.3f})")
    print(f"{n:8s} " + " | ".join(s))
