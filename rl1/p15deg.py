"""Outlook made worse step by step: mean of the courses = own + b (module - own), b = 1, .66, .33, 0; own = ridge regression on the place's own past (48 h of wind speed, u, v, capacity factor, 30 day means, calendar), fitted on 1981-2004 (cross-fitted in the three groups of rl1/p15gen.py for those years, all 24 years for 2005-2020).
means : out/outlook/{b066,b033,b000}_Mean15.pt; the width per b is then fitted with P15M=b066_ python -m rl1.p15gen fitwidth and the courses issued with P15=p15_b066 (same generators, same noise)"""
import numpy as np
import torch
from .outlook import OUT as OO, Data
from .outlook2 import Cells
from .outlook3 import future
from .p15gen import NEW, OLD, pool, start

LEV = {"b066": 0.66, "b033": 0.33, "b000": 0.0}


@torch.no_grad()
def main():
    D = Data(); S = Cells(D); dv = D.dev; M = torch.load(OO / "Mean15.pt")
    def X(t): h = D.inputs(t)[1].float(); c = D.cf[t[:, None] - torch.arange(12, device=dv)[None]].float(); k = D.cal[t].float(); return torch.cat([torch.ones(len(t), 1, device=dv), h, c ** 2, c[:, :1] ** 3, (c[:, :4, None] * k[:, None]).flatten(1), (c.mean(1, keepdim=True) * k)], 1).double()
    def Y(t): f = future(S, t, torch.zeros_like(t), 168); return torch.cat([f[:, :24], f.view(-1, 7, 24).mean(2)], 1).double()
    A = []
    for g in range(3):
        t = pool(D, g, True); a = [0, 0, 0]
        for q in t.split(8192): x, y = X(q), Y(q); a = [a[0] + x.T @ x, a[1] + x.T @ y, a[2] + len(q)]
        A.append(a)
    def solve(gs): G, b, n = [sum(A[g][j] for g in gs) for j in range(3)]; return torch.linalg.solve(G + 3e-3 * n * torch.diag((G.diag() / n).clamp(min=1e-6)), b)
    w = [solve([h for h in range(3) if h != g]) for g in range(3)] + [solve([0, 1, 2])]; own = {}
    for y in OLD + NEW: t = (start(y) + torch.arange(8760, device=dv)).clamp(min=744, max=D.N - 1); own[y] = torch.cat([(X(q) @ w[(y - 1981) % 3 if y < 2005 else 3]).float() for q in t.split(8192)]).clamp(0, 1)
    out = {n: {y: (own[y] + b * (M[y].to(dv).float() - own[y])).cpu() for y in M} for n, b in LEV.items()}; [torch.save(o, OO / f"{n}_Mean15.pt") for n, o in out.items()]; r = lambda v: " ".join(f"{q:.3f}" for q in v.tolist())
    print("error at 1 2 3 6 12 24 h | days 1-7")
    for nm, Q in (("1981-2004", OLD), ("2005-2020", NEW)):
        for n, o in [("b100", M)] + list(out.items()):
            e = []
            for y in Q: t = start(y) + torch.arange(745 if y == 1981 else 0, 8760 - 200, 3, device=dv); e.append(((o[y].to(dv).float()[t - start(y)] - Y(t)) ** 2).mean(0))
            e = torch.stack(e).mean(0).sqrt(); print(f"{nm} {n}: {r(e[[0, 1, 2, 5, 11, 23]])} | {r(e[24:])}", flush=True)


if __name__ == "__main__": main()
