import torch
from rl1.outlook import Data, OUT as OO
from rl1.outlook2 import Cells
from rl1.outlook3 import future
from rl1.p15gen import OLD, NEW, PO, start
from rl1.common import FOLD
D = Data(); S = Cells(D); r = lambda v: " ".join(f"{x:.3f}" for x in v.tolist()); hs = [0, 1, 2, 5, 11, 23]; A = {}
def add(n, x, y): A.setdefault(n, []).append(torch.stack([((x[:, h] - y[:, h]) ** 2).mean() for h in hs] + [((x[:, a:b].mean(1) - y[:, a:b].mean(1)) ** 2).mean() for a, b in ((0, 24), (24, 48), (48, 72))]))
sp = {}
for y in OLD + NEW:
    t = (start(y) + torch.arange(0, 8760, 3, device="cuda")); ok = (t > 721) & (t < D.N - 80); t = t[ok]; k = torch.zeros_like(t); f = future(S, t, k, 72); w = torch.load(PO / f"wind_{y}.pt")["hour"].to("cuda")[ok].float() / 255; g = "new, 1981-2004" if y < 2005 else "new, 2005-2020"; add(g, w.mean(1), f); add("wind stays, " + g[5:], D.cf[t].float()[:, None].expand(-1, 72), f); sp.setdefault(g, []).append(w.std(1).mean(0)[hs])
    if y >= 2005:
        q = next(k for k in FOLD if y in FOLD[k])
        for n in ("GM", "GMcf"): x = torch.load(OO / f"courses_{n}_{q}.pt")[y][0].to("cuda")[ok].float() / 255; add(f"old {n}, 2005-2020", x.mean(1), f); sp.setdefault(f"old {n}, 2005-2020", []).append(x.std(1).mean(0)[hs])
print("error of the mean of all 256 courses, hours 1 2 3 6 12 24 | mean of day 1, 2, 3 || spread of the courses, same hours")
for n, v in A.items(): e = torch.stack(v).mean(0).sqrt(); print(f"{n:28s} {r(e[:6])} | {r(e[6:])} || {r(torch.stack(sp[n]).mean(0)) if n in sp else ''}")
