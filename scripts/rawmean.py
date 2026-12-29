"""RAW output of the two-level module, no factor and no regression afterwards: 1981-2004 by the module (TwoX) that did not see the year, 2005-2020 by the original one (Two). -> out/outlook/Raw15.pt {year: [8760,31]}, hours 1-24 and day means 1-7"""
import torch
from rl1 import outlook3 as O3
from rl1.outlook import OUT as OO, Data
from rl1.outlook2 import Cells
from rl1.outlook3 import NQ, NT, Net2, Two, future, run2
from rl1.p15gen import NEW, OLD, start

with torch.no_grad():
    D = Data(); S = Cells(D); dv = D.dev; res = {}
    def raw(files, t, C, sd):
        p = torch.zeros(len(t), NT, device=dv)
        for f in files:
            o = torch.load(f, map_location=dv)
            for k, w in o["nets"].items(): n = Net2(D, NT + 2 * NQ).to(dv).eval(); n.load_state_dict(w); p += run2(D, S, [n], t)[0] * (o["which"].to(dv) == k) / len(files)
        return (p * sd + torch.einsum("bk,kw->bw", D.B[t].float(), C.float())).clamp(0, 1)[:, :31]
    T2 = Two(D, S)
    for g in range(4):
        Y = [y for y in OLD if (y - 1981) % 3 == g] if g < 3 else list(NEW); fs = [OO / f"TwoX_g{g}_s{s}.pt" for s in (0, 1)] if g < 3 else [OO / f"Two_s{s}.pt" for s in (0, 1, 2)]; o = torch.load(fs[0], map_location=dv) if g < 3 else None; C, sd = (o["C"], o["sd"]) if g < 3 else (T2.C[0], T2.sd[0])
        t = torch.cat([start(y) + torch.arange(8760, device=dv) for y in Y]).clamp(min=745, max=D.N - 1); r = raw(fs, t, C, sd)
        for i, y in enumerate(Y): res[y] = r[8760 * i:8760 * (i + 1)].cpu()
        print("group", g, "ready", flush=True)
    M = torch.load(OO / "Mean15.pt"); hs = [0, 1, 2, 5, 11, 23]
    for n, Q in (("1981-2004", OLD), ("2005-2020", NEW)):
        for nm, X in (("raw", res), ("Mean15", M)):
            E = []
            for y in Q: t = start(y) + torch.arange(745 if y == 1981 else 0, 8560, device=dv); f = future(S, t, torch.zeros_like(t), 168); x = X[y].to(dv).float()[t - start(y)]; E.append(torch.cat([((x[:, :24] - f[:, :24]) ** 2).mean(0)[hs], ((x[:, 24:31] - f.view(-1, 7, 24).mean(2)) ** 2).mean(0)]))
            print(n, nm, "error at 1 2 3 6 12 24 h, days 1-7:", " ".join(f"{v:.3f}" for v in torch.stack(E).mean(0).sqrt().tolist()), flush=True)
    assert not any(torch.isnan(v).any() for v in res.values()); torch.save(res, OO / "Raw15.pt")
