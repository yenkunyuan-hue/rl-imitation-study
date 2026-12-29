"""s = spread of the 24-h mean wind of the 256 courses / spread of the season's own climate (real 24-h means of 1981-2004, +- 30 days of the same day of the year). P15=DIR python scripts/s24.py -> out/DIR/s24.pt {year: [2920]}"""
import torch
from rl1.outlook import Data
from rl1.p15 import PO
from rl1.p15gen import NEW, OLD, STEP, start
D = Data(); dv = D.dev; cf = D.cf.float(); cs = torch.cat([torch.zeros(1, device=dv, dtype=torch.float64), cf.double().cumsum(0)]); T = lambda y: (start(y) + torch.arange(0, 8760, STEP, device=dv)); day = torch.arange(2920, device=dv) * 3 // 24
X = torch.stack([(cs[(T(y) + 25).clamp(max=len(cf))] - cs[(T(y) + 1).clamp(max=len(cf) - 24)]) / 24 for y in range(1981, 2005)])          # [24, 2920]
sd = torch.stack([X[:, ((day - k + 182) % 365 - 182).abs() <= 30].std() for k in range(365)]); O = {}
for y in OLD + NEW: h = torch.load(PO / f"wind_{y}.pt")["hour"].to(dv).float() / 255; O[y] = (h[..., :24].mean(2).std(1) / sd[day]).float().cpu()
torch.save(O, PO / "s24.pt"); v = torch.stack(list(O.values())); print(PO.name, "climate sd by quarter", [round(x.item(), 3) for x in sd[[15, 105, 196, 288]]], "s 10/50/90 %", [round(q, 2) for q in torch.quantile(v[::3].flatten(), torch.tensor([.1, .5, .9])).tolist()], "mean of s per year, lowest and highest", round(v.mean(1).min().item(), 2), round(v.mean(1).max().item(), 2))
