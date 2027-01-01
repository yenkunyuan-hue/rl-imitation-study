"""Batch 24: plants spread evenly over the box (Sobol points, all five sizes free at once). Rows of the capacity table: 31 designs, 27 of batch 23, then these. python -m rl1.design.plants -> out/design/plants.csv"""
import torch
from .. import common as C, params as P
from ..gapmap import plants as Q
O = P.ROOT / "out" / "design"; LO, HI = (18., 0., 6, .1, 1000.), (55., 30., 13, 4., 20000.); FIRST = 58


def grid(n=128):
    u = torch.quasirandom.SobolEngine(5, scramble=True, seed=24).draw(n, dtype=torch.float64); lo, hi = torch.tensor(LO, dtype=torch.float64), torch.tensor(HI, dtype=torch.float64); x = lo + u * (hi - lo); x[:, 2] = (6 + (u[:, 2] * 8).floor()).clamp(max=13); return x.float().double()


def more():
    """plants added in S2 and S3, one file a round: out/design/add_{i}.pt [n,5]"""
    return [torch.load(f).double() for f in sorted(O.glob("add_*.pt"))]


def table(): return torch.cat([grid()] + more())
_old = Q._old
def caps(st): c = Q.extend(_old(st)); assert len(c) == FIRST; return torch.cat([c, table().to(c)])


def install():
    from .. import p15
    C.Plants_caps = p15.Plants_caps = caps


def fixed(c):
    """investment and upkeep, USD per t of due methanol; c [n,5] wind MW, PV MW, modules, battery MWh, tank kg"""
    crf = .08 / (1 - 1.08 ** -25); w, p, n, b, t = c.double().unbind(-1); return (crf * (1.25e6 * w + .74e6 * p + .6e6 * P.M_PEM * n + 751.7 * t + 236.5e3 * b) + 25000 * w + 12600 * p) / 8760


if __name__ == "__main__":
    from ..store import D0
    x = table(); f = fixed(x); L = ["plant,wind_MW,pv_MW,modules,battery_MWh,tank_kg,tank_days_of_minimum_load,fixed_cost_USD_per_t"] + [",".join([str(i)] + [repr(round(v, 5)) for v in r]) + f",{r[4] / (P.M_MIN * P.GAMMA * 24):.3f},{g:.3f}" for i, (r, g) in enumerate(zip(x.tolist(), f.tolist()))]; (O / "plants.csv").write_text("\n".join(L) + "\n"); print("\n".join(L[:6])); print(len(x), "plants; fixed cost of plant 0", fixed(torch.tensor([D0])).item(), "one unit of each size", [round((fixed(torch.tensor([[a + (i == j) * s for j, (a, s) in enumerate(zip(D0, (1, 1, 1, 1, 1000)))]])) - fixed(torch.tensor([D0]))).item(), 2) for i, s in enumerate((1, 1, 1, 1, 1000))])
