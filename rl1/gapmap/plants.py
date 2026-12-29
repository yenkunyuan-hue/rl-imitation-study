"""Batch 23: the 30 plants. Base plants 0, 3, 9 keep their numbers; a changed plant gets the number 100 (base) + position, its row stands behind the 31 designs of the data set. One change at a time."""
import torch
from .. import common as C, params as P

BASE = (0, 3, 9); KIND = (("tank", .5), ("tank", .75), ("tank", 1.25), ("battery", .5), ("battery", 2.), ("modules", -1), ("modules", +1), ("wind+PV", .9), ("wind+PV", 1.1))
LIST = [(b, None, None) for b in BASE] + [(b, k, f) for b in BASE for k, f in KIND]          # row of plant i in the extended table: ROW[i]
ROW = list(BASE) + [31 + i for i in range(len(LIST) - 3)]
NAME = [f"{b}" if k is None else f"{b} {k} " + (f"{f:+d}" if k == "modules" else f"x{f:g}") for b, k, f in LIST]


def extend(c):
    """c [31,5] wind MW, PV MW, modules, battery MWh, tank kg -> [58,5]"""
    o = [c]
    for b, k, f in LIST[3:]:
        v = c[b].clone()
        if k == "tank": v[4] *= f
        elif k == "battery": v[3] *= f
        elif k == "modules": v[2] += f
        else: v[:2] *= f
        assert v[2] <= P.N_MAX; o.append(v[None])
    return torch.cat(o)


_old = C.Plants_caps
def caps(st): return extend(_old(st))


def install():
    """every part that asks for the plants' capacities gets the longer table; the 31 designs keep their rows"""
    from .. import p15
    C.Plants_caps = p15.Plants_caps = caps
