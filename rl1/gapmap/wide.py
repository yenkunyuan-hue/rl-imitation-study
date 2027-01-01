"""Ew: E for a wider range of plants (prepared 29 Dec, runs only if the price check of batch 23 says 'not judged' at half a tank). Same network, recipe and number of updates as E.
Plants: 4096, each a random one of the 25 designs seen in training times its own factors: tank .35-1.5, battery .4-2.2, wind and PV together .85-1.15; modules 7-13. No stored plays are needed: every path draws a plant and is swept on the grid.
Years: training years of the fold without the exam years (as E) and also without the scored withheld years; encoder fitted on the same years.
usage: python -m rl1.gapmap.wide years | enc --fold 2 | then python -m rl1.vnet --wide --tag c2Ew --years ... --qtag Qcw2 --updates 8850 --stop 5000 (the line that `years` prints)"""
import argparse
import torch
from .. import common as C


def years(k):
    from ..p15 import HELD15
    y = [v for v in C.train_years(k) if v not in HELD15[k]]; from ..lists import check; check(k, [], {'Ew, encoder and price tables': y}); return y


def plants(caps, trd, n, gen, dev):
    """caps [31,5]: wind MW, PV MW, modules, battery MWh, tank kg; trd: rows seen in training"""
    c = caps[trd[torch.randint(len(trd), (n,), generator=gen, device=dev)]].clone(); u = lambda a, b: a + (b - a) * torch.rand(n, generator=gen, device=dev, dtype=c.dtype)
    c[:, :2] *= u(.85, 1.15)[:, None]; c[:, 2] = torch.randint(7, 14, (n,), generator=gen, device=dev).to(c.dtype); c[:, 3] *= u(.4, 2.2); c[:, 4] *= u(.35, 1.5); return c


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--fold", type=int, default=0); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
    if a.cmd == "years":
        for k in (2, 4): print(f"python -m rl1.vnet --wide --tag c{k}Ew --years {','.join(map(str, years(k)))} --qtag Qcw{k} --updates 8850 --stop 5000 > logs/c{k}Ew.log 2>&1")
    else: from ..store import Store; y = years(a.fold); C.train_years = lambda k, inner=False: y; C.enc(Store("cuda"), f"w{a.fold}", False, a.smoke)          # -> Qcw{fold}.pt
