"""Batch 24: the selection years, looked at by their weather only. python -m rl1.design.years"""
import numpy as np, torch
from .. import params as P
from ..p15gen import OLD, start
from ..store import D0
SEL = tuple(y for y in range(1981, 2001) if y not in (1984, 1993)); EH = .052; NMIN = P.SP_MEOH * P.M_MIN + EH * P.GAMMA * P.M_MIN
# chosen from the wind of the 18 years before any cost: the two deepest shortfalls, the two windiest years, the two nearest to the middle rank in both
SIX = {2: (1989, 1994, 2000), 4: (1992, 1990, 1999)}          # fold whose Ew is used -> deep calm, windy, ordinary
_r = [y for y in SEL if y not in SIX[2] + SIX[4]]; HALF = {2: tuple(sorted(SIX[2] + tuple(_r[0::2]))), 4: tuple(sorted(SIX[4] + tuple(_r[1::2])))}
DONOR = (2001, 2002, 2003, 2004)


def check(k, scored, used):
    """selection, held-out and exam years are three separate lists; nothing trained may have seen a selection year or an exam year of its fold"""
    from ..common import FOLD
    from ..p15 import HELD15
    ex = {y for f in FOLD.values() for y in f}; assert set(scored) <= set(HALF[k]), "not a selection year of this half"; assert not set(SEL) & ex and not set(SEL) & set(HELD15[k]) and not set(SEL) & set(DONOR) and set(HALF[2]) | set(HALF[4]) == set(SEL) and not set(HALF[2]) & set(HALF[4])
    print(f"batch 24, fold {k}: played {sorted(scored)} | held out {sorted(HELD15[k])} | exam of this fold {sorted(FOLD[k])}", flush=True)
    for n, y in used.items(): y = {int(v) for v in y}; assert not y & set(SEL), f"{n} has seen selection years"; assert not y & (set(FOLD[k]) | set(HELD15[k])), f"{n} has seen exam or held-out years of fold {k}"; print(f"   {n}: trained on {sorted(y)}; seen exam years of OTHER folds: {sorted(y & ex)}", flush=True)


if __name__ == "__main__":
    R = []
    for y in SEL:
        w = torch.load(P.ROOT / "out" / "p15wh3_b100" / f"wind_{y}.pt")["cf"][:8760].float(); g = NMIN - w * D0[0]; c = torch.cat([torch.zeros(1), g.cumsum(0)]); dd = c - c.cummin(0).values; k = w.unfold(0, 168, 24).mean(1); R.append((y, w.mean().item(), dd.max().item(), int(dd.argmax()) // 24, k.min().item(), int((k < .12).sum())))
    m = np.array(R); rk = lambda v: v.argsort().argsort(); a, b = rk(-m[:, 1]), rk(-m[:, 2])
    print("year  mean wind (rank)  deepest wind-only shortfall of plant 0 at minimum load, MWh (rank)  its day  calmest 7 days  7-day windows below .12")
    for r, i, j in zip(R, a, b): print(f"{r[0]}  {r[1]:.4f} ({i + 1:2d})  {r[2]:7.1f} ({j + 1:2d})  day {r[3]:3d}  {r[4]:.3f}  {r[5]}")
