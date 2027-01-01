"""Merged-16 trajectories of the 14 exam years for the LP side, as rl1/design/export16.py. P15=p15wh3_b100 python -m rl1.design.export16x -> out/share/c16/courses16_w3_b100_{year}.npz"""
import torch
from ..common import FOLD
from ..p15 import PO, World
from .export16 import O, one
if __name__ == "__main__":
    assert PO.name == "p15wh3_b100"; r = []
    with torch.no_grad():
        for k in FOLD: W = World(k, only=FOLD[k]); r += [one(W, W.years.index(y), f"courses16_w3_b100_{y}.npz") for y in FOLD[k]]; del W; torch.cuda.empty_cache()
    (O / "sums16_b100_exam.txt").write_text("\n".join(r) + "\n"); print("ALL WRITTEN", len(r))
