"""Batch 24 : forecasts from the own site only. Head w3 at b = 0, fed with nothing but the site's own past: wind speed at 50 m and the power made from it (720 h), calendar. No wind direction, no pressure, no map, no other station.
The files p15wh3_b000 used an own-site ridge that also reads the wind components u and v (rl1/p15deg.py); here the ridge of rl1/core/lines.py on speed and power, cross-fitted in the same three groups. Nothing is moved or stretched after drawing.
python -m rl1.path72s gate | write --years 1981,1982 -> out/p15wh3_s000/wind_{year}.pt"""
import sys, torch
from . import path72c as C3
from . import path72 as M
from .core.lines import Lines
from .p15gen import NEW, OLD, start
INPUTS = ("wind speed of the last 720 h", "wind power of the last 720 h, made from the speed", "hour of day and season")


def build():
    L = Lines(); T = L.T; D = L.D; own = torch.full((D.N, 31), float("nan"), device=L.dv)
    for y in OLD + NEW: t = start(y) + torch.arange(8784, device=L.dv); t = t[(t >= 744) & (t < D.N)]; own[t] = torch.cat([L.own(*L.hist(q), D.cal[q], (y - 1981) % 3 if y < 2005 else None) for q in t.split(4096)])
    old = T.M[:, 1].clone(); T.M[:, 1] = own; T.M[:, 0] = own; assert D.X is None; keep = D.own; D.own = keep[:, :1]          # maps and wind components are gone before anything is drawn
    T.module = lambda t: T.M[t, 1]; print("weather inputs of these files:", "; ".join(INPUTS), "| largest difference of the ridge to the old one", round((own - old).abs().nan_to_num().max().item(), 3), "mean", round((own - old).abs()[~torch.isnan(own - old)].mean().item(), 4), flush=True); return D, T, own, old


if __name__ == "__main__":
    ap = M.argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--years"); ap.add_argument("--step", type=int, default=6); ap.add_argument("--to", default="p15wh3_s000"); a = ap.parse_args(); a.name, a.plain, a.levels, a.b, a.old = "w3", False, "0", 0., "p15w2_b000"
    D, T, own, old = build(); D_ = M.Data; M.Data = lambda *q: D; M.Cells = lambda *q: T.S; M.Set = lambda *q: T; C3.Set3 = lambda *q: T; M.Head = C3.Head3
    if a.cmd == "gate":
        with torch.no_grad(): print("\n=== speed-only own site"); C3.gate(a); T.M[:, 1] = T.M[:, 0] = old; print("\n=== the present files (own site with wind components), for comparison"); C3.gate(a)
    else: C3.write(a)
