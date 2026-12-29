"""Batch 15 evaluation 1: tonnes owed with or without the tank (common.NET), N4 on its TRAINING years, plants 0 9 15, same three passes for both: price 5000 -> table -> table -> play.
usage: python -m rl1.net --fold 3 --ck c3N4_u4500"""
import argparse, torch
from . import common as C
from .common import Plants_caps, series, train_years
from .grid import Grid, Plants
from .hist import OUT
from .store import Store


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--fold", type=int, required=True); ap.add_argument("--ck", required=True); ap.add_argument("--plants", default="0,9,15"); a = ap.parse_args(); st = Store("cuda"); dv = st.dev; k = a.fold; T = 8760; G = Grid(Plants(Plants_caps(st)), 48, joint=True); val, ck = C.netval(st, G, a.ck, k); ps = [int(p) for p in a.plants.split(",")]; pt = torch.tensor(ps, device=dv); tr = torch.cat([series(st, y) for y in train_years(k)]); ys = st.source_year[tr]; R = {}
    for net in (False, True):
        C.NET = net; n = "net" if net else "gross"; x = C.grid_run(st, G, val, pt, tr, None, 512, T, f"{n}, price 5000"); y = C.grid_run(st, G, val, pt, tr, (x["F"].to(dv), ys), 512, T, f"{n}, first table"); z = C.grid_run(st, G, val, pt, tr, (y["F"].to(dv), ys), 512, T, f"{n}, second table"); R[n] = {q: z[q].double().cpu() for q in C.KEYS + ("F",)}; torch.save(dict(rows=tr.cpu(), years=ys.cpu(), plants=ps, res=R), OUT / f"net_{a.ck}.pt")
    y = ys.cpu(); real = st.is_real[tr].cpu(); u = sorted(set(y.tolist()))
    for i, p in enumerate(ps):
        for nm, m in (("all", torch.ones_like(real)), ("real", real)):
            d = R["net"]["settled"][i] - R["gross"]["settled"][i]; by = torch.stack([d[m & (y == v)].mean() for v in u]); g = lambda n, q: R[n][q][i][m].mean().item(); print(f"plant {p:2d} {nm:4s}: gross {g('gross', 'settled'):.1f} net {g('net', 'settled'):.1f}, net minus gross {by.mean():+.2f} +- {by.std() / len(by) ** .5:.2f}, better in {int((by < 0).sum())} of {len(by)} years | missing t {g('gross', 'short') * 1.752:.1f} -> {g('net', 'short') * 1.752:.1f}, tank change kg {g('gross', 'dH'):.0f} -> {g('net', 'dH'):.0f}, made {g('gross', 'made'):.1f} -> {g('net', 'made'):.1f}, unserved MWh {g('gross', 'uns') * 4.38:.2f} -> {g('net', 'uns') * 4.38:.2f}", flush=True)


if __name__ == "__main__":
    main()
