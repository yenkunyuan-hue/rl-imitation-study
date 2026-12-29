"""Year-end rule on the exam years: E and N4 (their own tonne tables, unchanged) aim at 8760 t + R in the closed loop; the five plants, all series of the left-out years. R was chosen on training years (rl1/yearend.py).
usage: python -m rl1.reserve --fold 3 --r 40"""
import argparse, torch
from . import common as C
from . import params as P
from .common import FOLD, KEYS, PL, Own, Plants_caps, series, start, train_years
from .fores import play
from .grid import Grid, Plants
from .hist import OUT
from .p15 import STOP
from .store import Store

T = 8760


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--fold", type=int, required=True); ap.add_argument("--r", type=float, default=40); a = ap.parse_args(); st = Store("cuda"); dv = st.dev; k = a.fold; pt = torch.tensor(PL, device=dv)
    for kind in ("E", "N4"):
        ck = f"c{k}{kind}_u{STOP[k]}"; G = Grid(Plants(Plants_caps(st)), 48, joint=True); val, _ = C.netval(st, G, ck, k); tr = torch.cat([series(st, y) for y in train_years(k)]); te = torch.cat([series(st, y) for y in FOLD[k]]); F = C.table(st, G, val, pt, tr, ck); ys = st.source_year[tr]; d = pt.repeat_interleave(len(te)); r = te.repeat(5); pos = torch.arange(5, device=dv).repeat_interleave(len(te)); O = {}
        for R in (0.0, a.r):
            out = []
            for x in torch.arange(len(r), device=dv).split(512): own = Own(F, ys, pos[x], st.source_year[r[x]]); W, S = st.cf_wind[r[x], :T], st.cf_pv[r[x], :T]; out.append(play(G.pl, d[x], W, S, start(G.pl.caps[d[x]]), lambda t, s: G.act(d[x], s, W[:, t], S[:, t], val(r[x], d[x], t), P.C_SHORT * own(t // 24, (T + R - s["prod"]).float())).double()))
            O[R] = {q: torch.cat([o[q] for o in out]).cpu() for q in KEYS}
        o, b = O[a.r], O[0.0]; v = lambda q: q["settled"].view(5, len(FOLD[k]), 11)[..., 0]; z = v(o) - v(b); ref = torch.load(OUT / f"common_{kind}_{k}.pt")["test"]["settled"].view(5, len(FOLD[k]), 11)[..., 0]; by = z.mean(0); torch.save(dict(rows=te.cpu(), test=o, base=b, r=a.r), OUT / f"reserve{int(a.r)}_{kind}_{k}.pt")
        print(f"fold {k} {kind}: real years, now {v(b).mean():.1f} (file {ref.mean():.1f}), +{a.r:.0f} t {v(o).mean():.1f}, change {z.mean():+.2f} +- {by.std() / len(by) ** .5:.2f} | by year {[(y, round(q, 2)) for y, q in zip(FOLD[k], by.tolist())]} by plant {[(p, round(q, 2)) for p, q in zip(PL, z.mean(1).tolist())]}", flush=True)


if __name__ == "__main__": main()
