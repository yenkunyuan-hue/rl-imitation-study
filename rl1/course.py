"""Batch 10, S0: ceiling of all methods that decide with weather courses. The TRUE next H hours are the only course, closed by C of the network after them.
Every 3 hours one backward sweep over the course and all states; this hour's action = minimum of hour cost + value of the state after the hour.
policy : inside the course the actions are chosen by the network from what is known at each hour of the course (no knowledge of the course)
minimum: inside the course the best action along the known course (clairvoyant for H hours)
Same price table for all (runs of the network itself on the training years), 70 real left-out plant-years.
usage: python -m rl1.course --ck c1E --fold 1 [--hours 72 24] [--smoke]"""
import argparse
import time

import torch

from . import params as P
from .common import FOLD, KEYS, Own, PL, Plants_caps, grid_run, netval, series, start, table
from .fast import hours, least, plan, walk
from .fores import play
from .grid import Grid, Plants
from .hist import OUT
from .store import Store

STEP = 3


@torch.no_grad()
def run(st, G, val, d, r, psh, V_, T):
    """d plant, r series [B]; V_ = list of (mode, hours): all variants in one batch, rows = variants x B. The course goes round the end of the series as everywhere."""
    B, m = len(r), len(V_); n = st.n[r]; ix = lambda t: torch.remainder(torch.full_like(r, t), n); D, R = d.repeat(m), r.repeat(m); C, J = {}, {}; cum = torch.zeros(m * B, T // 24 + 1, device=st.dev); H = max(h for _, h in V_)
    U, Hh = {}, {}                                                          # per hour of the course: plan of the network, and everything of the hour that does not depend on a value

    def fill(a, b):
        """hours a .. b of the course for the B rows, in one go"""
        k = [t for t in range(a, b + 1) if t not in U]
        for q in range(0, len(k), 12):
            tt = torch.cat([ix(t) for t in k[q:q + 12]]); rr, dd = r.repeat(len(k[q:q + 12])), d.repeat(len(k[q:q + 12])); c = val(rr, dd, tt); w, s = st.cf_wind[rr, tt], st.cf_pv[rr, tt]; p = plan(G, dd, w, s, c); h = hours(G, dd, w, s)
            for e, t in enumerate(k[q:q + 12]): z = slice(e * B, (e + 1) * B); C[t] = c[z]; U[t] = {n_: v[z].clone() for n_, v in p.items()}; Hh[t] = {n_: (v[z].clone() if torch.is_tensor(v) else v) for n_, v in h.items()}

    def pick(t, s):
        if t % STEP == 0:
            for X in (C, U, Hh):
                for k in [k for k in X if k < t]: del X[k]
            b = t + STEP - 1; fill(t, b + H); J.clear(); Js = {q: [] for q in range(t, b + 1)}
            for mode, h in V_:
                V = C[b + h]
                for k in range(b + h, t, -1):                              # V = value after hour k -> value after hour k - 1
                    V = walk(G, U[k], V) if mode == "policy" else least(G, Hh[k], V); V = V - V[:, :1, :1, :1]
                    if k - 1 <= b: Js[k - 1].append(V)
            for q, v in Js.items(): J[q] = torch.cat(v)
        if t % 24 == 0: cum[:, t // 24] = s["prod"].float()
        need = (T - s["prod"]).float(); a = G.act(D, s, st.cf_wind[R, t], st.cf_pv[R, t], J[t], P.C_SHORT * psh(t // 24, need)).double()
        if t % 240 == 239: print(f"      hour {t}, {time.time() - TIC:.0f} s", flush=True)
        return a

    return play(G.pl, D, st.cf_wind[R, :T], st.cf_pv[R, :T], start(G.pl.caps[D]), pick)


TIC = time.time()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ck", required=True); ap.add_argument("--fold", type=int, required=True); ap.add_argument("--hours", type=int, nargs="+", default=[72, 24]); ap.add_argument("--modes", nargs="+", default=["policy", "minimum"]); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args(); st = Store("cuda"); dev = st.dev; k = a.fold; G = Grid(Plants(Plants_caps(st)), 48, joint=True); val, ck = netval(st, G, a.ck, k)
    ys_ = [int(y) for y in ck["years"].split(",")]; assert not set(ys_) & set(FOLD[k]); m = 1 if a.smoke else 11; T = 720 if a.smoke else 8760; pt = torch.tensor(PL, device=dev); tr = torch.cat([series(st, y)[:m] for y in ys_]); te = torch.cat([series(st, y)[:1] for y in FOLD[k]]); F = table(st, G, val, pt, tr, a.ck + ("_smoke720" if a.smoke else ""), T); ys = st.source_year[tr]
    d = pt.repeat_interleave(len(te)); r = te.repeat(len(pt)); pos = torch.arange(len(pt), device=dev).repeat_interleave(len(te)); res = {}; tic = time.time(); o = grid_run(st, G, val, pt, te, (F, ys), 512, T, "network alone"); res["network"] = {q: o[q].flatten() for q in KEYS}
    V_ = [(q, h) for h in a.hours for q in a.modes]; m_ = len(V_); own = Own(F, ys, pos.repeat(m_), st.source_year[r].repeat(m_)); o = run(st, G, val, d, r, own, V_, T)
    for i, (q, h) in enumerate(V_): res[f"{q} {h} h"] = {x: o[x].view(m_, -1)[i].cpu() for x in KEYS}
    if not a.smoke: torch.save(dict(rows=te.cpu(), res=res), OUT / f"course_{a.ck}.pt")
    Y = st.source_year[r].cpu(); D = d.cpu(); b = res["network"]["settled"]
    for nm, o in res.items(): x = o["settled"]; print(f"{nm:14s} settled {x.mean():.1f} minus network {(x - b).mean():+.1f} | by year {[(y, round((x - b)[Y == y].mean().item(), 1)) for y in FOLD[k]]} by plant {[(p, round((x - b)[D == p].mean().item(), 1)) for p in PL]} | shortage t {o['short'].mean() * 1.752:.1f} unserved MWh {o['uns'].mean() * 4.38:.2f} cold {o['cold'].mean():.1f}")


if __name__ == "__main__":
    main()
