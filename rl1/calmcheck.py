"""Batch 11, free check 2: the calms in which E runs out of hydrogen. For every group of unserved hours of E with an empty tank (< 2 %; groups less than 24 h apart are one): start of the calm = the hour of the last 240 before the first such hour
at which the cumulated plant energy minus the need at minimum load was highest. There: tank level, load in the 24 / 48 / 72 h before, load in the calm; for E, E with the true next 24 h (policy inside), and foresight over the year, on the same hours.
usage: python -m rl1.calmcheck --fold 1 --ck c1E_u3500"""
import argparse

import torch

from . import fores, params as P, s1
from .common import FOLD, Own, PL, Plants_caps, series, start, table
from .grid import Grid, Plants
from .hist import OUT
from .qpred import window_of
from .store import Store


@torch.no_grad()
def main():
    from .vnet import VNet
    ap = argparse.ArgumentParser(); ap.add_argument("--fold", type=int, required=True); ap.add_argument("--ck", required=True); a = ap.parse_args(); st = Store("cuda"); dv = st.dev; k = a.fold; G = Grid(Plants(Plants_caps(st)), 48, joint=True); ck = torch.load(OUT / f"{a.ck}.pt", map_location=dv); net = VNet(G, ck["model"]["cmu"], ck["model"]["csd"], False, 0).to(dv); net.load_state_dict(ck["model"]); net.eval(); ys = [int(y) for y in ck["years"].split(",")]; assert not set(ys) & set(FOLD[k]); T = 8760; tr = torch.cat([series(st, y)[:11] for y in ys]); te = torch.cat([series(st, y)[:1] for y in FOLD[k]]); pt = torch.tensor(PL, device=dv); val = lambda r, d, t: net(window_of(*st.wx(r, torch.full_like(r, t), torch.arange(-47, 1, device=dv)), st.hod[r, t], st.doy[r, t]), G.pl.caps.float()[d]); F = table(st, G, val, pt, tr, a.ck, T)
    d = pt.repeat_interleave(len(te)); r = te.repeat(len(pt)); own = Own(F, st.source_year[tr], torch.arange(len(pt), device=dv).repeat_interleave(len(te)), st.source_year[r]); W, S = st.cf_wind[r, :T], st.cf_pv[r, :T]; res = {}; got = {}; old = fores.play
    def rec(f): fores.REC = []; o = f(); x = torch.stack(fores.REC, 2).float(); fores.REC = None; return o, x                                  # [4 = tank, load, unserved, starts][B][T]
    _, res["E"] = rec(lambda: fores.play(G.pl, d, W, S, start(G.pl.caps[d]), lambda t, s: G.act(d, s, W[:, t], S[:, t], val(r, d, t), P.C_SHORT * own(t // 24, (T - s["prod"]).float())).double())); _, res["true 24 h"] = rec(lambda: s1.decide(st, G, net, d, r, own, T, None, None, 24))
    def keep(*q): o = old(*q); got["o"] = o; return o
    fores.play = keep; X = []
    for x in torch.arange(len(d), device=dv).split(10): _, z = rec(lambda: fores.foresight(G, G.pl, d[x], W[x], S[x], start(G.pl.caps[d[x]]))); b = got["o"]["settled"].view(-1, 2).argmin(1).cpu(); X.append(z.view(4, len(x), 2, T)[:, torch.arange(len(x)), b]); torch.cuda.empty_cache()
    res["foresight"] = torch.cat(X, 1); cap = G.pl.caps[d].float().cpu(); torch.save(dict(res=res, plant=d.cpu(), year=st.source_year[r].cpu(), cap=cap), OUT / f"tracks_{a.ck}.pt")
    e = (W * G.pl.caps[d][:, :1] + S * G.pl.caps[d][:, 1:2]).float().cpu(); need = P.SP_MEOH * P.M_MIN + 0.0475 * P.GAMMA * P.M_MIN; cs = (e - need).cumsum(1); rows = []; tot = 0.0
    for b in range(len(d)):
        h = res["E"][:, b]; t = torch.nonzero((h[2] > 1e-3) & (h[0] < 0.02 * cap[b, 4])).flatten().tolist(); i = 0
        while i < len(t):
            j = i
            while j + 1 < len(t) and t[j + 1] - t[j] <= 24: j += 1
            f = t[i]; lo = max(0, f - 240); s0 = lo + int(cs[b, lo:f + 1].argmax()); u = h[2, t[i]:t[j] + 1].sum().item(); q = [int(d[b]), int(st.source_year[r[b]]), s0, f, t[j], u, (cs[b, s0] - cs[b, f]).item() / 0.0475 / cap[b, 4].item()]
            for v in res.values(): v = v[:, b]; m = lambda x, y: v[1, max(0, x):max(1, y)].mean().item(); q += [v[0, s0].item() / cap[b, 4].item(), m(s0 - 24, s0), m(s0 - 48, s0), m(s0 - 72, s0), m(s0, s0 + 12), m(s0, f), v[2, t[i]:t[j] + 1].sum().item(), v[0, max(0, s0 - 72)].item() / cap[b, 4].item()]
            rows.append(q); i = j + 1
    Q = torch.tensor(rows, dtype=torch.float64); torch.save(Q, OUT / f"calms_{a.ck}.pt"); w = Q[:, 5] / Q[:, 5].sum(); av = lambda i: ((Q[:, i] * w).sum().item(), Q[:, i].median().item()); print(f"fold {k}: {len(Q)} calms in {len(d)} plant-years, unserved in them {Q[:, 5].sum() / len(d):.1f} MWh per year of {res['E'][2].sum() / len(d):.1f}; start to first unserved hour: median {(Q[:, 3] - Q[:, 2]).median():.0f} h, shortfall at minimum load as share of the tank: weighted {av(6)[0]:.2f}, median {av(6)[1]:.2f}")
    print("means weighted with E's unserved energy (median in brackets)       " + "".join(f"{n:>22s}" for n in res))
    for i, n in enumerate(("tank at the start of the calm", "load 24 h before", "load 48 h before", "load 72 h before", "load in the first 12 h", "load until E is empty", "unserved in those hours, MWh", "tank 72 h before the start")): print(f"   {n:40s}" + "".join(f"{av(7 + 8 * c + i)[0]:14.2f} ({av(7 + 8 * c + i)[1]:.2f})" for c in range(3)))
    for p in PL: z = Q[Q[:, 0] == p]; print(f"   plant {p}: {len(z)} calms; tank at start " + " ".join(f"{n} {(z[:, 7 + 8 * c] * z[:, 5]).sum() / z[:, 5].sum():.2f}" for c, n in enumerate(res)) + "; load in first 12 h " + " ".join(f"{(z[:, 11 + 8 * c] * z[:, 5]).sum() / z[:, 5].sum():.0f}" for c in range(3)))


if __name__ == "__main__":
    main()
