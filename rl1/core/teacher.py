"""Arm C of batch 22, THE TEACHER PAYS: the known real year, but what it knows ahead is charged.
charge after hour t: pay_t(s) = W_t+1(s | the real hour t+1) - sum_j w_j W_t+1(s | first hour of course j issued at t), W = min_a [c + E(s')], E with the past that belongs to it. The real hour is not one of the 17 courses.
backward over the year: V_t-1 = min_a [c(hour t) + V_t - pay_t]; the play at hour t uses V_t - pay_t. Tonne prices: LOW as soon as the year is certain, else one constant price per plant for all years. Every fixed price gives a floor, so the HIGHEST mean over the years counts; a price picked by the teacher per year would make it lower and mean nothing.
The number to read is cost + charge: the actions are bent by the charge, so the settled cost alone means nothing.
A floor only as far as the charge is right on average on REAL weather: its mean by season and wind class is printed.
usage: P15=p15wh3_b100 python -m rl1.core.teacher --fold 2 [--scale 1] [--smoke]          -> out/DIR/held_P_{k}_r{name}.pt, hours_*, out/core/paybias_{dir}_{k}.pt"""
import argparse, time
import torch
from .. import fores, fuse as F, params as P
from ..common import KEYS, PL, start as start_state
from ..fast import hours as hours_, least1
from ..grid import NA, NM, Grid
from ..p15 import HELD15, PO, World, grid1
from ..qpred import window_of
from .lines import O

GRID = (300., 1000., 2500., 5000.)


@torch.no_grad()
def main(a):
    W = World(a.fold, only=HELD15[a.fold]); W.nets(); st, dv, k, G, pl = W.st, W.dv, a.fold, W.G6, W.G6.pl; te = F.pools(W)[1]; te = torch.tensor([i for i in te.tolist() if W.years[i] in HELD15[k]], device=dv); n = len(te); Yn = [W.years[i] for i in te.tolist()]; d = torch.tensor(PL, device=dv).repeat_interleave(n); y = te.repeat(5); r = W.row[y]; T = 480 if a.smoke else 8760; B = len(y); Wd, Sn = st.cf_wind[r, :T].float(), st.cf_pv[r, :T].float(); s0 = start_state(W.G.pl.caps[d]); Grid.LOW = True; tic = time.time()
    Q = 1 + len(GRID); sh = (48, NM, NA); cen = lambda v: v - v[:, :1, :1, :1]; mid = lambda v: v - v[:, 24:25, 2:3, 2:3]; H = lambda dd, w, s: hours_(G, dd, w, s); K = 17
    def one(XW, XS, dd, rr, e, pr):
        """W after hour e - 1 for all prices: dd rows, pr [rows, Q] -> [rows, Q, grid]"""
        m = len(dd); net = W.E(window_of(XW, XS, st.hod[rr, e], st.doy[rr, e]), W.cap[dd]); h = H(dd, XW[:, -1], XS[:, -1]); return torch.stack([least1(G, h, W.at(net, pr[:, i]), pr[:, i]) for i in range(Q)], 1)
    zj = torch.load(PO / f"hours_held_J_{k}_rlow.pt"); assert zj["years"] == Yn; XJ = zj["x"].to(dv)          # the hours of arm J, who does not know: the charge along his path is 0 if it is honest
    def year(qb):
        dq = d.repeat_interleave(Q); pq = qb.flatten(); bias = torch.zeros(B, T, 48); store = torch.empty((T, B * Q) + sh); due = torch.zeros((T, B * Q) + sh, dtype=torch.half); paid = [0.]; jp = torch.zeros(B * Q, device=dv, dtype=torch.float64); V = fores.endv(G, pl, d, s0["H"], qb).movedim(-1, 1).flatten(0, 1)
        for t in range(T - 1, -1, -1):
            if t < T - 1 and a.scale:          # V: after hour t
                tt = torch.full((B,), t, device=dv); w, s, wt = F.chosen(W, y, tt, d, K); pw, ps = W.past(y, tt, 47); e = torch.full((B,), t + 1, device=dv); f = lambda p, x: torch.cat([p[:, None].expand(-1, K, -1), x[..., :1]], 2).flatten(0, 1); real = one(torch.cat([pw, Wd[:, t + 1:t + 2]], 1), torch.cat([ps, Sn[:, t + 1:t + 2]], 1), d, r, e, qb); rp = lambda x: x.repeat_interleave(K, 0); C = 0; XW, XS = f(pw, w), f(ps, s)
                Z = torch.cat([one(XW[i], XS[i], rp(d)[i], rp(r)[i], rp(e)[i], rp(qb)[i]) for i in torch.arange(B * K, device=dv).split(212)]); pay = real - (Z.view((B, K, Q) + sh) * wt.view(B, K, 1, 1, 1, 1)).sum(1); bias[:, t] = pay[:, 3, :, 2, 2].cpu(); pay = mid(pay.flatten(0, 1)); V = V - a.scale * pay; due[t] = pay.clamp(-6e4, 6e4).cpu(); jx = torch.stack([XJ[0, :, t] / W.cap[d, 4], XJ[5, :, t] / P.M_MAX, XJ[6, :, t] / W.cap[d, 2]], 1).float().repeat_interleave(Q, 0); jp -= a.scale * grid1(W, dq, jx, pay).double() / 8760.
            store[t] = V.cpu(); V = cen(least1(G, H(dq, Wd[:, t].repeat_interleave(Q), Sn[:, t].repeat_interleave(Q)), V, pq))
            if t % 1460 == 0: print(f"   back to hour {t}, {time.time() - tic:.0f} s, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        G1 = W.G; N = Q - 1; rq = lambda x: x.repeat_interleave(N, 0); D2, W2, S2 = rq(d), rq(Wd), rq(Sn); vq, vl = qb[:, 1:].flatten(), rq(qb[:, 0]); H0 = rq(s0["H"])
        def owed(t, s):          # charge of hour t at the state after hour t, centred at half a tank, middle load, half the modules (a choice that is the same for every state: its mean is 0 as well)
            x = torch.stack([s["H"] / G1.pl.caps[D2, 4], s["m"] / P.M_MAX, (s["n_on"] + s["n_sb"]) / G1.pl.caps[D2, 2]], 1).float(); u = due[t].to(dv).float().view((B, Q) + sh); return grid1(W, D2, x, u[:, 1:].flatten(0, 1)).double()
        def f(t, s):
            if t and a.scale: paid[0] = paid[0] - a.scale * owed(t - 1, s) / 8760.
            U = store[t].to(dv).view((B, Q) + sh); 
            done = s["prod"] + (s["H"] - H0) / P.GAMMA / 1000. + (P.M_MIN / 1000.) * (T - t) >= T; return G1.act(D2, s, W2[:, t], S2[:, t], torch.where(done.view(-1, 1, 1, 1), rq(U[:, 0]), U[:, 1:].flatten(0, 1))[..., None], torch.where(done, vl, vq)).double()
        fores.FULLREC, fores.REC = True, []; o = fores.play(pl, D2, W2, S2, {z: rq(v) for z, v in s0.items()}, f); o['charge'] = paid[0] + torch.zeros(B * N, device=dv, dtype=torch.float64); o['bound'] = o['settled'] + o['charge']; o['biasJ'] = jp.view(B, Q)[:, 1:].flatten(); j = o["bound"].view(5, n, N).mean(1).argmax(1).repeat_interleave(n); print("   cost with the charge by plant and tonne price " + " ".join(f"{v:.0f}" for v in GRID) + ": " + " | ".join(" ".join(f"{x:.1f}" for x in q) for q in o["bound"].view(5, n, N).mean(1).tolist()), flush=True); o = {z: v.view(B, N).gather(1, j[:, None])[:, 0].cpu() for z, v in o.items() if z in KEYS or z in ('charge', 'bound', 'biasJ')}; X = torch.stack(fores.REC, 2); fores.REC = None; return o, X[:, torch.arange(B) * N + j.cpu()], bias, j
    g = torch.tensor(GRID, device=dv); low = torch.full((B, 1), float(fores.LOW), device=dv); lo_hi = torch.cat([torch.full((1,), 200., device=dv), g, g[-1:]]); qa = torch.cat([low, g[None].expand(B, -1)], 1); o, X, bias, j = year(qa); q = qa.gather(1, j[:, None] + 1)[:, 0]
    print(f"{PO.name} fold {k} held {Yn} THE TEACHER PAYS (charge x {a.scale}): cost with the charge {o['bound'].mean():.2f} = settled {o['settled'].mean():.2f} + charge {o['charge'].mean():+.2f}; the same charge along the path of J (0 if honest) {o['biasJ'].mean():+.2f} +- {o['biasJ'].view(5, n).mean(0).std() / n ** .5:.2f}, with the charge by plant {[round(v, 1) for v in o['bound'].view(5, n).mean(1).tolist()]}, shortage {o['short'].mean():.2f} unserved {o['uns'].mean():.2f} cold {o['coldc'].mean():.2f} | {time.time() - tic:.0f} s", flush=True)
    if a.scale:
        dH = lambda i, l: ((G.f[l] - G.f[i]).float().cpu() * W.cap[d, 4].cpu())[:, None]; mw = Wd.cpu().unfold(1, 24, 1).mean(2); mw = torch.cat([mw[:, :1].expand(-1, 23), mw], 1); c = torch.bucketize(mw, torch.quantile(mw.flatten()[::7], torch.tensor([1 / 3, 2 / 3]))); sea = (torch.arange(T) // 2190).clamp(max=3)[None].expand(B, -1)
        print("charge at real hours: positive = the charge makes stored hydrogen worth more, USD per kg and hour (mean over the hours, +- over the 25 plant-years), tank levels 0-8 | 8-24 | 24-47")
        for nm, M in [("all", torch.ones(B, T, dtype=torch.bool))] + [(f"quarter {z + 1}", sea == z) for z in range(4)] + [(f"wind last 24 h, third {z + 1}", c == z) for z in range(3)]:
            L = []
            for i, l in ((0, 8), (8, 24), (24, 47)): v = (bias[..., l] - bias[..., i]) / dH(i, l) ; g = torch.stack([v[b][M[b]].mean() for b in range(B)]); g = g[~g.isnan()]; L.append(f"{g.mean():+.4f} +- {g.std() / len(g) ** .5:.4f} (spread {v[M].std():.3f})")
            print(f"   {nm:28s} " + " | ".join(L), flush=True)
    if not a.smoke: nm = a.name; torch.save(dict(res=o, years=Yn, arm="P", scale=a.scale, q=q.cpu()), PO / f"held_P_{k}_r{nm}.pt"); torch.save(dict(x=X, what=("tank kg", "methanol kg", "unserved kWh", "cold starts", "battery kWh", "load", "warm modules"), years=Yn, plants=PL), PO / f"hours_held_P_{k}_r{nm}.pt"); a.scale and torch.save(dict(bias=bias.half(), years=Yn), O / f"paybias_{PO.name}_{k}.pt")


if __name__ == "__main__": ap = argparse.ArgumentParser(); ap.add_argument("--fold", type=int, default=2); ap.add_argument("--scale", type=float, default=1.); ap.add_argument("--name", default="paid"); ap.add_argument("--smoke", action="store_true"); main(ap.parse_args())
