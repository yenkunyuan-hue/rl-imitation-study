"""Batch 28, check 1: is the value network's slope near the full tank right for ITS OWN policy? Training years of the fold (real series) only.
A  grid: the network chooses, the path books (the target of its training), swept back over the whole year from the year's end instead of 168 h; slope of that value against the network's slope, by tank level, month, price.
B  twins in the simulator: two starts 200 kg apart (level +- 100 kg), same weather, same hands (rule B1 as in the plays), 60 days; what the extra 200 kg really saved, per kg, against the network's slope at the same hour and state.
python -m rl1.design.twin --fold 2 --net c2Ew_u3000 [--smoke] -> out/design/twin_{net}.pt"""
import argparse, time, torch
from . import plants as Q
Q.install()
from .. import common as C, params as P
from ..common import start as start_state
from ..fores import endv
from ..grid import Grid, Plants
from ..sim import Sim
from ..store import Store
from ..gapmap.wide import years
LEV = (.25, .5, .75, .85, .95); PS = [131, 132, 133, 157, 128]; NM_ = {131: 202, 132: 203, 133: 204, 157: 301, 128: 0}


def slope(G, V, Ch, half, lev):          # V [B,nH,NM,NA,q] -> USD per kg, full load, all modules warm; half [B]: half width as a share of the tank
    f = G.f; x = torch.stack([lev - half, (lev + half).clamp(max=1.)], 1); i = (torch.searchsorted(f, x.contiguous()) - 1).clamp(0, len(f) - 2); u = (x - f[i]) / (f[i + 1] - f[i]); W = V[:, :, -1, -1]; g = lambda j: W.gather(1, j[..., None].expand(-1, -1, W.shape[-1])); v = g(i) * (1 - u[..., None]) + g(i + 1) * u[..., None]; return (v[:, 0] - v[:, 1]) / ((x[:, 1] - x[:, 0]) * Ch)[:, None]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--fold", type=int, required=True); ap.add_argument("--net", required=True); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--grid", action="store_true", help="part A only"); a = ap.parse_args(); k = a.fold; tic = time.time(); st = Store("cuda"); dv = st.dev; G = Grid(Plants(Q.caps(st)), 48, joint=True); val, ck = C.netval(st, G, a.net, k); Y = years(k); assert sorted(int(y) for y in ck["years"].split(",")) == Y
    tr = torch.cat([C.series(st, y, 0)[:1] for y in Y]); n = len(tr); T = 8760; t1 = T - 100 if a.smoke else 48; ps = PS[:1] if a.smoke else PS; S_ = torch.zeros(len(ps), 12, len(LEV), 2, G.nq, device=dv, dtype=torch.float64); N = torch.zeros(len(ps), 12, device=dv, dtype=torch.float64)
    for ip, p in enumerate(ps):          # A
        d = torch.full((n,), Q.FIRST + p, device=dv); cp = G.pl.caps[d]; Ch = cp[:, 4].float(); J = endv(G, G.pl, d, start_state(cp)["H"], G.q.float()[None].expand(n, -1)); h = torch.full((n,), .05, device=dv)
        for t in range(T - 1, t1 - 1, -1):
            V = val(tr, d, t)
            if t % 3 == 0:
                m = st.month[tr, t].long(); N[ip].index_add_(0, m, torch.ones(n, device=dv, dtype=torch.float64))
                for j, l in enumerate(LEV):
                    for z, x in enumerate((V, J)): S_[ip, :, j, z].index_add_(0, m, slope(G, x, Ch, h, torch.full((n,), l, device=dv)).double())
            J = G.follow(d, st.cf_wind[tr, t], st.cf_pv[tr, t], V, J); J = J - J[:, :1, :1, :1]
        print("grid", NM_[p], f"{time.time() - tic:.0f} s", flush=True)
    A = S_ / N[:, :, None, None, None]; Am = S_.sum(1) / N.sum(1)[:, None, None, None]
    for ip, p in enumerate(ps):
        for q in (1, 2, 3, 5): print(f"A {NM_[p]} price {G.q[q].item():.0f}: " + " | ".join(f"{100 * l:.0f} %: net {Am[ip, j, 0, q]:.3f} own {Am[ip, j, 1, q]:.3f} ({100 * (Am[ip, j, 0, q] / Am[ip, j, 1, q] - 1):+.1f} %)" for j, l in enumerate(LEV)), flush=True)
        print("   95 %, price 3000, net - own by month: " + " ".join(f"{v:+.2f}" for v in (A[ip, :, 4, 0, 3] - A[ip, :, 4, 1, 3]).tolist()))
    if a.grid: torch.save(dict(A=A.cpu(), Am=Am.cpu(), levels=LEV, plants=[NM_[p] for p in ps], prices=G.q.cpu(), years=Y), Q.O / f"own_{a.net}.pt"); print("GRID DONE"); return
    H = 48 if a.smoke else 1440; Grid.LOW = True; R = []          # B
    for p in ps:
        for l in (.5, .95):
            for price in (1000., 3000.):
                t0 = torch.arange(60, T - H - 2, 24 * 9 + 5, device=dv); s0 = t0.repeat(n); r = tr.repeat_interleave(len(t0)); B = len(r); d = torch.full((2 * B,), Q.FIRST + p, device=dv); cp = G.pl.caps[d]; Ch = cp[0, 4].item(); r2, t2 = r.repeat(2), s0.repeat(2); H0 = l * Ch + torch.cat([torch.full((B,), 100., device=dv), torch.full((B,), -100., device=dv)]).double(); o = lambda x: torch.full((2 * B,), float(x), device=dv, dtype=torch.float64)
                s = dict(E=.5 * cp[:, 3], H=H0.clamp(max=Ch), m=o(1250), n_on=o(0), n_sb=cp[:, 2].clone(), prod=o(0)); sim = Sim(cp, hard=True); vt = o(price); c = o(0); net0 = slope(G, val(r, d[:B], s0 - 1), cp[:B, 4].float(), torch.full((B,), 100. / Ch, device=dv), torch.full((B,), l, device=dv)); iq = int(price // 1000)
                for i in range(H):
                    t = t2 + i; V = torch.cat([val(r2[z], d[z], t[z]) for z in torch.arange(2 * B, device=dv).split(512)]); w, q = st.cf_wind[r2, t], st.cf_pv[r2, t]; s, e = sim.step(s, G.act(d, s, w, q, V, vt).double(), w.double(), q.double()); c += e["c_run"] + e["c_uns"] + e["c_cold"] - price * e["m_MeOH"] / 1000
                gap = s["H"][:B] - s["H"][B:]; c = c[:B] - c[B:]; dH = (s0 * 0 + 1) * (H0.clamp(max=Ch)[:B] - H0[B:]); end = gap * net0[:, iq].mean(); own = (-c + end) / dH; x = own - net0[:, iq].double(); R.append(dict(p=NM_[p], level=l, price=price, own=own.cpu(), net=net0[:, iq].cpu(), t=s0.cpu(), row=r.cpu(), gap=gap.cpu())); y = torch.stack([x.view(n, -1)[i].mean() for i in range(n)])
                print(f"B {NM_[p]} tank {100 * l:.0f} % price {price:.0f}: net {net0[:, iq].mean():.3f} twins {own.mean():.3f} USD/kg ({100 * (net0[:, iq].mean() / own.mean() - 1):+.1f} %), net - twins {-x.mean():+.3f} +- {y.std() / n ** .5:.3f} over years, tank gap left {gap.abs().mean():.1f} kg | {time.time() - tic:.0f} s", flush=True)
    if not a.smoke: torch.save(dict(A=A.cpu(), levels=LEV, plants=[NM_[p] for p in ps], prices=G.q.cpu(), twins=R, years=Y), Q.O / f"twin_{a.net}.pt")
    print("TWIN DONE")


if __name__ == "__main__": main()
