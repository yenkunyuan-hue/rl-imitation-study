"""After batch 27 (order of the design): value of hydrogen near a full tank. Ew's slope over the tank against the slope of the teacher's backward sweep (knows the year), both at the same fixed tonne price, averaged over Ew's training years (real series only), by month. Nothing is changed or chosen here.
python -m rl1.design.slope --fold 2 [--T 8760] -> out/design/slope_{fold}.pt: ew, teacher [plant, month, tank level, load (low, full), price] in USD per kg"""
import argparse, time, torch
from . import plants as Q
Q.install()
from .. import common as C, params as P
from ..common import start as start_state
from ..fores import endv
from ..grid import Grid, Plants
from ..p15 import STOP
from ..store import Store
from ..gapmap.wide import years
LEV = (.25, .5, .75, .95); PS = [131, 132, 133, 157, 128]; EVERY = 3
with torch.no_grad():
    ap = argparse.ArgumentParser(); ap.add_argument("--fold", type=int, required=True); ap.add_argument("--T", type=int, default=8760); ap.add_argument("--net", default="Ew"); a = ap.parse_args(); k = a.fold; tic = time.time(); st = Store("cuda"); dv = st.dev; G = Grid(Plants(Q.caps(st)), 48, joint=True); val, ck = C.netval(st, G, f"c{k}{a.net}_u{STOP[k]}", k); Y = years(k); assert sorted(int(y) for y in ck["years"].split(",")) == Y
    tr = torch.cat([C.series(st, y, 0)[:1] for y in Y]); assert st.is_real[tr].all(); n = len(tr); f = G.f.double()
    def slope(V, Ch):          # V [B,nH,NM,NA,q] -> [B,level,2,q], USD per kg gained by one more kg in the tank (all modules warm)
        o = []
        for l in LEV:
            v = []
            for x in (l - .05, min(1., l + .05)): i = int((torch.searchsorted(f, torch.tensor(x, device=dv, dtype=f.dtype)) - 1).clamp(0, len(f) - 2)); u = float((x - f[i]) / (f[i + 1] - f[i])); v.append((V[:, i] * (1 - u) + V[:, i + 1] * u)[:, [0, -1], -1])
            o.append((v[0] - v[1]) / (.1 * Ch[:, None, None]))
        return torch.stack(o, 1)
    E, F, N = [torch.zeros(len(PS), 12, len(LEV), 2, G.nq, device=dv, dtype=torch.float64) for _ in range(3)]
    for a_, p in enumerate(PS):
        d = torch.full((n,), Q.FIRST + p, device=dv); caps = G.pl.caps[d]; Ch = caps[:, 4].float(); qb = G.q.float()[None].expand(n, -1); V = endv(G, G.pl, d, start_state(caps)["H"], qb)
        for t in range(a.T - 1, -1, -1):
            if t % EVERY == 0 and t >= 48: m = st.month[tr, t].long(); F[a_].index_add_(0, m, slope(V, Ch).double()); E[a_].index_add_(0, m, slope(val(tr, d, t), Ch).double()); N[a_].index_add_(0, m, torch.ones((n,) + N.shape[2:], device=dv, dtype=torch.float64))
            V = G.backup(d, st.cf_wind[tr, t], st.cf_pv[tr, t], V, qb); V = V - V[:, :1, :1, :1]
        print("plant", p, f"{time.time() - tic:.0f} s", flush=True)
    E, F = (E / N).cpu(), (F / N).cpu(); 
    if a.T == 8760: torch.save(dict(ew=E, teacher=F, plants=PS, levels=LEV, prices=G.q.cpu(), years=Y), Q.O / (f"slope_{k}.pt" if a.net == "Ew" else f"slope_{a.net}_{k}.pt"))
    print("prices", G.q.tolist(), "years", Y)
    for a_, p in enumerate(PS):
        for q in range(G.nq): print(f"position {p} tonne price {G.q[q].item():.0f}, full load: " + " | ".join(f"tank {int(100 * l)} %: Ew {E[a_, :, j, 1, q].nanmean():.3f} teacher {F[a_, :, j, 1, q].nanmean():.3f}" for j, l in enumerate(LEV)))
        for q in range(G.nq): print(f"   95 %, price {G.q[q].item():.0f}, by month Ew - teacher: " + " ".join(f"{v:+.3f}" for v in (E - F)[a_, :, 3, 1, q].tolist()))
    print("SLOPE DONE")
