"""Section D of batch 16: how much is left for ANY method with our information. Backward sweep with the weather known, but every step pays for what it learns ahead of time (Brown, Smith, Sun 2010):
  L(before hour t) = min over a of cost + L'(s'),  L'(s') = L(s') - [U(s'; true hour t+1) - sum w_k U(s'; hour t+1 of course k)],  U(s'; x) = min over a of cost of hour t+1 with weather x + V(s''; past with x),
V = the frozen value network E in both terms, courses = the 17 of S1-min (GMcf, issued every 3 h, the hours since the issue known). The bracket has mean 0 for every method that does not look ahead, IF the courses are honest: this is checked by its mean along S1-min's own states (--states).
Tonne price: six fixed prices (nodes of E). For each plant the price with the highest mean over the years = lower bound with a price that knows nothing; the highest per year = with a price that knows the year.
The bracket may be multiplied by any fixed number: LAM = 0 (plain foresight) .. 1, the highest mean is the best bound (E is only a rough V, so 1 need not be best).
Both sweeps are on the grid without battery state, as foresight; so only the DIFFERENCE penalised - plain is used: it is added to the played cost of foresight.
usage: python -m rl1.floor run --fold 2 | table"""
import argparse, time
import numpy as np
import torch
from . import params as P
from .common import FOLD, PL, Plants_caps, series, start
from .fast import hours as hours_, least1
from .fores import endv, start_value
from .gap import STOP
from .grid import Grid, Plants
from .hist import OUT
from .outlook import OUT as OO
from .qpred import window_of
from .store import Store
from .vnet import VNet

T = 8760; GO = P.ROOT / "out" / "gap"; REF = 24; LAM = (0.0, 0.03, 0.1, 0.25, 0.5, 1.0)


@torch.no_grad()
def run(a):
    st = Store("cuda"); dv = st.dev; k = a.fold; G = Grid(Plants(Plants_caps(st)), 48, joint=True); ck = torch.load(OUT / f"c{k}E_u{STOP[k]}.pt", map_location=dv); assert not set(int(y) for y in ck["years"].split(",")) & set(FOLD[k]); net = VNet(G, ck["model"]["cmu"], ck["model"]["csd"], False, 0).to(dv).eval(); net.load_state_dict(ck["model"]); q = G.q.float(); nq = len(q); n = len(FOLD[k]); te = torch.cat([series(st, y)[:1] for y in FOLD[k]]); d = torch.tensor(PL, device=dv).repeat_interleave(n); r = te.repeat(5); B = len(r); cap = G.pl.caps.float()[d]; H = T if not a.smoke else 480
    z = [np.load(OO / f"courses17_GMcf_{y}.npz") for y in FOLD[k]]; w17, s17 = [torch.stack([torch.from_numpy(o[m][:, i, :, :3]) for i in range(5) for o in z]).to(dv).float() / 250 for m in ("wind", "sun")]; wt = torch.from_numpy(z[0]["weight"]).to(dv).float(); K = w17.shape[2]
    s0 = start(G.pl.caps[d]); qb = q[None].expand(B, -1); V0 = endv(G, G.pl, d, s0["H"], qb); L = [V0.clone() for _ in LAM]; oL = [torch.zeros(B, nq, device=dv, dtype=torch.float64) for _ in LAM]; D18 = d.repeat_interleave(K + 1); ix = torch.arange(-46, 2, device=dv); tic = time.time(); path = torch.load(GO / f"S1min_{k}.pt") if a.states and (GO / f"S1min_{k}.pt").exists() else None; pen = torch.zeros(B, nq, device=dv, dtype=torch.float64)
    def back(h, V, off):
        V = torch.stack([least1(G, h, V[..., j], q[j].expand(len(V))) for j in range(nq)], -1); c = V[:, 0, 0, 0].clone(); return V - c[:, None, None, None], off + c.double()
    for t in range(H - 1, -1, -1):
        if t < H - 1:
            i = (t + ix) % T; W, S = [x[r[:, None], i[None]].float()[:, None].expand(-1, K + 1, -1).clone() for x in (st.cf_wind, st.cf_pv)]; W[:, 1:, -1], S[:, 1:, -1] = w17[:, t // 3, :, t % 3], s17[:, t // 3, :, t % 3]; W, S = W.flatten(0, 1), S.flatten(0, 1); e = torch.full((B * (K + 1),), t + 1, device=dv); rr = r.repeat_interleave(K + 1); V = net(window_of(W, S, st.hod[rr, e], st.doy[rr, e]), cap.repeat_interleave(K + 1, 0)); h = hours_(G, D18, W[:, -1], S[:, -1]); U = torch.stack([least1(G, h, V[..., j], q[j].expand(len(V))) for j in range(nq)], -1); U = (U - U[:, REF:REF + 1, 2:3, 2:3]).view((B, K + 1) + U.shape[1:]); Z = U[:, 0] - (U[:, 1:] * wt.view(1, K, 1, 1, 1, 1)).sum(1); L = [x - m * Z for x, m in zip(L, LAM)]
            if path is not None: pen += start_value(G, Z, path["H"][:, t].to(dv), path["m"][:, t].to(dv), path["A"][:, t].to(dv), G.pl, d)
        h = hours_(G, d, st.cf_wind[r, t].float(), st.cf_pv[r, t].float()); L, oL = [list(x) for x in zip(*[back(h, x, y) for x, y in zip(L, oL)])]
        if t % 1460 == 0: print(f"   fold {k}: hour {t}, {time.time() - tic:.0f} s", flush=True)
    v = lambda V, off: ((start_value(G, V, s0["H"], s0["m"], s0["n_on"] + s0["n_sb"], G.pl, d) + off + H * q.double()) / H).cpu(); o = dict(all=torch.stack([v(x, y) for x, y in zip(L, oL)], -1), path=(pen / H).cpu(), q=q.cpu()); None if a.smoke else torch.save(o, GO / f"floor_{k}.pt"); print(f"fold {k}: dual value USD/t by price {q.tolist()}: by strength of the bracket {dict(zip(LAM, [[round(x, 1) for x in y] for y in o['all'].mean(0).T.tolist()]))} | mean of the bracket along S1-min {[round(x, 2) for x in o['path'].mean(0).tolist()]}", flush=True)


def table(a):
    Fo = [k for k in FOLD if (GO / f"floor_{k}.pt").exists()]; X = {k: torch.load(GO / f"floor_{k}.pt") for k in Fo}; f = lambda n: torch.cat([X[k][n].view((5, len(FOLD[k])) + X[k][n].shape[1:]) for k in Fo], 1); Y = [y for k in Fo for y in FOLD[k]]; A, q = f("all"), X[Fo[0]]["q"]; se = lambda v: f"{v.mean():.2f} +- {v.mean(0).std() / len(Y) ** .5:.2f}"; print("folds", Fo, len(Y), "years; USD/t, mean over the plants and years; price of the year / one price per plant"); u = A[..., 0].max(2).values
    for i, m in enumerate(LAM): p = A[..., i]; one = torch.stack([p[j][:, p[j].mean(0).argmax()] for j in range(5)]); yr = p.max(2).values; print(f"bracket x {m}: {se(yr)} / {se(one)} | above known weather: {se(yr - u)} / {se(one - u)} | by plant {[round(v, 1) for v in (yr - u).mean(1).tolist()]} by year {dict(zip(Y, [round(v, 1) for v in (yr - u).mean(0).tolist()]))}")
    j = A[..., 0].argmax(2, keepdim=True); print("mean of the bracket along S1-min's states (0 if the courses are honest), at the price of the year:", se(f("path").gather(2, j)[..., 0]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--fold", type=int, default=2); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--states", action="store_true"); a = ap.parse_args(); dict(run=run, table=table)[a.cmd](a)
