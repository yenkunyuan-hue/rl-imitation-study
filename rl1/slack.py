"""Plants 9 and 15 (tonne price near 0 once 8760 t are sure) in long calms, TRAINING years only: is hydrogen worth too little to N4? N4 plays all training series of the fold; slope of N4's value per kg of tank at every state, against the slope of the foresight sweep of the same series at 97 USD/t at the same state and hour, and one hour log.
usage: python -m rl1.slack --fold 3 --ck c3N4_u4500"""
import argparse, torch
from . import common as C, params as P
from .common import PL, Own, Plants_caps, series, start, train_years
from .fores import endv, play, start_value
from .grid import Grid, Plants
from .hist import OUT
from .store import Store

T = 8760


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--fold", type=int, default=3); ap.add_argument("--ck", required=True); a = ap.parse_args(); st = Store("cuda"); dv = st.dev; k = a.fold; G = Grid(Plants(Plants_caps(st)), 48, joint=True); val, _ = C.netval(st, G, a.ck, k); tr = torch.cat([series(st, y) for y in train_years(k)]); z = torch.load(OUT / f"twotables_{a.ck}.pt", map_location=dv); F, ys = z["now"], z["years"]; cal = torch.load(OUT / "common_calm.pt"); rows = cal["rows"].tolist()
    keep = [(p, int(r)) for p in (9, 15) for r in tr if cal["calm"][PL.index(p), rows.index(int(r))] > 100]; d = torch.tensor([p for p, _ in keep], device=dv); r = torch.tensor([q for _, q in keep], device=dv); print(f"fold {k}: {len(keep)} training runs of plants 9 and 15 with a calm over 100 h"); own = Own(F, ys, torch.tensor([PL.index(p) for p, _ in keep], device=dv), st.source_year[r]); W, S = st.cf_wind[r, :T], st.cf_pv[r, :T]; cp = G.pl.caps[d]; L = []; q6 = G.q
    def slope(V, H, m, A): e = 0.02 * cp[:, 4]; hi, lo = (H + e).clamp(max=cp[:, 4]), (H - e).clamp(min=0); f = lambda h: start_value(G, V, h, m, A, G.pl, d); return (f(lo) - f(hi)) / (hi - lo)[:, None]
    def pick(t, s):
        vt = P.C_SHORT * own(t // 24, (T - s["prod"]).float()); V = val(r, d, t); sl = slope(V, s["H"], s["m"], s["n_on"] + s["n_sb"]); i = torch.bucketize(vt.contiguous(), q6[1:-1].contiguous()); u = ((vt - q6[i]) / (q6[i + 1] - q6[i])).clamp(0, 1); j = torch.arange(len(r), device=dv); v = sl[j, i] * (1 - u) + sl[j, i + 1] * u; act = G.act(d, s, W[:, t], S[:, t], V, vt).double(); L.append(torch.stack([s["H"], s["m"], s["n_on"] + s["n_sb"], vt.double(), v, act[:, 1], s["E"] / cp[:, 3], s["prod"]]).cpu()); return act
    from . import fores
    fores.REC = R = []; o = play(G.pl, d, W, S, start(cp), pick); L = torch.stack(L, 2); uns = torch.stack([x[2] for x in R], 1); fores.REC = None                                                          # uns: MWh of the hour not served
    q = torch.full((len(r), 1), 97.0, device=dv); V = endv(G, G.pl, d, start(cp)["H"], q); J = torch.zeros(len(r), T); g = lambda t: [L[i, :, t].to(dv) for i in (0, 1, 2)]
    for t in range(T - 1, -1, -1): J[:, t] = slope(V, *g(t))[:, 0].float().cpu(); V = G.backup(d, W[:, t], S[:, t], V, q); V = V - V[:, :1, :1, :1]
    H, vt, v, load = L[0] / cp[:, 4:5].cpu(), L[3], L[4], L[5]; sup = (W * cp[:, :1] + S * cp[:, 1:2]).float().cpu(); us = uns.sum(1); un = uns.max().item(); print("unserved MWh per run: mean", round(us.mean().item() , 1), "largest", [round(x, 1) for x in us.sort(descending=True).values[:6].tolist()], "largest hour", round(un, 2)); f48 = torch.stack([(uns.cumsum(1)[:, min(i + 72, T - 1)] - uns.cumsum(1)[:, i]) for i in range(0, T, 6)], 1)
    for nm, k_ in (("tonne price below 100", vt < 100), ("100 to 1000", (vt >= 100) & (vt < 1000)), ("above 1000", vt >= 1000)):
        print(f"{nm}: {k_.double().mean() * 100:.0f} % of the hours, {uns[k_].sum() / uns.sum() * 100:.0f} % of the unserved energy. By tank: share of hours | N4 USD/kg mean (median) | foresight at 97 USD/t mean | load kg/h | unserved in the next 72 h, MWh")
        for lo, hi in ((0, .05), (.05, .1), (.1, .2), (.2, .4), (.4, .7), (.7, 1.01)):
            i = k_ & (H >= lo) & (H < hi); print(f"   {lo:.2f}-{hi:.2f}: {i.double().mean() * 100:5.1f} % | {v[i].mean():6.1f} ({v[i].median():5.1f}) | {J[i].mean():6.1f} | {load[i].mean():6.0f} | {f48[i[:, ::6]].mean():.2f}") if i.any() else None
    i = int(us.argmax()); c = uns[i]; t1 = int((c.cumsum(0) >= c.sum() * 0.5).nonzero()[0]); print(f"\nrun with the most unserved energy: plant {int(d[i])}, source year {int(st.source_year[r[i]])}, {'real' if st.is_real[r[i]] else 'sibling'}, {us[i]:.0f} MWh; around hour {t1}, every 4 h\n hour | supply MW | tank % | battery % | load kg/h | tonnes made | tonne price | N4 USD/kg | foresight USD/kg | unserved MWh of the 4 h")
    for t in range(max(0, t1 - 140), min(T, t1 + 60), 4): print(f" {t:5d} | {sup[i, t:t + 4].mean():6.1f} | {100 * H[i, t]:5.1f} | {100 * L[6, i, t]:4.0f} | {load[i, t]:6.0f} | {L[7, i, t]:6.0f} | {vt[i, t]:6.0f} | {v[i, t]:6.1f} | {J[i, t]:6.1f} | {c[t:t + 4].sum():.2f}")


if __name__ == "__main__": main()
