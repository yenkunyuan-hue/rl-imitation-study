"""Year-end check, N4 on TRAINING years only. look: plants 9 and 15, years that end short by less than 60 t, last 8 weeks. fix: play all five plants with one changed rule for the tonnes owed:
now | tank (after 8760 t are made, owed = hydrogen missing in the tank against its start, in tonnes) | r20, r40 (aim at 8760 t + r)
usage: python -m rl1.yearend look|fix --fold 3 --ck c3N4_u4500"""
import argparse, torch
from . import common as C
from . import params as P
from .common import KEYS, PL, Own, Plants_caps, series, start, train_years
from .fores import play
from .grid import Grid, Plants
from .hist import OUT
from .store import Store

T = 8760


@torch.no_grad()
def run(st, G, val, r, d, own, rule="now", rec=None):
    W, S = st.cf_wind[r, :T], st.cf_pv[r, :T]; H0 = 0.75 * G.pl.caps[d, 4]; add = float(rule[1:]) if rule[0] == "r" else 0.0
    def pick(t, s):
        owed = T + add - s["prod"]
        if rule == "tank": owed = torch.where(s["prod"] >= T, (H0 - s["H"]).clamp(min=0) / P.GAMMA / 1000, owed)
        p = own(t // 24, owed.float()); a = G.act(d, s, W[:, t], S[:, t], val(r, d, t), P.C_SHORT * p).double()
        if rec is not None: sup = W[:, t] * G.pl.caps[d, 0] + S[:, t] * G.pl.caps[d, 1]; use = a[:, 0] * P.M_PEM * G.pl.caps[d, 2] + P.SP_MEOH * a[:, 1] + a[:, 2] * P.C_RATE * G.pl.caps[d, 3] + a[:, 3] * G.pl.caps[d, 2] * P.F_SB * P.M_PEM; rec.append(torch.stack([(T - s["prod"]), P.C_SHORT * p.double(), s["H"] / G.pl.caps[d, 4], a[:, 1], (sup - use).clamp(min=0), sup]).float().cpu())
        return a
    return play(G.pl, d, W, S, start(G.pl.caps[d]), pick)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--fold", type=int, required=True); ap.add_argument("--ck", required=True); a = ap.parse_args(); st = Store("cuda"); dv = st.dev; k = a.fold; G = Grid(Plants(Plants_caps(st)), 48, joint=True); val, ck = C.netval(st, G, a.ck, k); tr = torch.cat([series(st, y) for y in train_years(k)]); t = torch.load(OUT / f"twotables_{a.ck}.pt", map_location=dv); assert torch.equal(t["rows"].to(dv), tr); F, ys = t["now"], t["years"].to(dv)
    ps = [9, 15] if a.cmd == "look" else list(PL); R = {}
    for rule in (("now",) if a.cmd == "look" else ("now", "tank", "r20", "r40")):
        out, recs = [], []
        for p in ps: rec = [] if a.cmd == "look" else None; pos = torch.full((len(tr),), PL.index(p), device=dv); out.append({q: v.cpu() for q, v in run(st, G, val, tr, torch.full((len(tr),), p, device=dv), Own(F, ys, pos, st.source_year[tr]), rule, rec).items() if q in KEYS}); recs.append(torch.stack(rec) if rec else None)
        R[rule] = {q: torch.stack([o[q] for o in out]).double() for q in KEYS}; Y = ys.cpu()
        if a.cmd == "look":
            v = R[rule]; m = -v["dH"] / P.GAMMA / 1000; sh, bill = (T - v["made"]).clamp(min=0), None; net = (T - v["made"] + m).clamp(min=0); bill = net - sh; print(f"fold {k}: {[(p, round((net[i] > 0.5).double().mean().item(), 2), round(((net[i] > .5) & (net[i] < 60)).double().mean().item(), 2)) for i, p in enumerate(ps)]} = plant, share of the {len(tr)} training runs billed for missing tonnes, of these under 60 t"); W8 = 56 * 24; n = 0; tot = {"(b) made, only the tank is billed": 0, "not made": 0}
            for i, p in enumerate(ps): b = net[i][(net[i] > 0.5)]; print(f"plant {p}: mean cost of all billed tonnes {net[i].mean() * 5000 / T:.2f} USD/t, of it the tank's part {bill[i].mean() * 5000 / T:.2f}; runs that made 8760 but are billed {int(((sh[i] < .5) & (net[i] > .5)).sum())}, runs that did not make it {int((sh[i] >= .5).sum())}")
            for i, p in enumerate(ps):
                for j in torch.nonzero((net[i] > 0.5) & (net[i] < 60)).flatten().tolist():
                    if n >= 10 * (i + 1): break
                    n += 1; x = recs[i][-W8:, :, j]; w = x.view(8, 168, 6); print(f" plant {p} year {int(Y[j])}{' real' if bool(st.is_real[tr[j]]) else ''}: not made {sh[i, j]:.1f} t, billed for the tank {bill[i, j]:.1f} t, tank at the end {R[rule]['dH'][i, j] / G.pl.caps[p, 4].item() + .75:.2f}\n    owed at the start of the week " + " ".join(f"{q:6.0f}" for q in w[:, 0, 0].tolist()) + "\n    price, mean                   " + " ".join(f"{q:6.0f}" for q in w[:, :, 1].mean(1).tolist()) + "\n    tank, mean share              " + " ".join(f"{q:6.2f}" for q in w[:, :, 2].mean(1).tolist()) + "\n    load, mean kg/h               " + " ".join(f"{q:6.0f}" for q in w[:, :, 3].mean(1).tolist()) + "\n    spilled, share of the supply  " + " ".join(f"{q:6.2f}" for q in (w[:, :, 4].sum(1) / w[:, :, 5].sum(1)).tolist()) + "\n    supply, mean MW               " + " ".join(f"{q:6.1f}" for q in w[:, :, 5].mean(1).tolist()), flush=True)
                if n >= 10 and i == 0: n = 10
        else:
            z = R[rule]["settled"] - R["now"]["settled"]; u = torch.unique(Y); by = torch.stack([z[:, Y == q].mean(1) for q in u], 1); print(f"fold {k} {rule}: settled {R[rule]['settled'].mean():.1f}, minus now {z.mean():+.2f} +- {by.mean(0).std() / len(u) ** .5:.2f} over {len(u)} years | by plant {[(p, round(by[i].mean().item(), 2), round((by[i].std() / len(u) ** .5).item(), 2)) for i, p in enumerate(ps)]} | missing t {R[rule]['short'].mean() * 1.752:.1f} made {R[rule]['made'].mean():.0f} unserved MWh {R[rule]['uns'].mean() * 4.38:.2f}", flush=True)
    torch.save(dict(rows=tr.cpu(), res=R), OUT / f"yearend_{a.cmd}_{a.ck}.pt")


if __name__ == "__main__":
    main()
