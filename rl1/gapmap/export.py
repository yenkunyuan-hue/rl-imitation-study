"""Batch 23, files for the LP side. P15=p15wh3_b100 python -m rl1.gapmap.export --fold 2 [--train]
withheld years: one file per fold, year, base plant (axis 'plant' = wind+PV x .9, 1, 1.1: the choice of the 17 courses depends only on wind and PV, so tank, battery and module changes read x 1); training years: mean_wind, mean_sun; real wind and sun once per fold; plants.csv"""
import argparse, hashlib, os
import numpy as np, torch
from .. import params as P
from . import plants as Q
Q.install()
from ..common import FOLD, train_years
from ..fuse import chosen
from ..p15 import HELD15, PO, World
O = P.ROOT / "out" / "share" / "gapmap"; O.mkdir(parents=True, exist_ok=True); TAG = PO.name.split("_")[1]


def save(name, **o):
    f = O / name; g = O / (name + ".part.npz"); np.savez_compressed(g, **o); z = np.load(g); assert all((z[q] == np.asarray(v)).all() for q, v in o.items()); os.rename(g, f); s = f"{name} {f.stat().st_size} {hashlib.sha256(f.read_bytes()).hexdigest()}"; print(s, flush=True); open(O / f"sums_{TAG}_fold{a.fold}{'_train' if a.train else ''}.txt", "a").write(s + "\n")


@torch.no_grad()
def main():
    k = a.fold; H = list(HELD15[k]); tr = [y for y in train_years(k) if y not in H] + [2001, 2003, 2004]; assert not set(tr) & (set(H) | set(FOLD[k])); ys = tr if a.train else H; W = World(k, only=ys); dv = W.dv; st = W.st; f8 = lambda x: (x * 250).round().byte().cpu().numpy(); T = torch.arange(8760, device=dv); par = [n for n in range(len(Q.LIST)) if Q.LIST[n][1] == "wind+PV"]
    if TAG == "b100" and not a.train: al = H + tr; r = torch.stack([W.row[W.years.index(y)] for y in al]); save(f"real_weather_fold{k}.npz", wind=st.cf_wind[r, :8760].float().cpu().numpy(), sun=st.cf_pv[r, :8760].float().cpu().numpy(), years=np.array(al), withheld=np.array(H), training=np.array(tr), left_out_exam=np.array(FOLD[k]))
    for yy in ys:
        i = W.years.index(yy)
        if a.train:
            q = [chosen(W, torch.full((len(t),), i, device=dv), t, torch.zeros(len(t), dtype=torch.long, device=dv), 256) for t in T.split(64)]; save(f"means_w3_{TAG}_fold{k}_{yy}.npz", mean_wind=f8(torch.cat([v[0].mean(1) for v in q])), mean_sun=f8(torch.cat([v[1].mean(1) for v in q])), issue_hour=np.arange(8760), lead_hours=np.arange(1, 73), scale=250); continue
        for b in Q.BASE:
            pt = torch.tensor([Q.ROW[Q.LIST.index((b, "wind+PV", .9))], b, Q.ROW[Q.LIST.index((b, "wind+PV", 1.1))]], device=dv); o = [[], [], [], [], []]
            for t in T.split(48): n = len(t); y = torch.full((3 * n,), i, device=dv); tt = t.repeat_interleave(3); dd = pt.repeat(n); w, s, wt = chosen(W, y, tt, dd, 17); mw, ms, _ = chosen(W, y, tt, dd, 256); [z.append(v.view((n, 3) + v.shape[1:])) for z, v in zip(o, (w, s, wt, mw.mean(1), ms.mean(1)))]
            w, s, wt, mw, ms = [torch.cat(z) for z in o]
            for h, c in ((1, slice(0, 4380)), (2, slice(4380, 8760))): save(f"courses17_w3_{TAG}_fold{k}_{yy}_plant{b}_h{h}.npz", wind=f8(w[c]), sun=f8(s[c]), weight=wt[c].float().cpu().numpy(), mean_wind=f8(mw[c]), mean_sun=f8(ms[c]), issue_hour=np.arange(8760)[c], lead_hours=np.arange(1, 73), plant=b, wind_pv_factor=np.array([.9, 1., 1.1]), scale=250, axes=np.array(["issue", "wind_pv_factor", "course", "lead"]))
    if TAG == "b100" and k == 2 and not a.train:
        c = W.cap.cpu().tolist(); L = ["number,row,name,base,changed,factor_or_step,wind_MW,pv_MW,modules,battery_MWh,tank_kg,tank_days_of_minimum_load"]
        for i, (b, q, f) in enumerate(Q.LIST): v = c[Q.ROW[i]]; L.append(",".join(str(x) for x in (i, Q.ROW[i], Q.NAME[i], b, q or "", "" if f is None else f, *[repr(round(x, 6)) for x in v], round(v[4] / (P.M_MIN * P.GAMMA * 24), 3))))
        (O / "plants30.csv").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__": ap = argparse.ArgumentParser(); ap.add_argument("--fold", type=int, required=True); ap.add_argument("--train", action="store_true"); a = ap.parse_args(); main()
