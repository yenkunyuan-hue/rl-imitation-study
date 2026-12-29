"""Batch 7: is a plant chosen with a known future worse to run? Choice on 5 train years only (2005/09/12/17/20), frozen; then the picks are operated by E, G6 and
the foresight sweep on 2021-2023 and on the 9 other real train years. Second part: plant 214 with 1.2 / 1.45 / 1.7 / 2.0 x the sun of design 0, foresight, the 5 years.
E's pick: all 543 plants on the 5 years. Foresight's pick: the 74 plants of round 2 (preselected by E on all 14 years and by foresight on 2010 / 2012).
Picks: best 3 of each list, the frozen 214 and 337, plant 1, design 0 (reference).
usage: python -m rl1.pick --stage ops | sun | table [--smoke]"""
import argparse

import torch

from . import params as P
P.N_MAX = 16
from .store import Store, D0
from .grid import Grid, Plants
from .fores import foresight
from .hist import OUT
from .vnet import VNet, new_plants
from .g2 import COST, KEEP, fixed, start, grid_run

Y5 = (2005, 2009, 2012, 2017, 2020)
SUN = (1.2, 1.45, 1.7, 2.0)


def invest(c):
    k = COST; return c[:, 0] * k["wind"] + c[:, 1] * k["pv"] + c[:, 2] * P.M_PEM * k["pem"] + c[:, 3] * k["bess"] + c[:, 4] * k["h2"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", default="ops"); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args(); dev = "cuda"; st = Store(dev); sy = st.source_year
    first = torch.stack([torch.nonzero(st.design == x).flatten()[0] for x in torch.unique(st.design)]); old = st.caps64[first]; caps = torch.cat([old, new_plants(512, torch.Generator(device=dev).manual_seed(1), dev)]); d0 = torch.tensor(D0, device=dev, dtype=torch.float64)
    R = torch.load(OUT / "g2_E_joint_snap_E.pt", weights_only=False); assert (R["caps"] - caps.cpu()).abs().max() < 1e-9
    v = caps[214].repeat(len(SUN), 1); v[:, 1] = torch.tensor(SUN, device=dev, dtype=torch.float64) * d0[1]; n0 = len(caps); caps = torch.cat([caps, v]); fx = (fixed(caps) / 8760).cpu()
    G = Grid(Plants(caps), 48, joint=True); real = torch.nonzero(st.is_real & ~st.is_val).flatten(); real = real[sy[real].argsort()]; ry = sy[real].tolist(); assert 2014 not in ry and 2015 not in ry; assert ry == R["years"].tolist()
    va = torch.nonzero(st.is_val).flatten(); vr = torch.stack([va[sy[va] == y][0] for y in (2021, 2022, 2023)]); i5 = torch.tensor([ry.index(y) for y in Y5]); i9 = torch.tensor([i for i, y in enumerate(ry) if y not in Y5])
    L = [torch.load(f, weights_only=False) for f in sorted(OUT.glob("g2_fore2_*of8.pt"))]; q = torch.cat([x["plants"] for x in L]); t2 = fx[q] + torch.cat([x["res"]["settled"] for x in L]).mean(1); e5 = fx[:n0] + R["own"]["settled"][:, i5].mean(1)
    eb, fb = e5.argsort()[:3].tolist(), q[t2.argsort()[:3]].tolist(); pk = list(dict.fromkeys(eb + fb + [214, 337, 1, 0])); size = lambda x: " ".join(f"{z:.2f}" for z in (caps[x] / d0).tolist())
    print("chosen on", Y5, "| E, all 543 plants:", [(x, round(e5[x].item(), 1)) for x in eb], "| foresight, 74 plants:", [(x, round(t2[(q == x).nonzero().item()].item(), 1)) for x in fb], "| picks", pk, flush=True)
    p = torch.tensor(pk, device=dev); ys = torch.cat([vr, real[i9.to(dev)]])
    def fore(pl, yr):
        d, r = pl.repeat_interleave(len(yr)), yr.repeat(len(pl)); out = []
        if a.smoke: d, r = d[:4], r[:4]
        for x in torch.arange(len(d), device=dev).split(48):
            T = 720 if a.smoke else 8760; o = foresight(G, G.pl, d[x], st.cf_wind[r[x], :T], st.cf_pv[r[x], :T], start(caps[d[x]])); out.append({k: z.cpu() for k, z in o.items()}); torch.cuda.empty_cache(); print(f"   foresight {int(x[-1]) + 1} of {len(d)}", flush=True)
        return {k: torch.cat([o[k] for o in out]).view(-1, 1 if a.smoke else len(yr)) for k in out[0]}
    if a.stage == "sun":
        o = fore(torch.arange(n0, n0 + len(SUN), device=dev), real[i5.to(dev)])
        if a.smoke: return
        torch.save(dict(sun=SUN, fixed=fx[n0:], res=o), OUT / "pick_sun.pt")
        for i, s in enumerate(SUN): print(f"plant 214 with sun {s:.2f} x design 0: total {fx[n0 + i] + o['settled'][i].mean():.1f} = fixed {fx[n0 + i]:.1f} + operating {o['settled'][i].mean():.1f} (by year {[round(z, 1) for z in o['settled'][i].tolist()]}), shortage {o['short'][i].mean():.1f}")
        return
    if a.stage == "ops":
        res = {}
        for nm in ("E_joint_snap", "G6_policy"):
            ck = torch.load(OUT / f"{nm}.pt", map_location=dev); net = VNet(G, ck["model"]["cmu"], ck["model"]["csd"]).to(dev); net.load_state_dict({k: z for k, z in ck["model"].items() if k in net.state_dict()}); net.eval(); print(nm, "update", ck["u"], flush=True); yi = torch.arange(len(real), device=dev); T = 720 if a.smoke else 8760
            r1 = grid_run(st, G, net, p, real, None, yi, T=T); F1 = r1["F"].to(dev); r2 = grid_run(st, G, net, p, real, F1, yi, T=T)          # same two passes as the search
            if a.smoke: continue
            r3 = grid_run(st, G, net, p, vr, r2["F"].to(dev) if nm != "E_joint_snap" else R["own"]["F"][p.cpu()].to(dev), torch.full((3,), -1, device=dev)); res[nm] = {k: torch.cat([r3[k], r2[k][:, i9]], 1) for k in KEEP}
            if nm == "E_joint_snap": print("check against the search, largest difference of settled:", round((r2["settled"] - R["own"]["settled"][p.cpu()]).abs().max().item(), 3), flush=True)
        o = fore(p, ys)
        if a.smoke: return
        res["foresight"] = {k: o[k] for k in KEEP}; torch.save(dict(picks=pk, years=sy[ys].cpu(), res=res, fixed=fx[p.cpu()], caps=caps[p].cpu(), eb=eb, fb=fb), OUT / "pick_ops.pt")
    z = torch.load(OUT / "pick_ops.pt", weights_only=False); Y = z["years"].tolist(); pk = z["picks"]; inv = invest(z["caps"].to(dev)).cpu(); eb, fb = z["eb"], z["fb"]
    sets = (("2021-2023", [0, 1, 2]), ("9 other train years", list(range(3, 12))), ("same without 2010 (foresight preselection saw it)", [i for i in range(3, 12) if Y[i] != 2010]))
    print("plant | wind sun modules battery tank / design 0 | investment, M USD | fixed USD/t")
    for i, x in enumerate(pk): print(f"{x:4d} | {size(x)} | {inv[i] / 1e6:.2f} | {z['fixed'][i]:.1f} | {'E pick' if x == eb[0] else 'foresight pick' if x == fb[0] else ''}")
    for nm, o in z["res"].items():
        for s, k in sets:
            print(f"\n{nm}, {s}: plant total settled plain shortage unserved cold starts")
            for i, x in enumerate(pk): print(f"{x:4d} {z['fixed'][i] + o['settled'][i, k].mean():8.1f} {o['settled'][i, k].mean():7.1f} {o['plain'][i, k].mean():7.1f} {o['short'][i, k].mean():7.1f} {o['uns'][i, k].mean():6.1f} {o['cold'][i, k].mean():6.0f}")
            t = z["fixed"][:, None] + o["settled"]; dd = t[pk.index(eb[0])] - t[pk.index(fb[0])]; print(f"E pick {eb[0]} minus foresight pick {fb[0]}: {dd[k].mean():+.1f}, cheaper in {int((dd[k] < 0).sum())} of {len(k)} years: {[(Y[j], round(dd[j].item(), 1)) for j in k]}")


if __name__ == "__main__":
    main()
