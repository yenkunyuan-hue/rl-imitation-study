"""Batch 7, G2: search over plant sizes with one operator for all plants (E or E trained on new sizes), beside the foresight sweep.
Candidates: 512 new plants (each capacity +-50 % of design 0, 7 to 16 modules, seed 1) + the 31 existing ones. Start: tank 75 %, battery 50 %, load 1000 kg/h,
all modules warm. All years cut to 8760 h. Total cost = fixed cost (params.json) / 8760 + settled operating cost.
Price of a tonne online = 5000 x P(short) from the operator's OWN closed-loop years of the same plant: share of the OTHER real train years in which the
production from this day to the end is less than what is still owed (pass 1 uses the old kernel table, normalised so that far plants use the nearest ones).
usage: python -m rl1.g2 --ck TAG --stage E | sib | val | fore1 | fore2 | foreval [--part i/n]   (E: real train years; sib: best 64 on 10 train series per source year; val: best 8 on 2021-2023, report only)"""
import argparse
import json
import time

import torch

from . import params as P
P.N_MAX = 16
from .store import Store, D0
from .grid import Grid, Plants
from .fores import foresight, play
from .hist import OUT
from .qpred import window
from .vnet import VNet, new_plants

COST = json.loads((P.DATA / "params.json").read_text(encoding="utf-8"))["costs"]
KEEP = ("plain", "settled", "made", "short", "uns", "coldc", "run", "cold", "dH")


def fixed(c):
    k = COST; return k["crf"] * (c[:, 0] * k["wind"] + c[:, 1] * k["pv"] + c[:, 2] * P.M_PEM * k["pem"] + c[:, 3] * k["bess"] + c[:, 4] * k["h2"]) + c[:, 0] * k["om_wind"] + c[:, 1] * k["om_pv"]


def start(caps):
    B = len(caps); f = lambda x: torch.full((B,), float(x), device=caps.device, dtype=torch.float64)
    return dict(E=0.5 * caps[:, 3], H=0.75 * caps[:, 4], m=f(1000), n_on=f(0), n_sb=caps[:, 2].clone(), prod=f(0))


class Kernel:
    """old table of the package, weights normalised by the nearest plant"""
    def __init__(self, st, dev):
        from .critic import Year, COUT
        self.y = Year.from_state(st, torch.load(COUT / "year_F0_tb72_600.pt", map_location=dev))

    def __call__(self, caps, day, need):
        y = self.y; d2 = torch.cdist((caps.float() - y.mu) / y.sd, y.z) ** 2; w = torch.exp(-(d2 - d2.min(1, keepdim=True).values) / (2 * y.h ** 2))
        return torch.where(need > 0, (w * (y.F.T[day][None] < need[:, None])).sum(1) / w.sum(1), torch.zeros_like(need))


class Own:
    """F [plant, year, day] = production from that day on; the year being played is left out"""
    def __init__(self, F, d, yi):
        self.F, self.d, self.yi = F, d, yi; self.w = torch.ones(len(d), F.shape[1], device=F.device)
        k = yi >= 0; self.w[torch.nonzero(k).flatten(), yi[k]] = 0.0

    def __call__(self, caps, day, need):
        return torch.where(need > 0, (self.w * (self.F[self.d, :, day] < need[:, None])).sum(1) / self.w.sum(1), torch.zeros_like(need))


@torch.no_grad()
def operate(st, G, net, r, d, psh, T=8760):
    """weather of the runs r, plants d -> annual results, production before every day"""
    pl = G.pl; cp = pl.caps[d]; W, S = st.cf_wind[r, :T], st.cf_pv[r, :T]; cum = torch.zeros(len(r), T // 24 + 1, device=st.dev)
    def pick(t, s):
        if t % 24 == 0: cum[:, t // 24] = (s["prod"]).float()
        need = (T - s["prod"]).float(); vt = P.C_SHORT * psh(cp, t // 24, need); tt = torch.full((len(r),), t, device=st.dev)
        return G.act(d, s, W[:, t], S[:, t], net(window(st, r, tt), cp.float()), vt).double()
    o = play(pl, d, W, S, start(cp), pick); cum[:, -1] = o["made"].float(); o["F"] = o["made"].float()[:, None] - cum; return o


def grid_run(st, G, net, plants, years, F, own_years, B=512, T=8760):
    """all plants x all weather runs; own_years: index of the weather run in F's year axis (-1 = not among them)"""
    D, Y = len(plants), len(years); d = plants.repeat_interleave(Y); r = years.repeat(D); yi = own_years.repeat(D); pos = torch.arange(D, device=st.dev).repeat_interleave(Y); out = []
    ker = Kernel(st, st.dev) if F is None else None; tic = time.time()
    for k, x in enumerate(torch.arange(D * Y, device=st.dev).split(B)):
        o = operate(st, G, net, r[x], d[x], ker if F is None else Own(F, pos[x], yi[x]), T); out.append({q: o[q].cpu() for q in KEEP + ("F",)})
        print(f"   {'pass 1' if F is None else 'own table'}: {int(x[-1]) + 1} of {D * Y} plant-years, {time.time() - tic:.0f} s, settled {o['settled'].mean():.1f} cold {o['cold'].mean():.0f}", flush=True)
    return {q: torch.cat([o[q] for o in out]).view((D, Y) + out[0][q].shape[1:]) for q in out[0]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ck", default="E_joint_snap"); ap.add_argument("--stage", default="E"); ap.add_argument("--part", default="0/1"); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--n", type=int, default=512)
    a = ap.parse_args(); dev = "cuda"; st = Store(dev); sy = st.source_year; T = 720 if a.smoke else 8760
    first = torch.stack([torch.nonzero(st.design == x).flatten()[0] for x in torch.unique(st.design)]); old = st.caps64[first]; caps = torch.cat([old, new_plants(a.n if not a.smoke else 9, torch.Generator(device=dev).manual_seed(1), dev)])
    fx = fixed(caps) / 8760; print(f"fixed cost of the 31 plants against the dataset: largest relative difference {((fx[:31] * 8760) / st.fixed[first] - 1).abs().max():.2e}"); assert ((fx[:31] * 8760) / st.fixed[first] - 1).abs().max() < 1e-3
    G = Grid(Plants(caps), 48, joint=True); real = torch.nonzero(st.is_real & ~st.is_val).flatten(); real = real[sy[real].argsort()]; assert not ((sy[real] == 2014) | (sy[real] == 2015)).any(); ny = len(real); allp = torch.arange(len(caps), device=dev); f = OUT / f"g2_{a.ck}_E.pt"
    if a.stage not in ("fore1", "fore2"):
        ck = torch.load(OUT / f"{a.ck}.pt", map_location=dev); net = VNet(G, ck["model"]["cmu"], ck["model"]["csd"]).to(dev); net.load_state_dict({k: v for k, v in ck["model"].items() if k in net.state_dict()}); net.eval(); print(a.ck, "update", ck["u"], len(caps), "plants,", ny, "real train years", sy[real].tolist(), flush=True)
    if a.stage == "E":
        p = allp if not a.smoke else allp[-12:]; yi = torch.arange(ny, device=dev); r1 = grid_run(st, G, net, p, real, None, yi, T=T); r2 = grid_run(st, G, net, p, real, r1["F"].to(dev), yi, T=T)
        if a.smoke: return
        tot = fx.cpu() + r2["settled"].mean(1); torch.save(dict(caps=caps.cpu(), fixed=fx.cpu(), years=sy[real].cpu(), pass1=r1, own=r2, total=tot), f); k = tot.argsort()
        print("pass 1 settled", round(r1["settled"].mean().item(), 1), "own table", round(r2["settled"].mean().item(), 1), "| 31 existing plants", round(r1["settled"][:31].mean().item(), 1), round(r2["settled"][:31].mean().item(), 1))
        for i in k[:10].tolist(): print(f"plant {i:3d} total {tot[i]:.1f} fixed {fx[i]:.1f} operating {r2['settled'][i].mean():.1f} caps {[round(x, 2) for x in caps[i].tolist()]}")
        print(f"best existing plant: {int(tot[:31].argmin())} total {tot[:31].min():.1f}, design 0 total {tot[0]:.1f}")
        return
    if a.stage != "fore1": R = torch.load(f); tot = R["total"]
    if a.stage == "sib":
        best = tot.argsort()[:64].to(dev); w = torch.nonzero(~st.w_val).flatten(); r = st.w_run[w]; r = r[(sy[r] != 2014) & (sy[r] != 2015)]; g = torch.Generator(device=dev).manual_seed(3); r = torch.cat([(lambda q: q[torch.randperm(len(q), generator=g, device=dev)[:10]])(r[sy[r] == y]) for y in sy[real]]); print(len(r), "train weather series"); yy = torch.tensor([(sy[real] == sy[x]).nonzero().item() for x in r], device=dev)
        o = grid_run(st, G, net, best, r, R["own"]["F"][best.cpu()].to(dev), yy); t2 = fx[best].cpu() + o["settled"].mean(1); torch.save(dict(plants=best.cpu(), total=t2, res={k: v for k, v in o.items() if k != "F"}), OUT / f"g2_{a.ck}_sib.pt")
        for i in t2.argsort()[:8].tolist(): print(f"plant {int(best[i])} total on all train series {t2[i]:.1f}, on real years {tot[best[i].cpu()]:.1f}")
        return
    if a.stage == "val":
        s = torch.load(OUT / f"g2_{a.ck}_sib.pt"); fin = torch.cat([s["plants"][s["total"].argsort()[:8]], torch.tensor([0])]).to(dev); va = torch.nonzero(st.is_val).flatten(); vr = torch.stack([va[sy[va] == y][0] for y in (2021, 2022, 2023)])
        o = grid_run(st, G, net, fin, vr, R["own"]["F"][fin.cpu()].to(dev), torch.full((3,), -1, device=dev)); torch.save(dict(plants=fin.cpu(), res=o), OUT / f"g2_{a.ck}_val.pt")
        for i, x in enumerate(fin.tolist()): print(f"{'design 0' if i == 8 else 'finalist'} {x}: total {fx[x] + o['settled'][i].mean():.1f} = fixed {fx[x]:.1f} + settled {o['settled'][i].mean():.1f} ({[round(z, 1) for z in o['settled'][i].tolist()]}), plain {o['plain'][i].mean():.1f}, cold {o['cold'][i].mean():.0f} | caps {[round(z, 2) for z in caps[x].tolist()]}")
        return
    # foresight sweep as operator (same start, its own dual price). fore1: all plants on a weak and a normal wind year; fore2: union of its best 64 and E's
    # best 64 on 5 train years; foreval: the 8 finalists of both searches on 2021-2023, both operators
    i, n = [int(x) for x in a.part.split("/")]; av = torch.stack([(st.cf_wind[r, :8760] * old[0, 0] + st.cf_pv[r, :8760] * old[0, 1]).mean() for r in real]); o_ = av.argsort(); Y2 = torch.stack([real[o_[0]], real[o_[ny // 2]]]); Y5 = torch.stack([real[sy[real] == y][0] for y in (2005, 2009, 2012, 2017, 2020)]); fn = lambda s: OUT / f"g2_{s}.pt"
    print("mean available power of design 0, MW:", {int(sy[r]): round(float(v), 2) for r, v in zip(real, av)}, "weak / normal year", sy[Y2].tolist(), flush=True)
    def merge(stem):
        L = [torch.load(f_, weights_only=False) for f_ in sorted(OUT.glob(f"g2_{stem}_*of*.pt"))]; return torch.cat([x["plants"] for x in L]), {k: torch.cat([x["res"][k] for x in L]) for k in L[0]["res"]}
    F = fx.cpu(); edge = lambda x: " ".join(f"{q:.2f}" for q in (caps[x].cpu() / torch.tensor(D0, dtype=torch.float64)).tolist())
    if a.stage in ("fore1", "fore2"):
        if a.stage == "fore1": p, ys = allp[i::n], Y2
        else:
            q, z = merge("fore1"); t1 = F[q] + z["settled"].mean(1); p, ys = torch.unique(torch.cat([q[t1.argsort()[:64]], tot.argsort()[:64]]))[i::n].to(dev), Y5
        d = p.repeat_interleave(len(ys)); r = ys.repeat(len(p)); out = []; tic = time.time()
        for x in torch.arange(len(d), device=dev).split(48):
            o = foresight(G, G.pl, d[x], st.cf_wind[r[x], :8760], st.cf_pv[r[x], :8760], start(caps[d[x]])); out.append({k: v.cpu() for k, v in o.items()}); torch.cuda.empty_cache(); print(f"   {int(x[-1]) + 1} of {len(d)} {time.time() - tic:.0f} s settled {o['settled'].mean():.1f}", flush=True)
        torch.save(dict(plants=p.cpu(), years=sy[ys].cpu(), res={k: torch.cat([o[k] for o in out]).view(len(p), len(ys)) for k in out[0]}), fn(f"{a.stage}_{i}of{n}")); return
    q, z = merge("fore2"); t2 = F[q] + z["settled"].mean(1); yi = torch.tensor([sy[real].tolist().index(y) for y in (2005, 2009, 2012, 2017, 2020)]); e2 = F[q] + R["own"]["settled"][q][:, yi].mean(1); from .tables import spearman
    print(f"{len(q)} plants, 5 train years: rank correlation E / foresight {spearman(t2.numpy(), e2.numpy()):.3f}; plant chosen by foresight {int(q[t2.argmin()])}, by E {int(q[e2.argmin()])}; both operated by E: {e2[t2.argmin()]:.1f} against {e2.min():.1f} USD/t")
    for nm, t in (("E", e2), ("foresight", t2)): print("best by", nm, [f"{int(q[k])}: {t[k]:.1f} (size / design 0: {edge(int(q[k]))})" for k in t.argsort()[:5]])
    fin = torch.unique(torch.cat([q[t2.argsort()[:8]], q[e2.argsort()[:8]], torch.tensor([0])])).to(dev); va = torch.nonzero(st.is_val).flatten(); vr = torch.stack([va[sy[va] == y][0] for y in (2021, 2022, 2023)]); d = fin.repeat_interleave(3); r = vr.repeat(len(fin)); fo = foresight(G, G.pl, d, st.cf_wind[r, :8760], st.cf_pv[r, :8760], start(caps[d])); e = grid_run(st, G, net, fin, vr, R["own"]["F"][fin.cpu()].to(dev), torch.full((3,), -1, device=dev)); a1, a2 = F[fin.cpu()] + e["settled"].mean(1), F[fin.cpu()] + fo["settled"].cpu().view(-1, 3).mean(1); torch.save(dict(plants=fin.cpu(), E=e, fore=fo), fn(f"{a.ck}_foreval"))
    for k in a1.argsort().tolist(): print(f"plant {int(fin[k])}: 2021-2023 total by E {a1[k]:.1f}, by foresight {a2[k]:.1f} | size / design 0: {edge(int(fin[k]))}")

if __name__ == "__main__":
    main()
