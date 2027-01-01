"""Batch 26: scenario reduction (fast forward selection, Heitsch and Roemisch). The 256 trajectories of an hour are worth 1/256 each; k of them are kept, every other one gives its probability to the kept one nearest to it. Nothing is moved, only chosen and weighted.
Distance of two trajectories: mean over hours 1-48 of the absolute difference of their cumulated power (wind + sun of plant 0's mix, share of the largest possible power). The worst one (largest cumulated shortfall within 48 h) is always kept.
In rl1/fuse.py chosen: n = 1000 + k -> k kept; n = 2000 -> k of the hour itself: the smallest k in 3..32 whose weighted distance is below eps (out/reduce_eps.pt, set on training years so that the mean k is 8). All plants of the batch share the choice.
python -m rl1.reduce table --fold 2 [--save]"""
import argparse, time
import torch
from . import params as P
from .store import D0
MIX, HOR, KMAX = (D0[0], D0[1]), 48, 32
EPS = P.ROOT / "out" / "reduce_eps.pt"; KLOG = []


def cum(w, s): return ((w[..., :HOR] * MIX[0] + s[..., :HOR] * MIX[1]) / (MIX[0] + MIX[1])).cumsum(-1)


def worst(w, s):
    from .p15 import NMIN
    return (NMIN - w[..., :HOR] * MIX[0] - s[..., :HOR] * MIX[1]).cumsum(-1).amax(-1).argmax(-1)


def matrix(w, s): c = cum(w, s); return torch.cdist(c, c, p=1) / HOR


def forward(D, first, k):
    """D [B,N,N], first [B] kept from the start -> order [B,k] of the kept ones, weighted distance [B,k] after each"""
    B, N = D.shape[:2]; a = torch.arange(B, device=D.device); near = D[a, first]; o, z = [first], [near.mean(1)]
    for _ in range(k - 1): g = torch.minimum(near[:, None], D).mean(2); g.scatter_(1, torch.stack(o, 1), 9e9); j = g.argmin(1); near = torch.minimum(near, D[a, j]); o.append(j); z.append(near.mean(1))
    return torch.stack(o, 1), torch.stack(z, 1)


def weights(D, o): j = D.gather(1, o[..., None].expand(-1, -1, D.shape[2])).argmin(1); return torch.zeros(o.shape, device=D.device).scatter_add_(1, j, torch.full(j.shape, 1 / D.shape[2], device=D.device))


def reduced(w, s, y, t0, n):
    """w, s [B,256,H] of plants x years -> kept trajectories and their probabilities"""
    u, inv = torch.unique(y * 10000 + t0, return_inverse=True); f = torch.zeros(len(u), dtype=torch.long, device=y.device).scatter_(0, inv, torch.arange(len(y), device=y.device)); a, b = w[f], s[f]; D = matrix(a, b)
    if n == 2000: assert len(u) == 1, "a variable number needs one year per batch"; o, z = forward(D, worst(a, b), KMAX); e = torch.load(EPS)["eps"]; ok = z[0] < e; k = int(torch.nonzero(ok)[0]) + 1 if ok.any() else KMAX; k = max(3, k); o = o[:, :k]; KLOG.append(k)
    else: o, _ = forward(D, worst(a, b), n - 1000)
    p = weights(D, o); i = o[inv][..., None].expand(-1, -1, w.shape[2]); return w.gather(1, i), s.gather(1, i), p[inv]


@torch.no_grad()
def table(a):
    from .fuse import chosen
    from .p15 import HELD15, World
    from .common import train_years
    ys = [y for y in train_years(a.fold) if y not in HELD15[a.fold]]; W = World(a.fold, only=ys); dv = W.dv; R, Z, tic = {}, [], time.time(); from .lists import check; check(a.fold, [], {"tolerance and offline table": ys})
    for yy in ys:
        i = W.years.index(yy); T = torch.arange(11 + yy % 7, 8760, 35, device=dv)
        for t in T.split(64):
            y = torch.full_like(t, i); d = torch.zeros_like(t); w, s, _ = chosen(W, y, t, d, 256); D = matrix(w, s); c = cum(w, s); first = worst(w, s); m = c.mean(1); hv = m[:, -1]; o, z = forward(D, first, 64); Z.append(z.cpu())
            def note(nm, idx, wt): q = D.gather(1, idx[..., None].expand(-1, -1, 256)); near = q.amin(1).mean(1); sh = (c.gather(1, idx[..., None].expand(-1, -1, HOR)) * wt[..., None]).sum(1) - m; R.setdefault(nm, []).append(torch.stack([near, sh[:, 23], sh[:, 47], sh.abs().mean(1), (idx == first[:, None]).any(1).float(), wt.amax(1), (1 / (wt ** 2).sum(1))], 1).cpu())
            for n in (17, 64):
                w1, s1, wt = chosen(W, y, t, d, n); e = (torch.cdist(torch.cat([w1, s1], 2), torch.cat([w[..., :72], s[..., :72]], 2)[..., :w1.shape[2] * 2], p=1)).argmin(2); note(f"old {n}", e, wt.float())
            for k in (4, 8, 12, 17, 32, 64): note(f"reduced {k}", o[:, :k], weights(D, o[:, :k]))
    Z = torch.cat(Z); print(f"fold {a.fold}, training years {ys}, {len(Z)} hours, {time.time() - tic:.0f} s\n{'set':12s} distance to the 256 | shift of the mean cumulated power after 24 h, 48 h (hours at full power), mean size | worst kept % | largest weight, effective number")
    for n, v in R.items(): v = torch.cat(v); print(f"{n:12s} {v[:, 0].mean():.4f} | {v[:, 1].mean():+.4f} {v[:, 2].mean():+.4f} {v[:, 3].mean():.4f} | {100 * v[:, 4].mean():.0f} | {v[:, 5].mean():.3f} {v[:, 6].mean():.1f}")
    torch.save(dict(z=Z, years=ys), P.ROOT / "out" / f"reduce_z{a.fold}.pt"); print("distance by k 3 4 8 12 17 32:", [round(Z[:, k - 1].mean().item(), 4) for k in (3, 4, 8, 12, 17, 32)])


def eps():
    Z = torch.cat([torch.load(P.ROOT / "out" / f"reduce_z{k}.pt")["z"] for k in (2, 4)]); f = lambda e: torch.where((Z[:, :KMAX] < e).any(1), (Z[:, :KMAX] < e).float().argmax(1) + 1, KMAX).clamp(min=3)
    lo, hi = 0., Z.max().item()
    for _ in range(40): m = (lo + hi) / 2; lo, hi = (m, hi) if f(m).float().mean() > 8 else (lo, m)
    k = f(hi); torch.save(dict(eps=hi), EPS); print(f"eps {hi:.4f}: mean k {k.float().mean():.2f}, quantiles 5 25 50 75 95 %: {k.float().quantile(torch.tensor([.05, .25, .5, .75, .95])).tolist()}, at 3: {100 * (k == 3).float().mean():.0f} %, at 32: {100 * (k == 32).float().mean():.1f} %")


@torch.no_grad()
def test(a):
    """weights given explicitly: the old 17, each split in two copies with unequal parts of its weight, must give the same tables"""
    from . import fuse as F
    from .p15 import HELD15, World
    y0 = HELD15[a.fold][1]; W = World(a.fold, only=[y0]); W.nets(); dv = W.dv; from .common import PL; d = torch.tensor(PL, device=dv); y = torch.full_like(d, W.years.index(y0)); me = F.Roll(W, torch.load(F.FAM / f"fuse_{a.fold}.pt")["r"], nc=17); me.hours = 48; old = F.chosen; vt = torch.full((5,), 2000., device=dv, dtype=torch.float64)
    for t in (100, 4000, 7000):
        tt = torch.full_like(d, t); A = me.renew(y, tt, d, vt)[0]; q = torch.linspace(.2, .8, 17, device=dv)
        F.chosen = lambda *x: (lambda w, s, p: (w.repeat(1, 2, 1), s.repeat(1, 2, 1), torch.cat([p * q, p * (1 - q)], 1)))(*old(*x)); B = me.renew(y, tt, d, vt)[0]; F.chosen = old; me.nc = 1017; C = me.renew(y, tt, d, vt)[0]; p = me.wt[0]; me.nc = 17; print(f"hour {t}: old 17 split into 34 with unequal weights, largest difference of the table {(A - B).abs().max():.3g} USD, spread of the table {A.std():.4g} | reduced 17 against old 17: mean difference {(A - C).abs().mean():.3g} USD, weights {[round(v, 3) for v in p.tolist()]}", flush=True)


if __name__ == "__main__": ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--fold", type=int, default=2); a = ap.parse_args(); dict(table=table, test=test, eps=lambda _: eps())[a.cmd](a)
