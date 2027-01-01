"""Batch 34: r of arm J again, method of rl1/fuse.py fitr + rpick (no cost: variance of the reweighted trajectories = target variance, levels b = 1 and b = 0 pooled), but on 1981-2004 only, every year by the head that did not see it, sun days of 2001-2004.
P15=p15wh3_b100 python -m rl1.design.fitr34 -> out/c34/fuse34.pt"""
import math, time
import torch
from .. import fuse as F, params as P
from ..p15 import L7, PL, Some
from . import clean34 as X
from .years34 import TRAIN, guard
R = [.002, .004, .006, .008, .01, .013, .017, .022, .03, .05]; H = 26; N = 48


@torch.no_grad()
def level(name):
    S = {"target": 0., **{r: 0. for r in R}}; o = X.wpath; g = None; tic = time.time(); n = 0
    if name != "p15wh3_b100": X.wpath = lambda y: P.ROOT / "out" / name / f"wind_{y}.pt"; X.C = P.ROOT / "out" / "c34" / "b000"; X.C.mkdir(exist_ok=True)
    for c in range(4):
        q = list(TRAIN[c::4]); W = X.W34(q, sun=False); dv = W.dv; [W.sun(y) for y in q if not (X.C / f"sun_{y}.pt").exists()]; W.Sx = Some(torch.stack([torch.load(X.C / f"sun_{y}.pt") for y in q]).to(dv), W.have, len(W.years)); g = g or torch.Generator(device=dv).manual_seed(77)
        for b in range(10):
            y = torch.tensor([W.ix[v] for v in q], device=dv)[torch.randint(6, (N,), generator=g, device=dv)]; t = torch.randint(48, 8760 - 2 * L7 - 80, (N,), generator=g, device=dv); d = torch.randint(25, (N,), generator=g, device=dv); d[::2] = torch.tensor(PL, device=dv)[torch.randint(5, (N // 2,), generator=g, device=dv)]
            w, s, wt = W.courses(y, t, d); x = F.energy(W, d, w[..., :H], s[..., :H]).double(); wt = wt.double(); s2 = F.spread(x, wt); i = torch.arange(1, H + 1, device=dv); l = i[None] - i[:, None]; ok = l > 0; S["target"] += (s2[:, l.clamp(min=1) - 1] * ok).mean(0).sum().item(); n += 1
            for r in R: p = F.odds(x, wt, r, "floor", True); m = torch.einsum("btkj,bju->btku", p, x); v = torch.einsum("btkj,bju->btku", p, x * x) - m * m; S[r] += (torch.einsum("bk,btku->btu", wt, v) * ok).mean(0).sum().item()
        del W; torch.cuda.empty_cache()
    X.wpath = o; print(f"{name}: {n * N} issues, {time.time() - tic:.0f} s; variance / target by r:", {r: round(S[r] / S['target'], 3) for r in R}, flush=True); return S


def one(f): return next(math.exp(math.log(p) + (math.log(n) - math.log(p)) * (f(p) - 1) / (f(p) - f(n))) for p, n in zip(R, R[1:]) if f(p) >= 1 >= f(n))


if __name__ == "__main__":
    guard("r of arm J", TRAIN); Z = [level("p15wh3_b100"), level("p15wh3_b000")]; r = one(lambda q: sum(z[q] for z in Z) / sum(z["target"] for z in Z)); A = [round(one(lambda q: z[q] / z["target"]), 4) for z in Z]; torch.save(dict(r=r, years=TRAIN), P.ROOT / "out" / "c34" / "fuse34.pt"); print(f"new r = {r:.5f}; b = 1 alone {A[0]}, b = 0 alone {A[1]}; old r by fold {[round(float(torch.load(F.FAM / f'fuse_{k}.pt')['r']), 5) for k in (1, 2, 3, 4)]}\nFITR DONE")
