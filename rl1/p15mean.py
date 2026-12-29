"""Batch 15 repair: the generator gives only the shape of the deviations; the mean of the courses is the two-level module with the regression for hours 1-6 (as in GMcf). For 1981-2004 the module is cross-fitted in the groups of rl1/p15gen.py.
train --group g --seed s : module on the 16 years of the other two groups; the update kept for every number is the one of the original module's seed s (chosen there on 2001-2004), nothing is chosen here
means : Mean15.pt = finished mean (hours 1-24, day means 1-7) for every hour of all 38 years; factors and regression of 1981-2004 fitted on the unseen years of the OTHER two groups
usage: python -m rl1.p15mean train --group 0 --seed 0 | means"""
import argparse
import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn

from . import outlook3 as O3
from .first import H as H6, feats
from .outlook import OUT as OO, SIDE, Data
from .outlook2 import Cells
from .outlook3 import ND, NQ, NT, QI, Net2, Two, future, maps, run2, targets
from .p15gen import NEW, OLD, pool, start


class TwoG(Two):
    def __init__(self, D, S, g):
        self.D, self.S = D, S; t = pool(D, g, False, 11); self.C, self.sd = [], []; B = D.B[t]; inv = torch.linalg.pinv(B)
        for k in range(S.n): y = targets(future(S, t, torch.full_like(t, k), 171)).double(); c = inv @ y; self.C.append(c.float()); self.sd.append((y - B @ c).std(0).float().clamp(min=0.02))
        self.C, self.sd = torch.stack(self.C), torch.stack(self.sd)


def train(a):
    D = Data(); S = Cells(D); T2 = TwoG(D, S, a.group); dev = D.dev; o = torch.load(OO / f"Two_s{a.seed}.pt", map_location="cpu"); which = o["which"]; steps = sorted(set(which.tolist())); torch.manual_seed(10 * a.group + a.seed); net = Net2(D, NT + 2 * NQ).to(dev); ema = copy.deepcopy(net).requires_grad_(False).eval(); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05); gen = torch.Generator(device=dev).manual_seed(10 * a.group + a.seed)
    pl, tc = pool(D, a.group, False), pool(D, a.group, True, 47); yc = T2.label(tc, torch.zeros_like(tc)); B, Q = 256, 8; b = torch.arange(B, device=dev).repeat(Q + 1); t0 = torch.zeros(B, dtype=torch.long, device=dev); lam = torch.tensor([0.1, 0.9], device=dev); pin = lambda q, y: (lambda e: torch.maximum(lam * e, (lam - 1) * e))(y[..., None] - q); keep = {}; tic = time.time(); print(f"group {a.group} seed {a.seed}: {len(pl)} hours, updates kept {steps}", flush=True)
    for s in range(1, a.steps + 1):
        for q in opt.param_groups: q["lr"] = 1e-3 * min(1, s / 500) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * s / a.steps)))
        t = pl[torch.randint(len(pl), (B,), generator=gen, device=dev)]; k = torch.cat([t0, torch.randint(1, S.n, (B * Q,), generator=gen, device=dev)]); T = t[b]; m = maps(D, t); w = S.past(T, k); w_ = torch.cat([torch.full((B,), 0.5 / B, device=dev), torch.full((B * Q,), 0.5 / (B * Q), device=dev)])
        with torch.autocast("cuda", dtype=torch.bfloat16): mu, q, sd = net(m + 0.05 * torch.randn_like(m), D.cal[t], S.ij[k], b, w)
        y = T2.label(T, k); l = (((mu - y) ** 2).mean(1) * w_).sum() + ((pin(q, y[:, QI])).mean((1, 2)) * w_).sum() + 0.5 * ((sd.float() - torch.cat([D.maps(t + h) for h in SIDE], 1)) ** 2).mean(); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        with torch.no_grad():
            for p_, r_ in zip(ema.parameters(), net.parameters()): p_.lerp_(r_, 1 - min(0.999, s / (s + 10)))
        if s in steps: keep[s] = copy.deepcopy(ema.state_dict())
        if s in (50, 500) or s % 2000 == 0:
            with torch.no_grad(): p, _ = run2(D, S, [ema], tc)
            r = O3.share(p, yc); print(f"group {a.group} seed {a.seed}: {s} loss {l.item():.3f} | its unseen years {({n: round(r[i].item(), 2) for n, i in O3.SHOW.items() if n[0] == 'h' or n[:3] == 'day'})} | {time.time() - tic:.0f} s, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
    torch.save(dict(nets=keep, which=which, C=T2.C[0].cpu(), sd=T2.sd[0].cpu()), OO / f"TwoX_g{a.group}_s{a.seed}.pt"); print("done", flush=True)


@torch.no_grad()
def means(a):
    D = Data(); S = Cells(D); dv = D.dev; raw, sea, sds, tt = [], [], [], []
    for g in range(3):
        t = torch.cat([start(y) + torch.arange(0, 8760, device=dv) for y in OLD if (y - 1981) % 3 == g]).clamp(min=721); t = torch.unique(t); P_ = torch.zeros(len(t), NT, device=dv)
        for s in a.seeds:
            o = torch.load(OO / f"TwoX_g{g}_s{s}.pt", map_location=dv)
            for k, w in o["nets"].items(): n = Net2(D, NT + 2 * NQ).to(dv).eval(); n.load_state_dict(w); P_ += run2(D, S, [n], t)[0] * (o["which"].to(dv) == k) / len(a.seeds)
        raw.append(P_); C, sd = o["C"], o["sd"]; sea.append(torch.einsum("bk,kw->bw", D.B[t].float(), C)); sds.append(sd); tt.append(t); print("group", g, "ready", flush=True)
    ok = lambda t, g: (lambda q: torch.isin(t, q))(pool(D, g, True)); Y = [(targets(future(S, t.clamp(max=D.N - 172), torch.zeros_like(t), 171)) - s) / d for t, s, d in zip(tt, sea, sds)]; res = {}
    M = []
    for g in range(3):                                                                    # shrink factor per number and the regression of hours 1-6: from the other two groups
        ot = [h for h in range(3) if h != g]; num = sum((raw[h][ok(tt[h], h)] * Y[h][ok(tt[h], h)]).sum(0) for h in ot); den = sum((raw[h][ok(tt[h], h)] ** 2).sum(0) for h in ot); M.append(((raw[g] * (num / den).clamp(0, 1.5)) * sds[g] + sea[g]).clamp(0, 1))
    A, Bq = [], []
    for g in range(3): i = ok(tt[g], g); X = feats(D, tt[g][i], M[g][i]); y = future(S, tt[g][i], torch.zeros_like(tt[g][i]), H6).double(); A.append((X.T @ X, X.T @ y, len(X), X.sum(0), (X ** 2).sum(0)))
    for g in range(3):
        ot = [h for h in range(3) if h != g]; G, b, n, s1, s2 = [sum(A[h][j] for h in ot) for j in range(5)]; v = s2 / n - (s1 / n) ** 2; w = torch.linalg.solve(G + 1e-3 * n * torch.diag(v), b); M[g][:, :H6] = (feats(D, tt[g], M[g]) @ w).float().clamp(0, 1)
    for g in range(3):
        z = torch.full((D.N, 31), float("nan"), device=dv); z[tt[g]] = M[g][:, :31]
        for y in OLD:
            if (y - 1981) % 3 == g: res[y] = z[start(y):start(y) + 8760].cpu()
    Z = torch.load(OO / "First_table.pt")
    for y in NEW: z = Z[y][:8760, :31].float(); res[y] = z
    for y in res: z = res[y]; bad = torch.isnan(z).any(1); print(y, "missing hours", int(bad.sum())) if bad.any() else None; res[y] = torch.where(bad[:, None], z.nanmean(0, keepdim=True), z)
    torch.save(res, OO / "Mean15.pt"); hs = [0, 1, 2, 5, 11, 23]
    for n, Q in (("1981-2004, module that did not see the year", OLD), ("2005-2020, original module", NEW)):
        E = []
        for y in Q: t = start(y) + torch.arange(721 if y == 1981 else 0, 8760 - 200, device=dv); f = future(S, t, torch.zeros_like(t), 168); x = res[y].to(dv)[t - start(y)]; d = f.view(-1, 7, 24).mean(2); E.append(torch.cat([((x[:, :24] - f[:, :24]) ** 2).mean(0)[hs], ((x[:, 24:31] - d) ** 2).mean(0)]))
        print(f"{n}: error at 1 2 3 6 12 24 h, days 1-7:", " ".join(f"{v:.3f}" for v in torch.stack(E).mean(0).sqrt().tolist()), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--group", type=int, default=0); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1]); ap.add_argument("--steps", type=int, default=12000); a = ap.parse_args(); dict(train=train, means=means)[a.cmd](a)
