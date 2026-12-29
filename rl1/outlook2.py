"""Batch 9, M repairs for the far windows (too little data from one place): 
 (a) `train`: the windows of ALL cells over Europe are targets of one shared head (every cell: its own wind through the same power curve, its own past); Kasso is in every batch with half of the weight;
 (b) `ridge`: from 72 h on a ridge regression on the leading 30 pattern numbers of the maps (now, 1 day ago, mean of 5 and of 30 days), the own daily means, and their products with the season.
`pick`: per window the best of M, (a), (b) and their means on 2001-2004; 2005-2020 only reported. usage: python -m rl1.outlook2 train --seed 0 | ridge | pick   [--late 6]"""
import argparse
import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn

from .outlook import CHECK, CUM, EDGE, LAG, MAPS, NW, OUT, SIDE, TEST, TRAIN, Block, Data, Module, cum, curve, pin, share

BOX = (45, 66, -11, 26)                                # lat, lon of the cells that serve as targets
FAR = 6                                                # first window from 72 h on


class Cells:
    """own series of every cell over Europe: cf, u, v by hour; targets as deviation from the season of the cell, in its sd. Cell 0 is Kasso itself, from the site data."""
    def __init__(self, D):
        self.D, dev = D, D.dev; i = [k for k, x in enumerate(D.lat) if BOX[0] <= x <= BOX[1]]; j = [k for k, x in enumerate(D.lon) if BOX[2] <= x <= BOX[3]]; I = [(a, b) for a in i for b in j if (a, b) != D.site]; ii, jj = [torch.tensor(x) for x in zip(*I)]
        R = lambda v: torch.from_numpy(np.concatenate([np.load(MAPS / f"{v}_{t}.npy", mmap_mode="r")[:, ii.numpy(), jj.numpy()] for t in range(5)])).float() / 100; u, v = R("U50M"), R("V50M"); own = D.own.cpu(); cf = torch.cat([D.cf.float().cpu()[:, None], curve((u * u + v * v).sqrt())], 1)
        self.o = torch.stack([cf * 3 - 1, torch.cat([own[:, 1:2], u / 6], 1), torch.cat([own[:, 2:3], v / 6], 1)], 2).half().to(dev); self.c = torch.cat([torch.zeros(1, cf.shape[1], dtype=torch.float64), cf.double().cumsum(0)]).to(dev); self.at = [D.site] + I; self.n = len(self.at)
        t = torch.arange(*TRAIN, 7, device=dev); self.C, self.sd = [], []
        for k in range(self.n): y = self.y(t, torch.full_like(t, k)); s = torch.linalg.lstsq(D.B[t], y).solution; self.C.append(s); self.sd.append((y - D.B[t] @ s).std(0).float())
        self.C, self.sd = torch.stack(self.C), torch.stack(self.sd); m = cf[TRAIN[0]:TRAIN[1]]; la, lo = [torch.tensor([float(q[a]) for a in w]) for q, w in ((D.lat, [x[0] for x in self.at]), (D.lon, [x[1] for x in self.at]))]; self.where = torch.stack([(la - 55) / 10, (lo - 8) / 18, m.mean(0) * 4 - 1.5, m.std(0) * 6 - 1.8], 1).float().to(dev); self.ij = torch.tensor(self.at, device=dev)

    def y(self, t, k): e = torch.tensor(EDGE, device=t.device); c = self.c[t[:, None] + 1 + e[None], k[:, None]]; return (c[:, 1:] - c[:, :-1]) / (e[1:] - e[:-1])

    def label(self, t, k): return ((self.y(t, k) - torch.einsum("bk,bkw->bw", self.D.B[t], self.C[k])).float()) / self.sd[k]

    def past(self, t, k):
        h = self.o[t[:, None] + torch.arange(-47, 1, device=t.device)[None], k[:, None]].float().flatten(1); j = torch.arange(30, device=t.device)[None]; e = t[:, None] + 1 - 24 * j; d = ((self.c[e, k[:, None]] - self.c[e - 24, k[:, None]]) / 24).float() * 3 - 1; return torch.cat([h, d, self.D.cal[t], self.where[k]], 1)


class NetA(nn.Module):
    def __init__(self, D, c=128, n=6, p=0.2):
        super().__init__(); la, lo = torch.tensor(D.lat).float(), torch.tensor(D.lon).float(); self.register_buffer("pos", torch.stack([((la - 55) / 20)[:, None].expand(-1, len(lo)), ((lo + 12) / 47)[None].expand(len(la), -1)])[None])
        self.cin = nn.Conv2d(17, c, 3, padding=1); self.vec = nn.Linear(4, c); self.blocks = nn.ModuleList([Block(c, p) for _ in range(n)]); self.side = nn.Conv2d(c, 15, 1); self.near = nn.Conv2d(c, 32, 1); self.pool = nn.Conv2d(c, 16, 1); k = 32 * 25 + 16 * 40 + c + 182
        self.head = nn.Sequential(nn.LayerNorm(k), nn.Dropout(0.3), nn.Linear(k, 384), nn.GELU(), nn.Dropout(0.3), nn.Linear(384, NW * 4))

    def forward(self, m, cal, ij, b, w):
        """ij [Q,2] cells, b [Q] which map of the batch, w [Q,182] own past"""
        x = self.cin(torch.cat([m, self.pos.expand(len(m), -1, -1, -1)], 1)) + self.vec(cal)[:, :, None, None]
        for f in self.blocks: x = f(x)
        n = nn.functional.pad(self.near(x), (2, 2, 2, 2)); o = torch.arange(5, device=m.device); i, j = ij[:, 0, None, None] + o[None, :, None], ij[:, 1, None, None] + o[None, None]; a = n[b[:, None, None], :, i, j].flatten(1); g = torch.cat([nn.functional.adaptive_avg_pool2d(self.pool(x), (5, 8)).flatten(1), x.mean((2, 3))], 1)[b]
        z = self.head(torch.cat([a, g, w], 1)).view(-1, NW, 4); q = z[..., 2]; f = nn.functional.softplus; return z[..., 0], torch.stack([q - f(z[..., 1]), q, q + f(z[..., 3])], -1), self.side(x)


@torch.no_grad()
def predictA(D, S, nets, t, late):
    a, b = [], []
    for x in t.split(2048):
        m = torch.cat([D.maps(x - k - late) for k in LAG], 1); k = torch.zeros_like(x); o = [n(m, D.cal[x], S.ij[k], torch.arange(len(x), device=x.device), S.past(x, k)) for n in nets]; a.append(torch.stack([q[0] for q in o]).mean(0)); b.append(torch.stack([q[1] for q in o]).mean(0))
    return torch.cat(a), torch.cat(b)


def train(a):
    """the seeds in turn, step by step, in one process: one copy of the data on the card"""
    D = Data(); S = Cells(D); runs = [one(a, s, D, S) for s in a.seeds]
    for _ in range(a.steps + 1):
        for q in runs: next(q, None)


def one(a, seed, D, S):
    dev = "cuda"; torch.manual_seed(seed); net = NetA(D).to(dev); ema = copy.deepcopy(net).requires_grad_(False).eval(); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05); g = torch.Generator(device=dev).manual_seed(seed); tc = torch.arange(*CHECK, 11, device=dev); yc = D.label(tc); best = torch.full((NW,), 1e9, device=dev); keep = {}; wh = torch.zeros(NW, dtype=torch.long); tic = time.time(); B, Q = 256, 8; t0 = torch.zeros(B, dtype=torch.long, device=dev)
    print(f"{S.n} cells as targets, Kasso label difference to M's {(S.label(tc, torch.zeros_like(tc)) - yc).abs().max():.4f}, {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters", flush=True); b = torch.arange(B, device=dev).repeat(Q + 1)
    for s in range(1, a.steps + 1):
        for q in opt.param_groups: q["lr"] = 1e-3 * min(1, s / 500) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * s / a.steps)))
        t = torch.randint(*TRAIN, (B,), generator=g, device=dev); k = torch.cat([t0, torch.randint(1, S.n, (B * Q,), generator=g, device=dev)]); T = t[b]; m = torch.cat([D.maps(t - l - a.late) for l in LAG], 1); y = S.label(T, k); z = torch.cat([D.maps(t + h) for h in SIDE], 1); w = S.past(T, k)
        with torch.autocast("cuda", dtype=torch.bfloat16): mu, q, sd = net(m + 0.05 * torch.randn_like(m), D.cal[t], S.ij[k], b, w)
        e = ((mu.float() - y) ** 2).mean(1) + pin(q.float(), y).mean((1, 2)); l = 0.5 * e[:B].mean() + 0.5 * e[B:].mean() + 0.5 * ((sd.float() - z) ** 2).mean(); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        with torch.no_grad():
            for p_, q_ in zip(ema.parameters(), net.parameters()): p_.lerp_(q_, 1 - min(0.999, s / (s + 10)))
        if s % 250 == 0:
            p, q = predictA(D, S, [ema], tc, a.late); e = ((p - yc) ** 2).mean(0) + pin(q, yc).mean((0, 2)); u = e < best; best = torch.where(u, e, best); wh[u.cpu()] = s
            if u.any(): keep[s] = copy.deepcopy(ema.state_dict())
            keep = {k_: x for k_, x in keep.items() if (wh == k_).any()}
            if s % 500 == 0: print(f"seed {seed}: {s} loss {l.item():.3f} | 2001-2004 share by window {[round(x, 3) for x in share(p, yc).tolist()]} cumulated {[round(x, 3) for x in share(cum(D, p), cum(D, yc)).tolist()]} | {time.time() - tic:.0f} s", flush=True); torch.save(dict(nets=keep, which=wh, late=a.late, step=s), OUT / f"MA_late{a.late}_s{seed}.pt")
        del m, y, z, w, mu, q, sd, e, l; yield s
    print(f"seed {seed}: best step by window", wh.tolist(), f"peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


class Ridge:
    """linear, so no overfitting by training length; strength per window from 2001-2004"""
    def __init__(self, D, late=0):
        self.D, self.late, dev = D, late, D.dev; t = torch.arange(*TRAIN, 5, device=dev); w = torch.cos(torch.deg2rad(torch.tensor(D.lat, device=dev).float())).sqrt()[None, None, :, None]; self.wt = w; A = torch.zeros(3 * w.shape[2] * len(D.lon), 3 * w.shape[2] * len(D.lon), device=dev, dtype=torch.float64)
        for q in t[::3].split(2048): x = (D.maps(q) * w).flatten(1).double(); A += x.T @ x
        self.E = torch.linalg.eigh(A)[1][:, -30:].float(); pc = torch.cat([(D.X[q].float() * w).flatten(1) @ self.E for q in torch.arange(D.N, device=dev).split(4096)]); self.pc = pc / pc[TRAIN[0]:TRAIN[1]].std(0); self.cp = torch.cat([torch.zeros(1, 30, device=dev, dtype=torch.float64), self.pc.double().cumsum(0)])
        X = self.feat(t); self.m, self.s = X.mean(0), X.std(0).clamp(min=1e-6); X = ((X - self.m) / self.s).double(); Y = D.label(t).double(); G = X.T @ X / len(X); R = X.T @ Y / len(X); c = torch.arange(*CHECK, 11, device=dev); Z = ((self.feat(c) - self.m) / self.s).double(); y = D.label(c); best = torch.full((NW,), -9.0, device=dev); self.W = torch.zeros(X.shape[1], NW, device=dev, dtype=torch.float64); self.lam = [0] * NW
        for lam in (0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300):
            W = torch.linalg.solve(G + lam * torch.eye(len(G), device=dev, dtype=torch.float64), R); s = share((Z @ W).float(), y); u = s > best; best = torch.where(u, s, best); self.W[:, u] = W[:, u]; self.lam = [lam if b else l for b, l in zip(u.tolist(), self.lam)]

    def feat(self, t):
        q = t - 1 - self.late; f = lambda d: ((self.cp[q + 1] - self.cp[q + 1 - 24 * d]) / (24 * d)).float(); j = torch.arange(30, device=t.device)[None]; e = t[:, None] + 1 - 24 * j; D = self.D; d = ((D.cs[e] - D.cs[e - 24]) / 24).float(); x = torch.cat([self.pc[q], self.pc[q - 24], f(5), f(30), d[:, :5], d[:, 5:10].mean(1, keepdim=True), d.mean(1, keepdim=True)], 1); c = D.cal[t]; return torch.cat([x, x * c[:, :1], x * c[:, 1:2]], 1)

    def __call__(self, t): return torch.cat([(((self.feat(x) - self.m) / self.s).double() @ self.W).float() for x in t.split(8192)])


class Best:
    """per window the best of the candidates on 2001-2004. Same call as outlook.Module: mean and quantiles as deviation from the season in sd"""
    def __init__(self, D, late=0, seeds=(0, 1, 2), say=True):
        self.D, self.late = D, late; self.M = Module(D, late); self.R = Ridge(D, late); self.S = Cells(D); self.L = []
        for s in seeds:
            f = OUT / f"MA_late{late}_s{s}.pt"
            if not f.exists(): continue
            o = torch.load(f, map_location=D.dev); assert o["step"] >= 1000
            for k, w in o["nets"].items(): n = NetA(D).to(D.dev).eval(); n.load_state_dict(w); self.L.append((n, (o["which"] == k).to(D.dev)))
        self.ns = len(self.L) and int(sum(w.sum() for _, w in self.L)) // NW; t = torch.arange(*CHECK, 11, device=D.dev); y = D.label(t); self.fac = {}; c = self.cand(t); self.names = list(c)
        self.fac = {n: ((p * y).sum(0) / (p * p).sum(0)).clamp(0, 1.5) for n, p in c.items()}; c = self.cand(t); sh = torch.stack([share(c[n], y) for n in self.names]); near = torch.tensor([n == "ridge" or "ridge" in n for n in self.names], device=D.dev)[:, None] & (torch.arange(NW, device=D.dev) < FAR)[None]; self.w = sh.masked_fill(near, -9).argmax(0)
        p, d = self.mean(c), self.off(t); e = y - p; self.wd = torch.stack([-torch.quantile(e / (-d[..., 0]).clamp(min=1e-3), 0.1, dim=0), torch.quantile(e / d[..., 1].clamp(min=1e-3), 0.9, dim=0)], 1).clamp(0.3, 3)
        if say: print("chosen by window:", [self.names[i] for i in self.w.tolist()], "ridge strength", self.R.lam)

    def cand(self, t):
        c = {"M": self.M(t)[0], "ridge": self.R(t)}
        if self.ns:
            p = torch.zeros(len(t), NW, device=t.device)
            for n, w in self.L: p += predictA(self.D, self.S, [n], t, self.late)[0] * w / self.ns
            c["A"] = p; c["(M+A)/2"] = (c["M"] + p) / 2; c["(A+ridge)/2"] = (p + c["ridge"]) / 2
        c["(M+ridge)/2"] = (c["M"] + c["ridge"]) / 2
        return {n: p * self.fac[n] if n in self.fac else p for n, p in c.items()}

    def mean(self, c): return torch.stack([c[self.names[i]][:, j] for j, i in enumerate(self.w.tolist())], 1)

    def off(self, t): p, q = self.M(t); return torch.stack([q[..., 0] - p, q[..., 2] - p], -1)

    def __call__(self, t):
        p, d = self.mean(self.cand(t)), self.off(t); return p, torch.stack([p + d[..., 0].clamp(max=-1e-3) * self.wd[:, 0], p, p + d[..., 1].clamp(min=1e-3) * self.wd[:, 1]], -1)


def pick(a):
    D = Data(); X = Best(D, a.late); f = lambda x: " / ".join(f"{q:.3f}" for q in x.tolist()); print(f"windows {EDGE[1:]}, cumulated {CUM}, late {a.late}")
    for nm, r in (("2001-2004 (used for the choice)", CHECK), ("2005-2020", TEST)):
        t = torch.arange(*r, 7, device=D.dev); t = t[(D.year[t] != 2014) & (D.year[t] != 2015)]; y = D.label(t); c = X.cand(t); p, q = X(t); print(nm)
        for n, z in list(c.items()) + [("CHOSEN", p)]: print(f"   {n:12s} windows {f(share(z, y))} | cumulated {f(share(cum(D, z), cum(D, y)))}")
        print("   inside 10-90 %", f(((y > q[..., 0]) & (y < q[..., 2])).float().mean(0)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2]); ap.add_argument("--late", type=int, default=0); ap.add_argument("--steps", type=int, default=6000); a = ap.parse_args()
    if a.cmd == "ridge": D = Data(); R = Ridge(D, a.late); [print(nm, "ridge", [round(x, 3) for x in share(R(t), D.label(t)).tolist()], "cumulated", [round(x, 3) for x in share(cum(D, R(t)), cum(D, D.label(t))).tolist()], "strength", R.lam, flush=True) for nm, t in (("2001-2004", torch.arange(*CHECK, 11, device=D.dev)), ("2005-2020", (lambda t: t[(D.year[t] != 2014) & (D.year[t] != 2015)])(torch.arange(*TEST, 7, device=D.dev))))]
    else: {"train": train, "pick": pick}[a.cmd](a)
