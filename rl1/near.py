"""Batch 10, module v3: the next 24 hours, hour by hour. Beside the coarse maps of the whole North Atlantic - Europe domain (rl1/outlook.py) the network sees every 0.5 x 0.625 degree cell within about 800 km,
each of the last 6 hours (and 9, 12 h back). Targets: hours 1-24 at 187 cells around Kasso, half of the weight on Kasso. Real years 1981-2000, choice per hour on 2001-2004, 2005-2020 only reported; no external forecast.
Hour t is known at the place, the maps are at least 1 h old, as in the earlier modules. Same labels as outlook3.Two (deviation from the season of the cell in its sd), so the hours can replace those of the two-level module.
usage: python -m rl1.near train [--steps 20000] [--seeds 0 1 2] | report"""
import argparse
import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn

from .outlook import CHECK, MAPS, OUT, SIDE, TEST, TRAIN, Block, Data, curve, share
from .outlook2 import Cells, NetA
from .outlook3 import HQ, future, maps, years

FL = (1, 2, 3, 4, 5, 6, 9, 12); FS = (3, 6, 12); QH = [h - 1 for h in HQ]; SH = (1, 3, 6, 9, 12, 18, 24)


class Fine:
    def __init__(self, D):
        self.D, dev = D, D.dev; g = np.load(MAPS / "fine_grid.npz"); self.lat, self.lon = g["lat"], g["lon"]; i0, j0 = int(abs(self.lat - g["site"][0]).argmin()), int(abs(self.lon - g["site"][1]).argmin()); assert i0 >= 7 and j0 >= 10
        X = np.stack([np.concatenate([np.load(MAPS / f"fine_{v}_{t}.npy") for t in range(5)]) for v in ("U50M", "V50M", "SLP")], 1); X = torch.from_numpy(X); tr = torch.arange(*TRAIN, 7); y = X[tr].to(dev).float() / 100; pin = torch.linalg.pinv(D.B[tr.to(dev)]).float(); M = torch.einsum("kn,ncij->kcij", pin, y); sd = (y - torch.einsum("nk,kcij->ncij", D.B[tr.to(dev)].float(), M)).std(0).mean((1, 2)); del y
        self.X = torch.empty(X.shape, dtype=torch.float16, device=dev)
        for q in torch.arange(D.N).split(4096): self.X[q.to(dev)] = ((X[q].to(dev).float() / 100 - torch.einsum("nk,kcij->ncij", D.B[q.to(dev)].float(), M)) / sd[None, :, None, None]).half()
        at = [(i0, j0)] + [(i, j) for i in range(i0 - 5, i0 + 6) for j in range(j0 - 8, j0 + 9) if (i, j) != (i0, j0)]; self.n = len(at); ii, jj = [torch.tensor(q) for q in zip(*at)]; u, v = X[:, 0, ii, jj].float() / 100, X[:, 1, ii, jj].float() / 100; cf = curve((u * u + v * v).sqrt()); own = D.own.cpu(); chk = (cf[:, 0] - D.cf.float().cpu()).abs().mean(); cf[:, 0] = D.cf.float().cpu(); print(f"fine cells {len(self.lat)} x {len(self.lon)}, targets {self.n}, site {self.lat[i0]} {self.lon[j0]}, mean difference of its wind power to the site series {chk:.4f}", flush=True)
        u[:, 0], v[:, 0] = own[:, 1] * 6, own[:, 2] * 6; self.o = torch.stack([cf * 3 - 1, u / 6, v / 6], 2).half().to(dev); self.c = torch.cat([torch.zeros(1, self.n, dtype=torch.float64), cf.double().cumsum(0)]).to(dev); m = cf[TRAIN[0]:TRAIN[1]]; la, lo = torch.tensor(self.lat[ii.numpy()]).float(), torch.tensor(self.lon[jj.numpy()]).float()
        self.where = torch.stack([(la - 55) / 10, (lo - 8) / 18, m.mean(0) * 4 - 1.5, m.std(0) * 6 - 1.8], 1).float().to(dev); self.ij = torch.stack([ii, jj], 1).to(dev); near = lambda a, b: torch.tensor([int(abs(b - q).argmin()) for q in a]); self.cij = torch.stack([near(la.tolist(), D.lat), near(lo.tolist(), D.lon)], 1).to(dev); t = torch.arange(*TRAIN, 11, device=dev); B = D.B[t]; inv = torch.linalg.pinv(B); self.C, self.sd = [], []
        for k in range(self.n): y = future(self, t, torch.full_like(t, k), 24).double(); c = inv @ y; self.C.append(c.float()); self.sd.append((y - B @ c).std(0).float().clamp(min=0.02))
        self.C, self.sd = torch.stack(self.C), torch.stack(self.sd); torch.cuda.empty_cache()

    past = Cells.past
    def maps(self, t): return torch.cat([self.X[t - l] for l in FL], 1).float()
    def season(self, t, k): return torch.einsum("bk,bkw->bw", self.D.B[t].float(), self.C[k])
    def label(self, t, k): return (future(self, t, k, 24) - self.season(t, k)) / self.sd[k]


class Near(NetA):
    def __init__(self, D, F, c=96, p=0.15):
        super().__init__(D); kc = 32 * 25 + 16 * 40 + 128; h, w = len(F.lat), len(F.lon); self.register_buffer("fpos", torch.stack([torch.linspace(-1, 1, h)[:, None].expand(-1, w), torch.linspace(-1, 1, w)[None].expand(h, -1)])[None]); self.fin = nn.Conv2d(3 * len(FL) + 2, c, 3, padding=1); self.fvec = nn.Linear(4, c)
        self.d1, self.d2 = nn.Conv2d(c, 128, 3, 2, 1), nn.Conv2d(128, 160, 3, 2, 1); self.b0, self.b1, self.b2, self.u1, self.u0 = [nn.Sequential(Block(k, p), Block(k, p)) for k in (c, 128, 160, 128, c)]; self.e1, self.e0 = nn.Conv2d(160 + 128, 128, 1), nn.Conv2d(128 + c, c, 1); self.p0, self.p1 = nn.Conv2d(c, 32, 1), nn.Conv2d(128, 32, 1); self.fside = nn.Conv2d(c, 3 * len(FS), 1)
        k = kc + 32 * 25 + 32 * 9 + 160 + 182; self.head = nn.Sequential(nn.LayerNorm(k), nn.Dropout(0.3), nn.Linear(k, 768), nn.GELU(), nn.Dropout(0.3), nn.Linear(768, 24 + 2 * len(QH)))

    @staticmethod
    def patch(x, ij, b, r): x = nn.functional.pad(x, (r,) * 4); o = torch.arange(2 * r + 1, device=x.device); return x[b[:, None, None], :, ij[:, 0, None, None] + o[None, :, None], ij[:, 1, None, None] + o[None, None]].flatten(1)

    def forward(self, m, fm, cal, ij, cij, b, w):
        """m coarse maps, fm fine maps; ij / cij fine and coarse cell of the target, b which hour of the batch, w own past [Q,182]"""
        x = self.cin(torch.cat([m, self.pos.expand(len(m), -1, -1, -1)], 1)) + self.vec(cal)[:, :, None, None]
        for f in self.blocks: x = f(x)
        g = torch.cat([nn.functional.adaptive_avg_pool2d(self.pool(x), (5, 8)).flatten(1), x.mean((2, 3))], 1); y0 = self.b0(self.fin(torch.cat([fm, self.fpos.expand(len(fm), -1, -1, -1)], 1)) + self.fvec(cal)[:, :, None, None]); y1 = self.b1(self.d1(y0)); y2 = self.b2(self.d2(y1)); up = lambda a, s: nn.functional.interpolate(a, size=s.shape[2:], mode="nearest")
        z1 = self.u1(self.e1(torch.cat([up(y2, y1), y1], 1))); z0 = self.u0(self.e0(torch.cat([up(z1, y0), y0], 1))); f = torch.cat([self.patch(self.near(x), cij, b, 2), g[b], self.patch(self.p0(z0), ij, b, 2), self.patch(self.p1(z1), ij // 2, b, 1), y2.mean((2, 3))[b], w], 1); z = self.head(f).float(); mu = z[:, :24]; s = nn.functional.softplus(z[:, 24:]).view(-1, len(QH), 2); c = mu[:, QH].detach(); return mu, torch.stack([c - s[..., 0], c + s[..., 1]], -1), self.side(x), self.fside(z0)


def inp(D, F, t, k, b): return maps(D, t), F.maps(t), D.cal[t], F.ij[k], F.cij[k], b, F.past(t[b], k)


@torch.no_grad()
def predict(D, F, nets, t):
    A, Q = [], []
    for x in t.split(1024):
        with torch.autocast("cuda", dtype=torch.bfloat16): o = [n(*inp(D, F, x, torch.zeros_like(x), torch.arange(len(x), device=x.device))) for n in nets]
        A.append(torch.stack([v[0] for v in o]).mean(0)); Q.append(torch.stack([v[1] for v in o]).mean(0))
    return torch.cat(A), torch.cat(Q)


def loop(a, seed, D, F):
    dev = "cuda"; torch.manual_seed(seed); net = Near(D, F).to(dev); ema = copy.deepcopy(net).requires_grad_(False).eval(); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05); g = torch.Generator(device=dev).manual_seed(seed); tc = torch.arange(*CHECK, 11, device=dev); yc = F.label(tc, torch.zeros_like(tc)); B, Q = 192, 8; b = torch.arange(B, device=dev).repeat(Q + 1); lam = torch.tensor([0.1, 0.9], device=dev); pin = lambda q, y: (lambda e: torch.maximum(lam * e, (lam - 1) * e))(y[..., None] - q); best = torch.full((24,), 1e9, device=dev); wh = torch.zeros(24, dtype=torch.long); keep = {}; tic = time.time(); w_ = torch.cat([torch.full((B,), 0.5 / B, device=dev), torch.full((B * Q,), 0.5 / (B * Q), device=dev)]); print(f"near seed {seed}: {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters", flush=True)
    for s in range(1, a.steps + 1):
        for q in opt.param_groups: q["lr"] = 1e-3 * min(1, s / 500) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * s / a.steps)))
        t = torch.randint(*TRAIN, (B,), generator=g, device=dev); k = torch.cat([torch.zeros(B, dtype=torch.long, device=dev), torch.randint(1, F.n, (B * Q,), generator=g, device=dev)]); i = inp(D, F, t, k, b); y = F.label(t[b], k)
        with torch.autocast("cuda", dtype=torch.bfloat16): mu, q, sd, fd = net(i[0] + 0.05 * torch.randn_like(i[0]), i[1] + 0.05 * torch.randn_like(i[1]), *i[2:])
        l = (((mu - y) ** 2).mean(1) * w_).sum() + (pin(q, y[:, QH]).mean((1, 2)) * w_).sum() + 0.3 * ((sd.float() - torch.cat([D.maps(t + h) for h in SIDE], 1)) ** 2).mean() + 0.3 * ((fd.float() - torch.cat([F.X[t + h] for h in FS], 1).float()) ** 2).mean(); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        with torch.no_grad():
            for p_, r_ in zip(ema.parameters(), net.parameters()): p_.lerp_(r_, 1 - min(0.999, s / (s + 10)))
        if s % 500 == 0:
            p, q = predict(D, F, [ema], tc); e = ((p - yc) ** 2).mean(0); e[QH] += pin(q, yc[:, QH]).mean((0, 2)); u = e < best; best = torch.where(u, e, best); wh[u.cpu()] = s
            if u.any(): keep[s] = copy.deepcopy(ema.state_dict())
            keep = {k_: v for k_, v in keep.items() if (wh == k_).any()}; torch.save(dict(nets=keep, which=wh, step=s), OUT / f"Near_s{seed}.pt")
            if s % 1000 == 0: r = share(p, yc); print(f"near seed {seed}: {s} loss {l.item():.3f} | 2001-2004 {({f'h{h}': round(r[h - 1].item(), 3) for h in SH})} mean of 24 h {r.mean():.3f} | {time.time() - tic:.0f} s, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        yield s
    print(f"near seed {seed} done, best steps {sorted(set(wh.tolist()))}", flush=True)


class NearModule:
    """best step per hour, seeds averaged, one factor per hour and per side of a range, from 2001-2004 -> deviation from the season in sd: [N,24], [N,6,2]"""
    def __init__(self, D, F, seeds=(0, 1, 2)):
        self.D, self.F = D, F; self.L = []; self.ns = len(seeds)
        for s in seeds:
            o = torch.load(OUT / f"Near_s{s}.pt", map_location=D.dev)
            for k, w in o["nets"].items(): n = Near(D, F).to(D.dev).eval(); n.load_state_dict(w); self.L.append((n, (o["which"] == k).to(D.dev)))
        t = torch.arange(*CHECK, 11, device=D.dev); y = F.label(t, torch.zeros_like(t)); p, d = self.raw(t); self.a = ((p * y).sum(0) / (p * p).sum(0)).clamp(0, 1.5); e = (y - p * self.a)[:, QH]; self.w = torch.stack([torch.quantile(-e / d[..., 0], 0.9, dim=0), torch.quantile(e / d[..., 1], 0.9, dim=0)], 1).clamp(0.2, 5)

    def raw(self, t):
        p, d = torch.zeros(len(t), 24, device=t.device), torch.zeros(len(t), len(QH), 2, device=t.device)
        for n, w in self.L: a, q = predict(self.D, self.F, [n], t); p += a * w / self.ns; d += torch.stack([a[:, QH] - q[..., 0], q[..., 1] - a[:, QH]], -1) * w[QH][None, :, None] / self.ns
        return p, d.clamp(min=1e-3)

    def norm(self, t): p, d = self.raw(t); p = p * self.a; d = d * self.w; c = p[:, QH]; return p, torch.stack([c - d[..., 0], c + d[..., 1]], -1)


def report(D, F, seeds):
    from .outlook3 import TwoModule, Two
    M = NearModule(D, F, seeds); T2 = TwoModule(D, Cells(D)); f = lambda v: " ".join(f"{x:.3f}" for x in v.tolist()); i = [h - 1 for h in SH]
    for nm, r in (("2001-2004 (used for the choice)", CHECK), ("2005-2020", TEST)):
        t = years(D, r, 7); y = F.label(t, torch.zeros_like(t)); p, q = M.norm(t); o, _ = T2.norm(t); o = o[:, :24]; m = lambda v: (v * F.sd[0]).mean(1); print(f"{nm}: share beyond the season at hours {SH}\n   new module {f(share(p, y)[i])}\n   two-level  {f(share(o, y)[i])}\n   mean of both {f(share((p + o) / 2, y)[i])}\n   24-h mean: new {share(m(p), m(y)):.3f} two-level {share(m(o), m(y)):.3f} both {share(m((p + o) / 2), m(y)):.3f}\n   inside 10-90 % {f(((y[:, QH] > q[..., 0]) & (y[:, QH] < q[..., 1])).float().mean(0))}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--steps", type=int, default=20000); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2]); a = ap.parse_args(); D = Data(); F = Fine(D)
    if a.cmd == "train":
        R = [loop(a, s, D, F) for s in a.seeds]
        for _ in range(a.steps + 1):
            for q in R: next(q, None)
    else: report(D, F, a.seeds)
