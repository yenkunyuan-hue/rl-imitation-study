"""Batch 9, M: own outlook from PAST wind and sea level pressure around Kasso (NASA POWER / MERRA-2, the source of our own series). Trained on 1981-2000, checked on 2001-2004;
2005-2020 are never used for fitting or choosing. No roll-out: straight to the mean wind capacity factor of the windows 0-3, 3-6, 6-12, 12-24, 24-48, 48-72, 72-168, 168-336, 336-720 h.
Hour t is known at Kasso (as for the policy); the maps are at least 1 h old (--late 6: at least 7 h). Everything is a deviation from the season (day of year x hour, fitted on 1981-2000).
usage: python -m rl1.outlook train --seed 0 [--late 6] | report [--late 6]"""
import argparse
import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn

from . import params as P

MAPS, OUT = P.ROOT.parent / "maps", P.ROOT / "out" / "outlook"
EDGE = (0, 3, 6, 12, 24, 48, 72, 168, 336, 720); NW = len(EDGE) - 1; LAG = (1, 3, 6, 12, 24); SIDE = (12, 24, 48, 72, 120); CUM = (24, 72, 168, 336, 720)
T0 = np.datetime64("1980-12-31T00")
hour = lambda s: int((np.datetime64(s) - T0) / np.timedelta64(1, "h"))
TRAIN, CHECK, TEST = (hour("1981-02-01"), hour("2000-12-31") - 720), (hour("2001-01-01"), hour("2004-12-30") - 720), (hour("2005-01-01"), hour("2020-12-30") - 720)


def curve(v): return torch.where(v <= 1.5, torch.zeros_like(v), torch.where(v <= 12, (v ** 3 - 1.5 ** 3) / (12 ** 3 - 1.5 ** 3), (v <= 25).to(v.dtype)))


class Data:
    def __init__(self, dev="cuda"):
        self.dev = dev; L = lambda v: torch.from_numpy(np.concatenate([np.load(MAPS / f"{v}_{t}.npy") for t in range(5)])); self.X = torch.stack([L(v) for v in ("U50M", "V50M", "SLP")], 1)      # int16, x 100
        g = np.load(MAPS / "grid.npz"); self.lat, self.lon = g["lat"], g["lon"]; s = [np.load(MAPS / f"site_{t}.npz") for t in range(5)]; i, j = [int(abs(s[0][k] - g["site"][n]).argmin()) for n, k in enumerate(("lat", "lon"))]
        self.site = tuple(int(abs(a - b).argmin()) for a, b in zip((self.lat, self.lon), g["site"])); S = lambda v: torch.from_numpy(np.concatenate([q[v][:, i, j] for q in s]).astype("f4")).to(dev); self.N = len(self.X)
        self.cf = curve(S("WS50M").double()); own = torch.stack([self.cf.float() * 3 - 1, S("U50M") / 6, S("V50M") / 6], 1); self.own = own
        self.cs = torch.cat([torch.zeros(1, device=dev, dtype=torch.float64), self.cf.cumsum(0)]); t = np.arange(self.N); d = (T0 + t.astype("timedelta64[h]")); doy = (d.astype("datetime64[D]") - d.astype("datetime64[Y]").astype("datetime64[D]")).astype(int)
        a, b = torch.tensor(doy * 2 * math.pi / 365.25, device=dev), torch.tensor((t % 24) * 2 * math.pi / 24, device=dev); self.cal = torch.stack([a.sin(), a.cos(), b.sin(), b.cos()], 1).float()
        self.year = torch.tensor(d.astype("datetime64[Y]").astype(int) + 1970, device=dev)
        F = [torch.ones_like(a)]; F += [f(k * a) for k in (1, 2, 3) for f in (torch.sin, torch.cos)]; H = [torch.ones_like(b)] + [f(k * b) for k in (1, 2) for f in (torch.sin, torch.cos)]; self.B = torch.stack([x * y for x in F for y in H[:1]] + [x * y for x in F[:3] for y in H[1:]], 1)            # season basis
        tr = torch.arange(*TRAIN, 7, device=dev); self.mu, self.sd = [torch.zeros(3, len(self.lat), len(self.lon), device=dev) for _ in range(2)]
        self.M = torch.zeros(self.B.shape[1], 3, len(self.lat), len(self.lon), device=dev); y = self.X[tr.cpu()].to(dev).double() / 100; sol = torch.linalg.lstsq(self.B[tr], y.flatten(1)).solution; self.M = sol.view(-1, 3, len(self.lat), len(self.lon)); r = y - (self.B[tr] @ sol).view_as(y); self.sd = r.std(0).mean((1, 2)).float(); A = torch.empty(self.X.shape, dtype=torch.float16, device=dev)
        for q in torch.arange(self.N, device=dev).split(4096): A[q] = ((self.X[q.cpu()].to(dev).float() / 100 - torch.einsum("bk,kcij->bcij", self.B[q].float(), self.M.float())) / self.sd[None, :, None, None]).half()
        self.X = A; del A, r, y; torch.cuda.empty_cache()               # deviation from the season, once for all hours
        Y = self.target(tr); self.C = torch.linalg.lstsq(self.B[tr], Y).solution; self.ysd = (Y - self.B[tr] @ self.C).std(0).float()

    def target(self, t):
        e = torch.tensor(EDGE, device=self.dev); c = self.cs[t[:, None] + 1 + e[None]]; return (c[:, 1:] - c[:, :-1]) / (e[1:] - e[:-1])

    def maps(self, t): return self.X[t].float()

    def season(self, t): return self.B[t] @ self.C                              # [B,9] in capacity factor

    def inputs(self, t, late=0):
        m = torch.cat([self.maps(t - k - late) for k in LAG], 1); h = self.own[t[:, None] + torch.arange(-47, 1, device=self.dev)[None]].flatten(1); j = torch.arange(30, device=self.dev)[None]; e = t[:, None] + 1 - 24 * j; d = ((self.cs[e] - self.cs[e - 24]) / 24).float() * 3 - 1; return m, torch.cat([h, d, self.cal[t]], 1)

    def label(self, t): return ((self.target(t) - self.season(t)).float()) / self.ysd


class Block(nn.Module):
    def __init__(self, c, p): super().__init__(); self.f = nn.Sequential(nn.GroupNorm(8, c), nn.GELU(), nn.Conv2d(c, c, 3, padding=1), nn.GroupNorm(8, c), nn.GELU(), nn.Dropout2d(p), nn.Conv2d(c, c, 3, padding=1))
    def forward(self, x): return x + self.f(x)


class Net(nn.Module):
    def __init__(self, D, c=128, n=6, p=0.2):
        super().__init__(); la, lo = torch.tensor(D.lat).float(), torch.tensor(D.lon).float(); self.register_buffer("pos", torch.stack([((la - 55) / 20)[:, None].expand(-1, len(lo)), ((lo + 12) / 47)[None].expand(len(la), -1)])[None]); self.site = D.site
        self.cin = nn.Conv2d(15 + 2, c, 3, padding=1); self.vec = nn.Sequential(nn.Linear(144 + 30 + 4, 256), nn.GELU(), nn.Dropout(0.3), nn.Linear(256, c)); self.blocks = nn.ModuleList([Block(c, p) for _ in range(n)]); self.side = nn.Conv2d(c, 15, 1)
        self.near = nn.Conv2d(c, 32, 1); self.pool = nn.Conv2d(c, 16, 1); k = 32 * 25 + 16 * 5 * 8 + c; self.head = nn.Sequential(nn.LayerNorm(k + 178), nn.Dropout(0.4), nn.Linear(k + 178, 256), nn.GELU(), nn.Dropout(0.4), nn.Linear(256, NW * 4))

    def feat(self, m, v):
        x = self.cin(torch.cat([m, self.pos.expand(len(m), -1, -1, -1)], 1)) + self.vec(v)[:, :, None, None]
        for b in self.blocks: x = b(x)
        i, j = self.site; pad = nn.functional.pad(self.near(x), (2, 2, 2, 2)); return x, torch.cat([pad[:, :, i:i + 5, j:j + 5].flatten(1), nn.functional.adaptive_avg_pool2d(self.pool(x), (5, 8)).flatten(1), x.mean((2, 3)), v], 1)

    def forward(self, m, v):
        x, f = self.feat(m, v); z = self.head(f).view(-1, NW, 4); q = z[..., 2]; return z[..., 0], torch.stack([q - nn.functional.softplus(z[..., 1]), q, q + nn.functional.softplus(z[..., 3])], -1), self.side(x)


def pin(q, y): l = torch.tensor([0.1, 0.5, 0.9], device=y.device); e = y[..., None] - q; return torch.maximum(l * e, (l - 1) * e)


@torch.no_grad()
def predict(D, nets, t, late):
    """mean over the networks -> mean [N,9], quantiles [N,9,3], both as normalised deviation from the season"""
    a, b = [], []
    for x in t.split(2048):
        m, v = D.inputs(x, late); o = [n(m, v) for n in nets]; a.append(torch.stack([q[0] for q in o]).mean(0)); b.append(torch.stack([q[1] for q in o]).mean(0))
    return torch.cat(a), torch.cat(b)


def cum(D, y): w = (D.ysd * torch.tensor([b - a for a, b in zip(EDGE, EDGE[1:])], device=y.device)); c = (y * w).cumsum(1); return c[:, [EDGE.index(h) - 1 for h in CUM]]


def share(p, y): return 1 - ((p - y) ** 2).mean(0) / (y ** 2).mean(0)


def train(a):
    dev = "cuda"; torch.manual_seed(a.seed); D = Data(); net = Net(D).to(dev); ema = copy.deepcopy(net).requires_grad_(False).eval(); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05); g = torch.Generator(device=dev).manual_seed(a.seed); tc = torch.arange(*CHECK, 11, device=dev); yc = D.label(tc); best = torch.full((NW,), 1e9, device=dev); keep = {}; wh = torch.zeros(NW, dtype=torch.long); tic = time.time()
    print(f"cells {len(D.lat)} x {len(D.lon)}, site cell {D.site}, {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters, sd of the windows {[round(x, 3) for x in D.ysd.tolist()]}", flush=True)
    for s in range(1, a.steps + 1):
        for q in opt.param_groups: q["lr"] = 1e-3 * min(1, s / 500) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * s / a.steps)))
        t = torch.randint(*TRAIN, (256,), generator=g, device=dev); m, v = D.inputs(t, a.late); y = D.label(t); z = torch.cat([D.maps(t + h) for h in SIDE], 1)
        with torch.autocast("cuda", dtype=torch.bfloat16): mu, q, sd = net(m + 0.05 * torch.randn_like(m), v)
        l = ((mu.float() - y) ** 2).mean() + pin(q.float(), y).mean() + 0.5 * ((sd.float() - z) ** 2).mean(); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        with torch.no_grad():
            for p_, q_ in zip(ema.parameters(), net.parameters()): p_.lerp_(q_, 1 - min(0.999, s / (s + 10)))
        if s % 500 == 0:
            p, q = predict(D, [ema], tc, a.late); e = ((p - yc) ** 2).mean(0) + pin(q, yc).mean((0, 2)); u = e < best; best = torch.where(u, e, best); wh[u.cpu()] = s
            if u.any(): keep[s] = copy.deepcopy(ema.state_dict())
            keep = {k: x for k, x in keep.items() if (wh == k).any()}
            if s % 1000 == 0: print(f"{s} loss {l.item():.3f} side {((sd.float() - z) ** 2).mean().item():.3f} | 2001-2004 share by window {[round(x, 3) for x in share(p, yc).tolist()]} cumulated {[round(x, 3) for x in share(cum(D, p), cum(D, yc)).tolist()]} | {time.time() - tic:.0f} s", flush=True)
    OUT.mkdir(exist_ok=True); torch.save(dict(nets=keep, which=wh, late=a.late), OUT / f"M_late{a.late}_s{a.seed}.pt"); print("best step by window", wh.tolist())


class Module:
    """the finished module: per window the step that was best on 2001-2004, seeds averaged, then one factor per window (mean) and one per window (width) fitted on 2001-2004"""
    def __init__(self, D, late=0, seeds=(0, 1, 2)):
        self.D, self.late = D, late; self.L = []
        for s in seeds:
            o = torch.load(OUT / f"M_late{late}_s{s}.pt", map_location=D.dev)
            for k, w in o["nets"].items(): n = Net(D).to(D.dev).eval(); n.load_state_dict(w); self.L.append((n, (o["which"] == k).to(D.dev), s))
        self.ns = len(seeds); self.a = torch.ones(NW, device=D.dev); self.w = torch.ones(NW, 2, device=D.dev); t = torch.arange(*CHECK, 11, device=D.dev); y = D.label(t); p, q = self(t); self.a = ((p * y).sum(0) / (p * p).sum(0)).clamp(0, 1.5); q = q - p[..., None]
        p = p * self.a; self.shift = 0; e = y - p; lo, hi = torch.quantile(e / (-q[..., 0]).clamp(min=1e-3), 0.1, dim=0), torch.quantile(e / q[..., 2].clamp(min=1e-3), 0.9, dim=0); self.w = torch.stack([-lo, hi], 1).clamp(0.3, 3)

    @torch.no_grad()
    def __call__(self, t):
        A, Q = [], []
        for x in t.split(2048):
            m, v = self.D.inputs(x, self.late); p = torch.zeros(len(x), NW, device=t.device); q = torch.zeros(len(x), NW, 3, device=t.device)
            for n, w, _ in self.L: a, b, _ = n(m, v); p += a * w / self.ns; q += b * w[None, :, None] / self.ns
            d = q - p[..., None]; p = p * self.a; A.append(p); Q.append(torch.stack([p + d[..., 0].clamp(max=-1e-3) * self.w[:, 0], p + d[..., 1], p + d[..., 2].clamp(min=1e-3) * self.w[:, 1]], -1))
        return torch.cat(A), torch.cat(Q)


def report(a):
    D = Data(); M = Module(D, a.late); f = lambda x: " / ".join(f"{q:.2f}" for q in x.tolist()); print("late", a.late, "| factors", [round(x, 2) for x in M.a.tolist()], "widths", [[round(q, 2) for q in x] for x in M.w.tolist()])
    for nm, r in (("2001-2004 (used for the choice)", CHECK), ("2005-2020", TEST)):
        t = torch.arange(*r, 7, device=D.dev); t = t[(D.year[t] != 2014) & (D.year[t] != 2015)]; y = D.label(t); p, q = M(t); cv = ((y > q[..., 0]) & (y < q[..., 2])).float().mean(0); print(f"{nm}, {len(t)} hours\n   share beyond season by window {'/'.join(map(str, EDGE[1:]))} h: {f(share(p, y))}\n   cumulated {'/'.join(map(str, CUM))} h: {f(share(cum(D, p), cum(D, y)))}\n   inside 10-90 %: {f(cv)}")
        if r is TEST:
            Y = D.year[t]; s = torch.stack([share(cum(D, p[Y == k]), cum(D, y[Y == k])) for k in torch.unique(Y)]); print("   cumulated, worst / best year:", f(s.amin(0)), "|", f(s.amax(0)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--late", type=int, default=0); ap.add_argument("--steps", type=int, default=8000); a = ap.parse_args(); {"train": train, "report": report}[a.cmd](a)
