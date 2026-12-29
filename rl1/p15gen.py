"""Batch 15, section 1: courses at all scales. One course = 7 day means of the wind first, then the 72 hours inside the first three days (day means met exactly).
Three generators, cross-fitted on 1981-2004: number g learns the years with (year - 1981) % 3 != g and issues the courses of the others; 2005-2020 get the three in equal parts. Fixed number of steps, no choice of a saved point.
usage: python -m rl1.p15gen train [--steps 500] | check | issue        -> out/outlook/N15_g{g}.pt, out/p15/wind_{year}.pt (day path and hours, uint8), renewed every 3 hours with the same noise all the year"""
import argparse
import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn

from . import params as P
from .outlook import CHECK, OUT as OO, SIDE, T0, TRAIN, Data
from .outlook2 import Cells
from .outlook3 import Net2, calmlen, es, esall, future, maps

PO = P.ROOT / "out" / __import__("os").environ.get("P15", "p15"); HC, ND, NC, STEP = 72, 7, 256, 1 if PO.name.startswith("p15wh") else 3; OLD = tuple(range(1981, 2005)); NEW = tuple(y for y in range(2005, 2021) if y not in (2014, 2015))
SPAN = (TRAIN[0], CHECK[1])


def start(y): return int((np.datetime64(f"{y}-01-01T00") - T0) / np.timedelta64(1, "h"))


def squash(l): return (1.04 * torch.sigmoid(l) - 0.02).clamp(0, 1)


def fit_mean(l, m):
    """l [B,24] logits, m [B] -> hours with exactly the mean m; gradient to both"""
    with torch.no_grad():
        a, b = torch.full_like(m, -14), torch.full_like(m, 14)
        for _ in range(16): c = (a + b) / 2; u = squash(l + c[:, None]).mean(1) < m; a, b = torch.where(u, c, a), torch.where(u, b, c)
        c = (a + b) / 2; s = torch.sigmoid(l + c[:, None]); k = (1.04 * s * (1 - s) * ((1.04 * s > 0.02) & (1.04 * s < 1.02))).mean(1).clamp(min=0.02)
    return squash(l + (c - (squash(l + c[:, None]).mean(1) - m) / k)[:, None])


class Nest(Net2):
    Z = 32; wide = None

    def __init__(self, D):
        super().__init__(D, 256 + 18 * 64); z = self.Z; self.d0 = nn.Linear(256 + z + 1, 256); self.dr = nn.ModuleList([nn.Sequential(nn.Linear(256 + z, 256), nn.GELU(), nn.Linear(256, 256)) for _ in range(2)]); self.dl = nn.Linear(256, ND)
        self.mod = nn.ModuleList([nn.Linear(z, 128) for _ in range(4)]); self.con = nn.ModuleList([nn.Conv1d(64, 64, 5, padding=2) for _ in range(4)]); self.res = nn.ModuleList([nn.Conv1d(64, 64, 5, padding=2) for _ in range(4)]); self.last = nn.Conv1d(64, 1, 3, padding=1); self.loc = nn.Conv1d(4, 64, 1); self.path = nn.Conv1d(4, 64, 1)
        for q in self.mod: nn.init.normal_(q.weight, std=0.3)
        h = torch.arange(1, HC + 1).float(); self.stay = nn.Parameter(torch.stack([torch.exp(-h / 6), torch.exp(-h / 3) * 0.5]))                                    # how long the present wind, and its last change, are felt

    def noise(self, m, gen=None):
        """m draws: day path, four stages, local"""
        r = lambda *s: torch.randn(s, device=self.stay.device, generator=gen); return [r(m, self.Z) for _ in range(3)], [r(m, self.Z) for _ in range(4)], [r(m, 4, L) for L in (18, 36, 72, 72)]

    def draw(self, h, w, n, q=None, wide=None):
        """h [N,..] head, w [N,182] own past (hours first, cf * 3 - 1) -> day means [N,n,7], hours [N,n,72]"""
        N = len(h); h = h.float(); ex = lambda x: x[:, None].expand((N, n) + x.shape[1:]).flatten(0, 1); zd, z, e = self.noise(N * n) if q is None else [[v[None].expand((N,) + v.shape).flatten(0, 1) for v in u] for u in q]
        now = ((w[:, 0:144].view(N, 48, 3)[:, :, 0].float() + 1) / 3).clamp(0, 1); day0 = now[:, -24:].mean(1, keepdim=True); lg = lambda x: torch.logit(x.clamp(0.02, 0.98)); hd = ex(h[:, :256]); d0 = ex(day0); x = self.d0(torch.cat([hd, zd[0], d0], 1))
        for f, v in zip(self.dr, zd[1:]): x = x + f(torch.cat([x, v], 1))
        ld = self.dl(nn.functional.gelu(x)).float()
        if wide is not None: v = ld.view(N, n, ND); mu = v.mean(1, keepdim=True); ld = (mu + (v - mu) * wide).view(N * n, ND)                          # width of the day path, from years the generator did not see
        dm = squash(ld); a = torch.cat([d0, dm[:, :4]], 1); j = torch.arange(18, device=h.device); b = j // 6; c = torch.stack([a[:, b], a[:, b + 1], a[:, b + 2], ((j % 6).float() / 5)[None].expand(N * n, -1)], 1); x = ex(h[:, 256:]).view(N * n, 64, 18) + self.path(c * 2 - 0.7)
        for i in range(4):
            if i in (1, 2): x = x.repeat_interleave(2, 2)
            a, b = self.mod[i](z[i]).chunk(2, 1); y = self.con[i](nn.functional.gelu(x * (1 + a[..., None]) + b[..., None])); x = x + self.res[i](nn.functional.gelu(y + self.loc(e[i]) * 0.3))
        l = self.last(nn.functional.gelu(x))[:, 0].float() + ex(lg(now[:, -1:]) * self.stay[0] + (lg(now[:, -1:]) - lg(now[:, -4:-3])) * self.stay[1]); return dm.view(N, n, ND), fit_mean(l.reshape(-1, 24), dm[:, :3].reshape(-1)).view(N, n, HC)

    def forward(self, *q, n=8, noise=None): f, s = self.feat(*q); h = self.head(f); h = torch.cat([nn.functional.dropout(h[:, :256], 0.3, self.training), h[:, 256:]], 1); return self.draw(h, q[-1], n, noise, self.wide) + (s,)


def pathscore(x, y): k = torch.arange(1, ND + 1, device=y.device); c = lambda v: v.cumsum(-1) / k; return es(x, y) + es(c(x), c(y)) + es(x[..., 3:].mean(-1, keepdim=True), y[..., 3:].mean(-1, keepdim=True)) + es(x.mean(-1, keepdim=True), y.mean(-1, keepdim=True))


def score(x, d, y): return esall(x, y[:, :HC]) + pathscore(d, y.view(len(y), ND, 24).mean(2))


def pool(D, g, inside, step=1):
    """hours of 1981-2004 whose past day and next 168 h lie in years of the group (inside) or of the other two"""
    t = torch.arange(*SPAN, step, device=D.dev); own = lambda q: ((D.year[q] - 1981) % 3 == g) == inside; return t[own(t - 24) & own(t) & own(t + 168)]


def train(a):
    D = Data(); S = Cells(D); R = [one(a, g, D, S) for g in range(3)]
    for _ in range(a.steps + 1):
        for q in R: next(q, None)


def one(a, g, D, S):
    dev = D.dev; torch.manual_seed(g); net = Nest(D).to(dev); ema = copy.deepcopy(net).requires_grad_(False).eval(); opt = torch.optim.AdamW([dict(params=[p for n, p in net.named_parameters() if n != "stay"], k=1.0), dict(params=[net.stay], k=20.0, weight_decay=0.0)], lr=a.lr, weight_decay=0.05); gen = torch.Generator(device=dev).manual_seed(g); pl = pool(D, g, False); tc = pool(D, g, True, 47); yc = future(S, tc, torch.zeros_like(tc), 168); B, Q = 256, 4; b = torch.arange(B, device=dev).repeat(Q + 1); t0 = torch.zeros(B, dtype=torch.long, device=dev); tic = time.time()
    print(f"generator {g}: {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters, {len(pl)} hours, checked on {len(tc)} hours of its own left-out years", flush=True)
    for s in range(1, a.steps + 1):
        for q in opt.param_groups: q["lr"] = q["k"] * a.lr * min(1, s / 200) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * s / a.steps)))
        t = pl[torch.randint(len(pl), (B,), generator=gen, device=dev)]; k = torch.cat([t0, torch.randint(1, S.n, (B * Q,), generator=gen, device=dev)]); T = t[b]; m = maps(D, t); w = S.past(T, k)
        with torch.autocast("cuda", dtype=torch.bfloat16): d, x, sd = net(m + 0.05 * torch.randn_like(m), D.cal[t], S.ij[k], b, w)
        y = future(S, T, k, 168); l = 5 * (0.5 * score(x[:B], d[:B], y[:B]) + 0.5 * score(x[B:], d[B:], y[B:])) + 0.5 * ((sd.float() - torch.cat([D.maps(t + h) for h in SIDE], 1)) ** 2).mean(); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        with torch.no_grad():
            for p_, r_ in zip(ema.parameters(), net.parameters()): p_.lerp_(r_, 1 - min(0.995, s / (s + 10)))
        if s in (20, 50) or s % 250 == 0:
            d, x = sample(D, S, [ema], tc, 32); f = lambda h, p: 1 - ((p - yc[:, :h].mean(1)) ** 2).mean().item() / yc[:, :h].mean(1).var().item(); e = esall(x, yc[:, :HC]).item(); print(f"generator {g}: {s} loss {l.item():.3f} | left-out years: hours {e:.4f} path {pathscore(d, yc.view(-1, ND, 24).mean(2)).item():.4f}, explained 24 / 72 / 168 h {f(24, x[..., :24].mean((1, 2))):.2f} {f(72, x.mean((1, 2))):.2f} {f(168, d.mean((1, 2))):.2f} | {time.time() - tic:.0f} s, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        yield s
    None if a.smoke else torch.save(dict(net=ema.state_dict(), steps=a.steps), OO / f"N15_g{g}.pt")


@torch.no_grad()
def sample(D, S, nets, t, n, noise=None):
    A, X = [], []; part = [n // len(nets) + (i < n % len(nets)) for i in range(len(nets))]
    for x in t.split(256):
        k = torch.zeros_like(x); q = (maps(D, x), D.cal[x], S.ij[k], torch.arange(len(x), device=x.device), S.past(x, k)); o = [v(*q, n=p, noise=None if noise is None else noise[i]) for i, (v, p) in enumerate(zip(nets, part))]; A.append(torch.cat([v[0] for v in o], 1)); X.append(torch.cat([v[1] for v in o], 1))
    return torch.cat(A), torch.cat(X)


def nets(D, cal=True):
    o = []
    for g in range(3): n = Nest(D).to(D.dev).eval(); n.load_state_dict(torch.load(OO / f"N15_g{g}.pt", map_location=D.dev)["net"]); o.append(n)
    if cal and (OO / "N15_wide.pt").exists(): w = torch.load(OO / "N15_wide.pt", map_location=D.dev); [setattr(n, "wide", w) for n in o]
    return o


@torch.no_grad()
def calibrate(a):
    """one width factor per day of the path for all three generators: the mean over days 1..b holds 80 % of the truth between 10 and 90 % of the courses, on 1981-2004, every year by the generator that did not see it"""
    D = Data(); S = Cells(D); N = nets(D, False); L, Y = [], []; torch.manual_seed(2)
    for g in range(3): t = pool(D, g, True, 29); d, _ = sample(D, S, [N[g]], t, NC); L.append(torch.logit(((d + 0.02) / 1.04).clamp(1e-4, 1 - 1e-4))); Y.append(future(S, t, torch.zeros_like(t), 168).view(-1, ND, 24).mean(2))
    l, y = torch.cat(L), torch.cat(Y); mu = l.mean(1, keepdim=True); f = torch.ones(ND, device=D.dev); d = squash(l).mean(1); print("slope of the truth on the mean of the courses, day 1 .. 7", [round((((d[:, b] - d[:, b].mean()) * (y[:, b] - y[:, b].mean())).sum() / ((d[:, b] - d[:, b].mean()) ** 2).sum()).item(), 2) for b in range(ND)])
    ins = lambda f, b: (lambda c, z: (lambda q: ((z >= q[0]) & (z <= q[1])).float().mean().item())(torch.quantile(c, torch.tensor([.1, .9], device=c.device), dim=1)))(squash(mu + (l - mu) * f)[:, :, :b + 1].mean(2), y[:, :b + 1].mean(1)); print("mean of days 1..b inside before", [round(ins(f, b), 3) for b in range(ND)])
    for b in range(ND):
        lo, hi = 0.5, 4.0
        for _ in range(12): f[b] = (lo + hi) / 2; lo, hi = (f[b].item(), hi) if ins(f, b) < 0.8 else (lo, f[b].item())
    print("factors", [round(v, 2) for v in f.tolist()], "inside after", [round(ins(f, b), 3) for b in range(ND)], flush=True); torch.save(f.cpu(), OO / "N15_wide.pt")


MEAN, FIX = [OO / (__import__("os").environ.get("P15M", "") + n) for n in ("Mean15.pt", "N15_fix.pt")]; NB = 5                                            # finished mean; widths


def lgt(x): return torch.logit(x.clamp(0.004, 0.996))


def shift(z, m):
    """z [N,C,L] logits, m [N,L]: one shift per column so that the mean over the courses is m"""
    lo, hi = torch.full_like(m, -8), torch.full_like(m, 8)
    for _ in range(20): c = (lo + hi) / 2; up = torch.sigmoid(z + c[:, None]).mean(1) < m; lo, hi = torch.where(up, c, lo), torch.where(up, hi, c)
    return torch.sigmoid(z + c[:, None])


def lead(d, x): return torch.cat([x[..., :24], d[..., 1:]], -1)                                    # 24 hours, then the means of days 2-7


def width(o, m): c = torch.stack([torch.bucketize(m[:, i].contiguous(), o["edge"][i].contiguous()) for i in range(30)], 1); return o["f"][torch.arange(30, device=m.device)[None], c]


def centred(d, x, m, o):
    """the generator gives only the shape: every lead hour of day 1 and every day mean of days 2-7 gets the module's mean m [N,31] and a width fitted to the module's error; the hours of days 2 and 3 keep their shape inside the moved day means"""
    m = torch.cat([m[:, :24], m[:, 25:31]], 1).clamp(0.005, 0.995); z = lgt(lead(d, x)); mu = z.mean(1, keepdim=True); v = shift(mu + (z - mu) * width(o, m)[:, None], m); h = fit_mean(torch.logit(((x[..., 24:] + 0.02) / 1.04).clamp(1e-3, 1 - 1e-3)).reshape(-1, 24), v[..., 24:26].reshape(-1)).view(x[..., 24:].shape); return torch.cat([v[..., :24].mean(-1, keepdim=True), v[..., 24:]], -1), torch.cat([v[..., :24], h], -1)


def meanof(M, D, t): y = D.year[t]; return torch.stack([M[int(b)][int(a) - start(int(b))] for a, b in zip(t.tolist(), y.tolist())]).to(D.dev).float()


@torch.no_grad()
def fitwidth(a):
    """widths on 1981-2004 only, every year by the generator and the module that did not see it: per lead hour (day mean) and fifth of the mean, root mean square spread of the courses = root mean square error of the mean; smoothed over the lead hours"""
    D = Data(); S = Cells(D); N = nets(D, False); M = torch.load(MEAN); V, Y, Q = [], [], []; torch.manual_seed(2)
    for g in range(3): t = pool(D, g, True, 13); d, x = sample(D, S, [N[g]], t, 128); f = future(S, t, torch.zeros_like(t), 168); V.append(lgt(lead(d, x))); Y.append(torch.cat([f[:, :24], f.view(-1, ND, 24).mean(2)[:, 1:]], 1)); q = meanof(M, D, t); Q.append(torch.cat([q[:, :24], q[:, 25:31]], 1).clamp(0.005, 0.995))
    z, y, m = torch.cat(V), torch.cat(Y), torch.cat(Q); mu = z.mean(1, keepdim=True); e = torch.quantile(m, torch.linspace(0, 1, NB + 1, device=D.dev)[1:-1], dim=0).T.contiguous(); o = dict(edge=e, f=torch.ones(30, NB, device=D.dev)); c = torch.stack([torch.bucketize(m[:, i].contiguous(), e[i]) for i in range(30)], 1); er = torch.stack([torch.stack([((m[:, i] - y[:, i]) ** 2)[c[:, i] == j].mean() for j in range(NB)]) for i in range(30)]); lo, hi = torch.full((30, NB), 0.02, device=D.dev), torch.full((30, NB), 6.0, device=D.dev)
    for _ in range(12):
        o["f"] = (lo + hi) / 2; v = shift(mu + (z - mu) * width(o, m)[:, None], m).var(1); s = torch.stack([torch.stack([v[:, i][c[:, i] == j].mean() for j in range(NB)]) for i in range(30)]); up = s < er; lo, hi = torch.where(up, o["f"], lo), torch.where(up, hi, o["f"])
    l = o["f"].log(); k = l.clone(); k[1:23] = (l[0:22] + 2 * l[1:23] + l[2:24]) / 4; o["f"] = k.exp(); torch.save({n: v.cpu() for n, v in o.items()}, FIX); print(len(m), "hours. factors by fifth of the mean (calm .. windy) and error:"); [print(f"   {'hour' if i < 24 else 'day'} {i + 1 if i < 24 else i - 22}: " + " ".join(f"{v:.2f}" for v in o["f"][i].tolist()) + " | " + " ".join(f"{v:.3f}" for v in er[i].sqrt().tolist())) for i in range(30)]


@torch.no_grad()
def table(a):
    """the check before P starts, read from the issued files: new courses against the old repaired ones (GMcf)"""
    from .common import FOLD
    D = Data(); S = Cells(D); LH = [1, 2, 3, 6, 12, 24, 48, 72]; A, C = {}, {}
    def add(n, x, d, y):
        yd = y.view(len(y), ND, 24).mean(2); m = x.mean(1); e = [((m[:, h - 1] - y[:, h - 1]) ** 2).mean() for h in LH] + [((d[..., b].mean(1) - yd[:, b]) ** 2).mean() for b in range(d.shape[2])]; s = [x[..., h - 1].var(1).mean() for h in LH] + [d[..., b].var(1).mean() for b in range(d.shape[2])]; A.setdefault(n, []).append(torch.stack([torch.stack(e), torch.stack(s)]))
        r = []
        for p, q in [(x[..., h - 1], y[:, h - 1]) for h in (1, 3, 6, 12)] + [(d[..., :b].mean(-1), yd[:, :b].mean(1)) for b in (1, 3, 7) if b <= d.shape[2]] + [(calmlen(x), calmlen(y[:, :HC]))]: u = torch.quantile(p.float(), torch.tensor([.1, .9], device=p.device), dim=1); r.append(torch.stack([((q >= u[0] - 1e-3) & (q <= u[1] + 1e-3)).float().mean(), (q < u[0] - 1e-3).float().mean()]))
        C.setdefault(n, []).append(torch.stack(r))
    for y in OLD + NEW:
        t = start(y) + torch.arange(0, 8760, STEP, device=D.dev); ok = (t > 721) & (t < D.N - 170); t = t[ok]; f = future(S, t, torch.zeros_like(t), 168); o = torch.load(PO / f"wind_{y}.pt"); g = lambda v: v.to(D.dev)[ok].float() / 255; add("new 1981-2004" if y < 2005 else "new 2005-2020", g(o["hour"]), g(o["day"]), f)
        if y >= 2005: x = g(torch.load(OO / f"courses_GMcf_{next(k for k in FOLD if y in FOLD[k])}.pt")[y][0]); add("old repaired 2005-2020", x, x.view(len(x), -1, 3, 24).mean(3), f)
    r = lambda v: " ".join(f"{q:.3f}" for q in v.tolist()); R = {n: torch.stack(v).mean(0).sqrt() for n, v in A.items()}; print("lead hours", LH, "| 24-h means of days 1.."); [print(f"{n}\n   error        {r(v[0][:8])} | {r(v[0][8:])}\n   spread/error {r((v[1] / v[0])[:8])} | {r((v[1] / v[0])[8:])}") for n, v in R.items()]
    q, w, h = R["new 2005-2020"][0], R["old repaired 2005-2020"][0], R["new 1981-2004"][0]; print("error new / old repaired, 2005-2020:", r(q[:11] / w), "\nerror 1981-2004 / 2005-2020 (new): ", r(h / q)); print("truth inside 10-90 % / below 10 %: hours 1 3 6 12 | sums 24 72 (168) h | longest calm"); [print(f"   {n:24s}", " ".join(f"{i:.2f}/{l:.2f}" for i, l in torch.stack(v).mean(0).tolist())) for n, v in C.items()]


def cover(d, x, y):
    """sums over 6 / 24 / 72 / 168 h and the longest calm: truth inside 10-90 % of the courses, below the 10 %, in all hours and in the calmest tenth of that sum BY THE COURSES' MEAN (known when issued) and by the truth"""
    yd = y.view(len(y), ND, 24).mean(2); r = {}
    for n, a, b in (("1 h", x[..., 0], y[:, 0]), ("6 h", x[..., :6].mean(-1), y[:, :6].mean(1)), ("24 h", d[..., 0], yd[:, 0]), ("72 h", d[..., :3].mean(-1), yd[:, :3].mean(1)), ("168 h", d.mean(-1), yd.mean(1)), ("days 4-7", d[..., 3:].mean(-1), yd[:, 3:].mean(1)), ("longest calm", calmlen(x), calmlen(y[:, :HC]))):
        q = torch.quantile(a, torch.tensor([.1, .9], device=a.device), dim=1); i, lo = ((b >= q[0]) & (b <= q[1])).float(), (b < q[0]).float(); m = a.mean(1); k = m <= torch.quantile(m, 0.1); kt = b <= torch.quantile(b, 0.1); r[n] = [v.item() for v in (i.mean(), lo.mean(), i[k].mean(), lo[k].mean(), i[kt].mean(), a.mean() - b.mean(), ((m - b) ** 2).mean().sqrt(), torch.corrcoef(torch.stack([m, b]))[0, 1])]
    return r


@torch.no_grad()
def check(a):
    D = Data(); S = Cells(D); N = nets(D); z = lambda t: torch.zeros_like(t); show = lambda nm, r: print(f"{nm}\n   {'':13s} inside 10-90 % / below 10 % | calmest tenth by the courses: inside / below | calmest tenth by truth: inside | mean error | error of the mean | correlation\n" + "\n".join(f"   {k:13s} {v[0]:.3f} {v[1]:.3f} | {v[2]:.3f} {v[3]:.3f} | {v[4]:.3f} | {v[5]:+.3f} | {v[6]:.3f} | {v[7]:.3f}" for k, v in r.items()), flush=True)
    O = [], [], []; torch.manual_seed(1)
    for g in range(3): t = pool(D, g, True, 23); d, x = sample(D, S, [N[g]], t, NC); [o.append(v) for o, v in zip(O, (d, x, t))]
    d, x, t = [torch.cat(v) for v in O]; y = future(S, t, z(t), 168); show(f"1981-2004, every year by the generator that did not see it, {len(t)} hours", cover(d, x, y)); k = D.year[t] > 2000; show(f"of these 2001-2004, {int(k.sum())} hours", cover(d[k], x[k], y[k])); print("hour-to-hour change, sd: courses", round((x[..., 1:] - x[..., :-1]).std().item(), 3), "truth", round((y[:, 1:HC] - y[:, :HC - 1]).std().item(), 3), "| hours below 0.1:", round((x < .1).float().mean().item(), 3), round((y[:, :HC] < .1).float().mean().item(), 3), "above 0.6:", round((x > .6).float().mean().item(), 3), round((y[:, :HC] > .6).float().mean().item(), 3), "| score of the hours", round(esall(x[:, :32], y[:, :HC]).item(), 4))
    t = torch.arange(start(2005), start(2020) + 8000, 31, device=D.dev); t = t[(D.year[t] != 2014) & (D.year[t] != 2015)]; d, x = sample(D, S, N, t, NC); y = future(S, t, z(t), 168); show(f"2005-2020 (only reported), three generators, {len(t)} hours", cover(d, x, y)); print("score of the hours", round(esall(x[:, :32], y[:, :HC]).item(), 4))
    for g in range(3): d, x = sample(D, S, [N[g]], t, NC); show(f"2005-2020, generator {g} alone", cover(d, x, y)); print("score of the hours", round(esall(x[:, :32], y[:, :HC]).item(), 4))


@torch.no_grad()
def issue(a):
    PO.mkdir(exist_ok=True); D = Data(); S = Cells(D); N = nets(D, False); gen = torch.Generator(device=D.dev).manual_seed(15); q1 = [n.noise(NC, gen) for n in N]; part = (86, 85, 85); q3 = [n.noise(p, gen) for n, p in zip(N, part)]; tic = time.time(); M = torch.load(MEAN); o = {n: v.to(D.dev) for n, v in torch.load(FIX).items()}; f8 = lambda v: (v * 255).round().byte().cpu()
    for y in (OLD + NEW)[a.part::4]:
        t = (start(y) + torch.arange(0, 8760, STEP, device=D.dev)).clamp(min=721, max=D.N - 1); d, x = sample(D, S, [N[(y - 1981) % 3]] if y < 2005 else N, t, NC, [q1[(y - 1981) % 3]] if y < 2005 else q3); c = [centred(d[i], x[i], M[y].to(D.dev).float()[(t[i] - start(y)).clamp(0, 8759)], o) for i in torch.arange(len(t), device=D.dev).split(512)]; d, x = torch.cat([v[0] for v in c]), torch.cat([v[1] for v in c]); torch.save(dict(day=f8(d), hour=f8(x), cf=D.cf[start(y):start(y) + 8760 + 168].float().cpu()), PO / f"tmp_{y}.pt"); (PO / f"tmp_{y}.pt").rename(PO / f"wind_{y}.pt"); print(y, f"mean {x.mean():.3f}, {time.time() - tic:.0f} s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--steps", type=int, default=500); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--part", type=int, default=0); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args(); dict(train=train, calibrate=calibrate, check=check, issue=issue, fitwidth=fitwidth, table=table)[a.cmd](a)
