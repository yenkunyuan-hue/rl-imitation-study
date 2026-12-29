"""Batch 10. Two modules on the encoder of (a) (rl1/outlook2.py), targets at all cells over Europe, real years 1981-2000, choice on 2001-2004, 2005-2020 only reported; no external forecast, no generated series.
two : two-level outlook. Wind cf of each of the next 24 hours; days 1..7 (24-h blocks from now): mean, share of calm hours (cf < 0.1), share of strong hours (cf > 0.6), chance that a calm runs across the
      end of the day (3 hours before and 3 after all < 0.1). 10 / 90 % for hours 3 6 9 12 18 24 and for the 7 day means. 24 + 28 numbers, 13 ranges.
gm  : generator of 72-h courses, one pass: encoder + noise -> 72 hourly cf; loss = energy score of 8 samples on the hours and on 6-h and 24-h means.
usage: python -m rl1.outlook3 two [--steps 12000] | tworeport | gm [--steps 12000] [--nomap] | gmreport [--nomap]"""
import argparse
import copy
import math
import time

import torch
import torch.nn as nn

from .outlook import CHECK, LAG, OUT, SIDE, TEST, TRAIN, Data, share
from .outlook2 import Cells, NetA

HQ = (3, 6, 9, 12, 18, 24); ND = 7; NT = 24 + 4 * ND; QI = [h - 1 for h in HQ] + list(range(24, 24 + ND)); NQ = len(QI); CALM, STRONG = 0.1, 0.6; HC = 72; NOMAP = False
SHOW = {"h1": 0, "h3": 2, "h6": 5, "h12": 11, "h24": 23, **{f"day{i + 1}": 24 + i for i in range(ND)}, **{f"calm{i + 1}": 31 + i for i in range(ND)}, **{f"strong{i + 1}": 38 + i for i in range(ND)}, **{f"across{i + 1}": 45 + i for i in range(ND)}}


def targets(x):
    """x [N,171] cf of the hours t+1 .. t+171 -> [N,52]"""
    d = x[:, :24 * ND].view(-1, ND, 24); lo = (x < CALM).float(); a = torch.stack([lo[:, 24 * (i + 1) - 3:24 * (i + 1) + 3].amin(1) for i in range(ND)], 1); return torch.cat([x[:, :24], d.mean(2), (d < CALM).float().mean(2), (d > STRONG).float().mean(2), a], 1)


def future(S, t, k, n): return ((S.o[t[:, None] + torch.arange(1, n + 1, device=t.device)[None], k[:, None], 0].float() + 1) / 3).clamp(0, 1)


class Two:
    """labels: deviation from the season of the cell, in its sd"""
    def __init__(self, D, S):
        self.D, self.S = D, S; t = torch.arange(*TRAIN, 11, device=D.dev); self.C, self.sd = [], []; B = D.B[t]; inv = torch.linalg.pinv(B)
        for k in range(S.n): y = targets(future(S, t, torch.full_like(t, k), 171)).double(); c = inv @ y; self.C.append(c.float()); self.sd.append((y - B @ c).std(0).float().clamp(min=0.02))
        self.C, self.sd = torch.stack(self.C), torch.stack(self.sd)

    def season(self, t, k): return torch.einsum("bk,bkw->bw", self.D.B[t].float(), self.C[k])

    def label(self, t, k): return (targets(future(self.S, t, k, 171)) - self.season(t, k)) / self.sd[k]


def maps(D, t, late=0): return torch.cat([D.maps(t - l - late) for l in LAG], 1)


class Net2(NetA):
    """encoder of (a) with another head"""
    def __init__(self, D, out, hid=512):
        super().__init__(D); self.nomap = NOMAP; k = 182 if NOMAP else self.head[0].normalized_shape[0]; self.head = nn.Sequential(nn.LayerNorm(k), nn.Dropout(0.3), nn.Linear(k, hid), nn.GELU(), nn.Dropout(0.3), nn.Linear(hid, out)); self.k = k

    def feat(self, m, cal, ij, b, w):
        if self.nomap: return w, None                                           # own past of the cell only, no map
        x = self.cin(torch.cat([m, self.pos.expand(len(m), -1, -1, -1)], 1)) + self.vec(cal)[:, :, None, None]
        for f in self.blocks: x = f(x)
        n = nn.functional.pad(self.near(x), (2, 2, 2, 2)); o = torch.arange(5, device=m.device); i, j = ij[:, 0, None, None] + o[None, :, None], ij[:, 1, None, None] + o[None, None]; a = n[b[:, None, None], :, i, j].flatten(1); g = torch.cat([nn.functional.adaptive_avg_pool2d(self.pool(x), (5, 8)).flatten(1), x.mean((2, 3))], 1)[b]; return torch.cat([a, g, w], 1), self.side(x)

    def forward(self, *q):
        f, s = self.feat(*q); z = self.head(f).float(); m = z[:, :NT]; sp = nn.functional.softplus(z[:, NT:]).view(-1, NQ, 2); c = m[:, QI].detach(); return m, torch.stack([c - sp[..., 0], c + sp[..., 1]], -1), s


class Gen(Net2):
    """noise -> course: the hidden vector becomes 18 steps x 64 channels, three stages of 1-d convolution up to 72 hours, noise joins at every stage"""
    Z = 32

    def __init__(self, D):
        super().__init__(D, 18 * 64); self.mod = nn.ModuleList([nn.Linear(self.Z, 128) for _ in range(4)]); self.con = nn.ModuleList([nn.Conv1d(64, 64, 5, padding=2) for _ in range(4)]); self.res = nn.ModuleList([nn.Conv1d(64, 64, 5, padding=2) for _ in range(4)]); self.last = nn.Conv1d(64, 1, 3, padding=1); self.loc = nn.Conv1d(4, 64, 1)
        for q in self.mod: nn.init.normal_(q.weight, std=0.3)

    def draw(self, h, n):
        """h [N,18*64] -> [N,n,72] cf"""
        N = len(h); x = h.view(N, 1, 64, 18).expand(N, n, 64, 18).flatten(0, 1); z = torch.randn(N * n, self.Z, device=h.device)
        for i in range(4):
            if i in (1, 2): x = x.repeat_interleave(2, 2)
            a, b = self.mod[i](z).chunk(2, 1); y = self.con[i](nn.functional.gelu(x * (1 + a[..., None]) + b[..., None])); e = torch.randn(len(y), 4, y.shape[2], device=y.device); x = x + self.res[i](nn.functional.gelu(y + self.loc(e) * 0.3))
        return (torch.sigmoid(self.last(nn.functional.gelu(x))[:, 0].float()) * 1.1 - 0.05).view(N, n, HC)

    def forward(self, *q, n=8): f, s = self.feat(*q); return self.draw(self.head(f), n), s


def es(x, y):
    """energy score, unbiased in the number of samples: x [N,n,K], y [N,K], distance per root of K"""
    K, n = x.shape[2], x.shape[1]; d = lambda v: (v.pow(2).sum(-1) / K + 1e-6).sqrt(); return d(x - y[:, None]).mean() - d(x[:, :, None] - x[:, None]).sum((1, 2)).mean() / (2 * n * (n - 1)) + 1e-3 / (2 * (1))


def esall(x, y): m = lambda v, k: v.unflatten(-1, (HC // k, k)).mean(-1); return es(x, y) + es(m(x, 6), m(y, 6)) + 2 * es(m(x, 24), m(y, 24))


def warm(net, D, seed):
    """encoder weights of (a), last step"""
    o = torch.load(OUT / f"MA_late0_s{seed}.pt", map_location=D.dev); w = o["nets"][max(o["nets"])]; miss = net.load_state_dict({k: v for k, v in w.items() if not k.startswith("head")}, strict=False); assert not miss.unexpected_keys


def loop(a, kind, seed, D, S, T2):
    dev = "cuda"; torch.manual_seed(seed); net = (Net2(D, NT + 2 * NQ) if kind == "two" else Gen(D)).to(dev); warm(net, D, seed) if a.warm else None; ema = copy.deepcopy(net).requires_grad_(False).eval(); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05); g = torch.Generator(device=dev).manual_seed(seed); tc = torch.arange(*CHECK, 11 if kind == "two" else 23, device=dev); z0 = torch.zeros_like(tc)
    B, Q = 256, 8 if kind == "two" else 4; b = torch.arange(B, device=dev).repeat(Q + 1); t0 = torch.zeros(B, dtype=torch.long, device=dev); tic = time.time(); lam = torch.tensor([0.1, 0.9], device=dev); f = OUT / f"{'Two' if kind == 'two' else 'GML' if NOMAP else 'GM'}_s{seed}.pt"
    yc = T2.label(tc, z0) if kind == "two" else future(S, tc, z0, HC); best = torch.full((NT,), 1e9, device=dev); wh = torch.zeros(NT, dtype=torch.long); keep = {}; low = 1e9; pin = lambda q, y: (lambda e: torch.maximum(lam * e, (lam - 1) * e))(y[..., None] - q)
    print(f"{kind} seed {seed}: {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters", flush=True)
    for s in range(1, a.steps + 1):
        for q in opt.param_groups: q["lr"] = (1e-3 if not a.warm else 5e-4) * min(1, s / 500) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * s / a.steps)))
        t = torch.randint(*TRAIN, (B,), generator=g, device=dev); k = torch.cat([t0, torch.randint(1, S.n, (B * Q,), generator=g, device=dev)]); T = t[b]; m = maps(D, t); w = S.past(T, k); w_ = torch.cat([torch.full((B,), 0.5 / B, device=dev), torch.full((B * Q,), 0.5 / (B * Q), device=dev)]); q_ = (m + 0.05 * torch.randn_like(m), D.cal[t], S.ij[k], b, w)
        with torch.autocast("cuda", dtype=torch.bfloat16): o = net(*q_)
        if kind == "two": y = T2.label(T, k); mu, q, sd = o; l = (((mu - y) ** 2).mean(1) * w_).sum() + ((pin(q, y[:, QI])).mean((1, 2)) * w_).sum()
        else: x, sd = o; y = future(S, T, k, HC); l = 5 * (0.5 * esall(x[:B], y[:B]) + 0.5 * esall(x[B:], y[B:]))
        l = l if NOMAP else l + 0.5 * ((sd.float() - torch.cat([D.maps(t + h) for h in SIDE], 1)) ** 2).mean(); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        with torch.no_grad():
            for p_, r_ in zip(ema.parameters(), net.parameters()): p_.lerp_(r_, 1 - min(0.999, s / (s + 10)))
        if s % 500 == 0:
            with torch.no_grad():
                if kind == "two":
                    p, q = run2(D, S, [ema], tc); e = ((p - yc) ** 2).mean(0); e[QI] += pin(q, yc[:, QI]).mean((0, 2)); u = e < best; best = torch.where(u, e, best); wh[u.cpu()] = s
                    if u.any(): keep[s] = copy.deepcopy(ema.state_dict())
                    keep = {k_: v for k_, v in keep.items() if (wh == k_).any()}; r = share(p, yc); msg = {n: round(r[i].item(), 2) for n, i in SHOW.items()}; torch.save(dict(nets=keep, which=wh, step=s), f)
                else:
                    x = sample(D, S, [ema], tc, 32); e = esall(x, yc).item(); m24, m72 = x[..., :24].mean((1, 2)), x.mean((1, 2)); sh = lambda p, y: round((1 - ((p - y) ** 2).mean() / y.var()).item(), 3); msg = f"score {e:.4f}, explained of the variance, 24 h {sh(m24, yc[:, :24].mean(1))} 72 h {sh(m72, yc.mean(1))}"
                    if e < low: low = e; torch.save(dict(net=ema.state_dict(), step=s, score=e), f)
            if s % 1000 == 0: print(f"{kind} seed {seed}: {s} loss {l.item():.3f} | 2001-2004 {msg} | {time.time() - tic:.0f} s", flush=True)
        del m, w, q_, o, y, l, sd; yield s
    print(f"{kind} seed {seed} done, best steps {sorted(set(wh.tolist())) if kind == 'two' else low}, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)


@torch.no_grad()
def run2(D, S, nets, t, late=0):
    A, Q = [], []
    for x in t.split(2048): k = torch.zeros_like(x); q = (maps(D, x, late), D.cal[x], S.ij[k], torch.arange(len(x), device=x.device), S.past(x, k)); o = [n(*q) for n in nets]; A.append(torch.stack([v[0] for v in o]).mean(0)); Q.append(torch.stack([v[1] for v in o]).mean(0))
    return torch.cat(A), torch.cat(Q)


@torch.no_grad()
def sample(D, S, nets, t, n):
    """n courses per hour t, the nets in equal parts -> [N,n,72] in 0..1"""
    A = []
    for x in t.split(1024): k = torch.zeros_like(x); q = (maps(D, x), D.cal[x], S.ij[k], torch.arange(len(x), device=x.device), S.past(x, k)); A.append(torch.cat([v(*q, n=n // len(nets))[0] for v in nets], 1).clamp(0, 1))
    return torch.cat(A)


class TwoModule:
    """finished two-level module: best step per number, seeds averaged, one factor per number and one per side of a range, all from 2001-2004. -> mean [N,52], ranges [N,13,2] in natural units"""
    def __init__(self, D, S, seeds=(0, 1, 2)):
        self.D, self.S, self.T2 = D, S, Two(D, S); self.L = []; self.ns = len(seeds); dev = D.dev
        for s in seeds:
            o = torch.load(OUT / f"Two_s{s}.pt", map_location=dev)
            for k, w in o["nets"].items(): n = Net2(D, NT + 2 * NQ).to(dev).eval(); n.load_state_dict(w); self.L.append((n, (o["which"] == k).to(dev)))
        t = torch.arange(*CHECK, 11, device=dev); y = self.T2.label(t, torch.zeros_like(t)); self.a = torch.ones(NT, device=dev); self.w = torch.ones(NQ, 2, device=dev); p, d = self.raw(t); self.a = ((p * y).sum(0) / (p * p).sum(0)).clamp(0, 1.5); e = (y - p * self.a)[:, QI]
        self.w = torch.stack([torch.quantile(-e / d[..., 0], 0.9, dim=0), torch.quantile(e / d[..., 1], 0.9, dim=0)], 1).clamp(0.2, 5)

    def raw(self, t):
        p = torch.zeros(len(t), NT, device=t.device); d = torch.zeros(len(t), NQ, 2, device=t.device)
        for n, w in self.L: a, q = run2(self.D, self.S, [n], t); p += a * w / self.ns; d += torch.stack([a[:, QI] - q[..., 0], q[..., 1] - a[:, QI]], -1) * w[QI][None, :, None] / self.ns
        return p, d.clamp(min=1e-3)

    def norm(self, t): p, d = self.raw(t); p = p * self.a; d = d * self.w; c = p[:, QI]; return p, torch.stack([c - d[..., 0], c + d[..., 1]], -1)

    def __call__(self, t): p, q = self.norm(t); k = torch.zeros_like(t); s, sd = self.T2.season(t, k), self.T2.sd[k]; return (p * sd + s).clamp(0, 1), (q * sd[:, QI, None] + s[:, QI, None]).clamp(0, 1)


def years(D, r, step): t = torch.arange(*r, step, device=D.dev); return t[(D.year[t] != 2014) & (D.year[t] != 2015)]


def report2(D, S):
    M = TwoModule(D, S)
    for nm, r in (("2001-2004 (used for the choice)", CHECK), ("2005-2020", TEST)):
        t = years(D, r, 7); y = M.T2.label(t, torch.zeros_like(t)); p, q = M.norm(t); s = share(p, y); f = lambda v: " ".join(f"{x:.2f}" for x in v.tolist()); sd = M.T2.sd[0]; print(f"{nm}: share beyond the season\n   hours 1-24 {f(s[:24])}\n   day means 1-7 {f(s[24:31])}\n   calm hours {f(s[31:38])}\n   strong hours {f(s[38:45])}\n   calm across the end {f(s[45:52])}\n   inside 10-90 %, hours {HQ} and days {f(((y[:, QI] > q[..., 0]) & (y[:, QI] < q[..., 1])).float().mean(0))}")
        d, v = p[:, 24:31] * sd[24:31], y[:, 24:31] * sd[24:31]; print("   cumulated 24 / 72 / 168 h", f(torch.stack([share(d[:, :n].mean(1), v[:, :n].mean(1)) for n in (1, 3, 7)])))


def calmlen(x):
    """longest run of cf < 0.1 [..,72]"""
    c = torch.zeros(x.shape[:-1], device=x.device); m = c.clone()
    for i in range(x.shape[-1]): c = torch.where(x[..., i] < CALM, c + 1, torch.zeros_like(c)); m = torch.maximum(m, c)
    return m


def deep(x, need=0.1): return (need - x).cumsum(-1).amax(-1).clamp(min=0)                     # deepest cumulated shortfall against a need of 0.1 of the wind capacity, in full-load hours


def reportg(D, S, seeds=(0, 1, 2)):
    N = []
    for s in seeds: n = Gen(D).to(D.dev).eval(); o = torch.load(OUT / f"{'GML' if NOMAP else 'GM'}_s{s}.pt", map_location=D.dev); n.load_state_dict(o["net"]); N.append(n); print(f"seed {s}: step {o['step']}")
    for nm, r in (("2001-2004", CHECK), ("2005-2020", TEST)):
        t = years(D, r, 41); y = future(S, t, torch.zeros_like(t), HC); x = torch.cat([sample(D, S, N, q, 255) for q in t.split(512)]); T2 = lambda v: v - D.B[t] @ torch.linalg.lstsq(D.B[t].double(), v.double()[:, None]).solution[:, 0:1].expand(-1, 1) if False else v; low = y.mean(1) <= y.mean(1).quantile(0.1)
        se = lambda h: (D.season(t).float()[:, :5 if h == 24 else 6] * torch.tensor([3, 3, 6, 12, 24, 24], device=D.dev)[:4 if h == 24 else 6]).sum(1) / h if h == 72 else (D.season(t).float()[:, :4] * torch.tensor([3, 3, 6, 12], device=D.dev)).sum(1) / 24
        sh = lambda h: (1 - ((x[..., :h].mean((1, 2)) - y[:, :h].mean(1)) ** 2).mean() / ((y[:, :h].mean(1) - se(h)) ** 2).mean()).item(); print(f"{nm}, {len(t)} hours: share beyond the season of the mean over the courses, 24 h {sh(24):.3f}, 72 h {sh(72):.3f} (single-value module (a): .86 / .60)")
        for n, f in (("72-h mean", lambda v: v.mean(-1)), ("longest calm", calmlen), ("deepest shortfall", deep)):
            a, b = f(x), f(y); q = torch.quantile(a, torch.tensor([.1, .9], device=D.dev), dim=1); rk = ((a < b[:, None]).float().mean(1) + (a <= b[:, None]).float().mean(1)) / 2; i = (b >= q[0]) & (b <= q[1]); print(f"   {n:18s} inside 10-90 %: {i.float().mean():.3f}, in the calmest tenth of the 72-h mean {i[low].float().mean():.3f} | mean of courses {a.mean():.2f} truth {b.mean():.2f} | mean rank {rk.mean():.3f}, in the calmest tenth {rk[low].mean():.3f}")
        dx, dy = (x[..., 1:] - x[..., :-1]).std().item(), (y[:, 1:] - y[:, :-1]).std().item(); print(f"   hour-to-hour change, sd: courses {dx:.3f} truth {dy:.3f}; hours below 0.1: {(x < CALM).float().mean():.3f} / {(y < CALM).float().mean():.3f}; above 0.6: {(x > STRONG).float().mean():.3f} / {(y > STRONG).float().mean():.3f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--steps", type=int, default=12000); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2]); ap.add_argument("--warm", type=int, default=0); ap.add_argument("--nomap", action="store_true", help="S1-local: the generator sees only the own past of the place"); a = ap.parse_args(); NOMAP = a.nomap; D = Data(); S = Cells(D)
    if a.cmd in ("two", "gm"):
        T2 = Two(D, S) if a.cmd == "two" else None; R = [loop(a, a.cmd, s, D, S, T2) for s in a.seeds]
        for _ in range(a.steps + 1):
            for q in R: next(q, None)
    else: report2(D, S) if a.cmd == "tworeport" else reportg(D, S)
