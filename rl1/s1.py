"""Batch 10, S1: decide with 17 possible weather courses. The network E stays as it is (action, value C); only the value of the next state changes:
every 3 hours, for each course, a backward sweep over all states in which the actions are chosen by the network from what is known at that hour of the course (its own past), closed by C at the end of the course;
this hour's action = minimum of hour cost + weighted mean over the courses. Never the best action along a known course.
courses: 256 from the generator (GM: maps + own past; GML: own past only), ordered by the deepest cumulated shortfall of plant energy against minimum load within the horizon; one from each of 16 equal slices (its middle), the worst slice split in two: 17, true weights.
sun of a course: hourly sun of a day of the training years, same hour of day, within 15 days of the date, close in the day's wind and in the sun of the day before.
usage: python -m rl1.s1 make --fold 1 --gen GM|GML | centre --fold 1          (needs the maps; writes out/outlook/courses_{gen}_{k}.pt)
       python -m rl1.s1 run --fold 1 --ck c1E_u3500 --gen GM|GMc|GML|truth --hours 24|72 [--smoke]"""
import argparse
import time

import numpy as np
import torch

from . import params as P
from .common import FOLD, KEYS, Own, PL, Plants_caps, series, start, table
from .fast import hours as hours_, least1, plan, walk
from .fores import play
from .grid import Grid, Plants
from .hist import OUT
from .qpred import window_of
from .store import Store

MIX = None; ONE = 0; LATE = False; MIN = False; NET = False; ADD = 0; CF = None; FILE = None; FLOOR = None; STEP, NC, HC = 3, 256, 72; OO = P.ROOT / "out" / "outlook"


@torch.no_grad()
def sun(st, r, tr, w, t, u):
    """w [N,NC,72] wind of the courses from hour t+1 on, t [N], u [NC,3] fixed ranks -> [N,NC,72] sun of like days of the training series tr"""
    dv = st.dev; dd = torch.arange(-15, 16, device=dv); off = torch.arange(24, device=dv); out = []; prev = st.cf_pv[r, :][(t[:, None] - 23 + off[None]) % 8760].mean(1)[:, None].expand(-1, NC)      # last 24 h known
    for b in range(3):
        s = (t[:, None] + 1 + 24 * b + 24 * dd[None])[:, None].expand(-1, len(tr), -1).flatten(1); rr = tr[:, None].expand(-1, len(dd)).flatten(); i = lambda o: (s[..., None] + o) % 8760; W, S, Q = st.cf_wind[rr[None, :, None], i(off)].mean(2), st.cf_pv[rr[None, :, None], i(off)], st.cf_pv[rr[None, :, None], i(off - 24)].mean(2)   # [N,C], [N,C,24], [N,C]
        m = w[:, :, 24 * b:24 * b + 24].mean(2); sp = Q.std(1, keepdim=True).clamp(min=1e-3)[:, None]; e = ((m[..., None] - W[:, None]) / 0.25) ** 2 + ((prev[..., None] - Q[:, None]) / sp) ** 2; k = e.topk(12, 2, largest=False).indices.gather(2, u[None, :, b:b + 1].expand(len(t), -1, -1))[..., 0]; x = S.gather(1, k[..., None].expand(-1, -1, 24)); out.append(x); prev = x.mean(2)
    return torch.cat(out, 2)


@torch.no_grad()
def make(a):
    from . import outlook3 as O3
    from .outlook import Data, T0
    from .outlook2 import Cells
    O3.NOMAP = a.gen == "GML"; st = Store("cuda"); dv = st.dev; D = Data(); S = Cells(D); N = []
    for s in (0, 1, 2): n = O3.Gen(D).to(dv).eval(); o = torch.load(OO / f"{a.gen}_s{s}.pt", map_location=dv); n.load_state_dict(o["net"]); N.append(n); print(f"{a.gen} seed {s}: step {o['step']}")
    tr = torch.cat([series(st, y)[:1] for f, v in FOLD.items() if f != a.fold for y in v]); u = torch.randint(12, (NC, 3), generator=torch.Generator().manual_seed(5)).to(dv); res = {}; T = torch.arange(0, 8760, STEP, device=dv); part = (86, 85, 85)
    for y in FOLD[a.fold]:
        r = series(st, y)[0]; h0 = int((np.datetime64(f"{y}-01-01T00") - T0) / np.timedelta64(1, "h")); q = torch.arange(200, 8000, 97, device=dv); assert (D.cf[h0 + q].float() - st.cf_wind[r, q]).abs().max() < 0.02, "the hours of the maps and of the series do not match"; W, X = [], []
        for t in T.split(64):
            g = (h0 + t).clamp(max=D.N - 1); k = torch.zeros_like(g); inp = (torch.zeros(len(g), 15, 1, 1, device=dv) if O3.NOMAP else O3.maps(D, g), D.cal[g], S.ij[k], torch.arange(len(g), device=dv), S.past(g, k)); w = []
            for i, n in enumerate(N):                                   # the same noise at every hour of the year, so courses change only because the forecast changes
                h = n.head(n.feat(*inp)[0]); torch.manual_seed(100 + i); st_ = torch.get_rng_state(), torch.cuda.get_rng_state(); one = []
                for j in range(len(g)): torch.cuda.set_rng_state(st_[1]); one.append(n.draw(h[j:j + 1], part[i]))
                w.append(torch.cat(one).clamp(0, 1))
            w = torch.cat(w, 1); W.append((w * 255).round().byte().cpu()); X.append((sun(st, r, tr, w, t, u) * 255).round().clamp(0, 255).byte().cpu())
        W, X = torch.cat(W), torch.cat(X); res[y] = (W, X); f = torch.stack([st.cf_wind[r][(T[:, None] + 1 + torch.arange(72, device=dv)[None]) % 8760]]).float()[0].cpu(); g = torch.stack([st.cf_pv[r][(T[:, None] + 1 + torch.arange(72, device=dv)[None]) % 8760]]).float()[0].cpu(); ex = lambda c, z, n: (1 - ((c.float()[..., :n].mean((1, 2)) / 255 - z[:, :n].mean(1)) ** 2).mean() / z[:, :n].mean(1).var()).item(); print(f"{y}: explained of the variance, mean over the courses, 24 / 72 h: wind {ex(W, f, 24):.2f} {ex(W, f, 72):.2f} sun {ex(X, g, 24):.2f} {ex(X, g, 72):.2f} | mean wind {W.float().mean() / 255:.3f} truth {f.mean():.3f}, sun {X.float().mean() / 255:.3f} truth {g.mean():.3f}", flush=True)
    torch.save(res, OO / f"courses_{a.gen}_{a.fold}.pt"); print("written")


def move(x, m):
    """x [N,NC,h], m [N]: one shift per row so that the mean over courses and hours is m"""
    z = torch.logit(x.clamp(0.004, 0.996)); lo, hi = torch.full_like(m, -6), torch.full_like(m, 6)
    for _ in range(18): c = (lo + hi) / 2; up = torch.sigmoid(z + c[:, None, None]).mean((1, 2)) < m; lo, hi = torch.where(up, c, lo), torch.where(up, hi, c)
    return torch.sigmoid(z + c[:, None, None])


def moved(w, m): """w [N,NC,72], m [N,52] two-level mean""" ; return torch.cat([move(w[:, :, h:h + 1], m[:, h]) for h in range(24)] + [move(w[:, :, 24 * b:24 * b + 24], m[:, 24 + b]) for b in (1, 2)], 2)


@torch.no_grad()
def centre(a):
    """GMc: the courses of GM moved so that their mean is the finished two-level module's mean: each of the hours 1-24, and the day means of days 2 and 3. Moved on the logit scale (stays in 0..1), so spread and shape remain GM's."""
    st = Store("cuda"); dv = st.dev; tr = torch.cat([series(st, y)[:1] for f, v in FOLD.items() if f != a.fold for y in v]); u = torch.randint(12, (NC, 3), generator=torch.Generator().manual_seed(5)).to(dv); res = {}; T = torch.arange(0, 8760, STEP, device=dv); Z = torch.load(OO / f"courses_GM_{a.fold}.pt"); M = torch.load(OO / "Two_table.pt")
    for y in FOLD[a.fold]:
        r = series(st, y)[0]; W, X = [], []; m = M[y].to(dv).float(); m = m[T.clamp(max=len(m) - 1)]; m = torch.where(torch.isnan(m).any(1, keepdim=True), m.nanmean(0, keepdim=True), m).clamp(0.005, 0.995)
        for i in torch.arange(len(T), device=dv).split(64):
            w = Z[y][0][i.cpu()].to(dv).float() / 255; w = moved(w, m[i]); W.append((w * 255).round().byte().cpu()); X.append((sun(st, r, tr, w, T[i], u) * 255).round().clamp(0, 255).byte().cpu())
        res[y] = (torch.cat(W), torch.cat(X)); f = st.cf_wind[r][(T[:, None] + 1 + torch.arange(72, device=dv)[None]) % 8760].float().cpu(); ex = lambda c, n: (1 - ((c.float()[..., :n].mean((1, 2)) / 255 - f[:, :n].mean(1)) ** 2).mean() / f[:, :n].mean(1).var()).item(); print(f"{y}: explained of the variance 24 / 72 h, GM {ex(Z[y][0], 24):.2f} {ex(Z[y][0], 72):.2f}, moved {ex(res[y][0], 24):.2f} {ex(res[y][0], 72):.2f}", flush=True)
    torch.save(res, OO / f"courses_GMc_{a.fold}.pt")


BL = ((0, 6), (6, 12), (12, 24))


def widened(w, m, o):
    """GMcw: on day 1 every course's distance from the hourly mean times one factor per class of the day-1 outlook and block of hours, cut to 0..1"""
    c = torch.bucketize(m[:, 24].contiguous(), o["edge"].to(m.device)); f = o["f"].to(m.device)[c]; x = w.clone()
    for b, (p, q) in enumerate(BL): mu = w[:, :, p:q].mean(1, keepdim=True); x[:, :, p:q] = mu + (w[:, :, p:q] - mu) * f[:, b, None, None]
    return x.clamp(0, 1)


def inside(w, y):
    """w [N,NC,h], y [N,h] -> [N,h] truth inside the 10-90 % range of the courses"""
    q = torch.quantile(w, torch.tensor([.1, .9], device=w.device), dim=1); return ((y >= q[0]) & (y <= q[1])).float()


@torch.no_grad()
def cal(a):
    """factors of GMcw, from 2001-2004 only: the 10-90 % range of the courses holds 80 % of the hours, per class (tenths of the day-1 outlook) and block"""
    from . import outlook3 as O3
    from .outlook import CHECK, Data
    from .outlook2 import Cells
    D = Data(); S = Cells(D); dv = D.dev; M = O3.TwoModule(D, S); N = []; torch.manual_seed(1)
    for s in (0, 1, 2): n = O3.Gen(D).to(dv).eval(); n.load_state_dict(torch.load(OO / f"GM_s{s}.pt", map_location=dv)["net"]); N.append(n)
    t = torch.arange(*CHECK, 5, device=dv); m = torch.cat([M(x)[0] for x in t.split(1024)]).clamp(0.005, 0.995); y = O3.future(S, t, torch.zeros_like(t), 72); w = torch.cat([moved(O3.sample(D, S, N, t[i], 255), m[i])[:, :, :24] for i in torch.arange(len(t), device=dv).split(512)]); e = torch.quantile(m[:, 24], torch.arange(1, 10, device=dv) / 10); c = torch.bucketize(m[:, 24].contiguous(), e); f = torch.ones(10, 3, device=dv); print(len(t), "hours of 2001-2004, class limits of the day-1 outlook", [round(v, 3) for v in e.tolist()])
    for k in range(10):
        for b, (p, q) in enumerate(BL):
            x, z = w[c == k][:, :, p:q], y[c == k][:, p:q]; mu = x.mean(1, keepdim=True); lo, hi = 0.3, 6.0
            for _ in range(14): g = (lo + hi) / 2; v = inside((mu + (x - mu) * g).clamp(0, 1), z).mean().item(); lo, hi = (g, hi) if v < 0.8 else (lo, g)
            f[k, b] = g
    o = dict(edge=e.cpu(), f=f.cpu()); torch.save(o, OO / "GMcw_factors.pt"); print("factors, classes from calm to windy, blocks 1-6 / 7-12 / 13-24 h:\n" + "\n".join("   " + " ".join(f"{v:.2f}" for v in q) for q in f.tolist())); x = widened(w, m, o); print("2001-2004 inside, before / after", round(inside(w, y[:, :24]).mean().item(), 3), round(inside(x, y[:, :24]).mean().item(), 3))


@torch.no_grad()
def widen(a):
    st = Store("cuda"); dv = st.dev; o = torch.load(OO / "GMcw_factors.pt"); M = torch.load(OO / "Two_table.pt"); T = torch.arange(0, 8760, STEP, device=dv); L = {}
    for k in FOLD:
        if not (OO / f"courses_GMc_{k}.pt").exists(): continue
        Z = torch.load(OO / f"courses_GMc_{k}.pt"); res = {}
        for y in FOLD[k]:
            r = series(st, y)[0]; m = M[y].to(dv).float(); m = m[T.clamp(max=len(m) - 1)]; m = torch.where(torch.isnan(m).any(1, keepdim=True), m.nanmean(0, keepdim=True), m).clamp(0.005, 0.995); f = st.cf_wind[r][(T[:, None] + 1 + torch.arange(24, device=dv)[None]) % 8760].float(); W = []
            for i in torch.arange(len(T), device=dv).split(256):
                w = Z[y][0][i.cpu()].to(dv).float() / 255; x = widened(w, m[i], o); W.append((x * 255).round().byte().cpu()); c = torch.bucketize(m[i, 24].contiguous(), o["edge"].to(dv))
                for q, v in (("c", c), ("GMc", inside(w[:, :, :24], f[i])), ("GMcw", inside(x[:, :, :24], f[i])), ("GMc day", inside(w[:, :, :24].mean(2, keepdim=True), f[i].mean(1, keepdim=True))), ("GMcw day", inside(x[:, :, :24].mean(2, keepdim=True), f[i].mean(1, keepdim=True))), ("shift", (x[:, :, :24] - w[:, :, :24]).mean((1, 2))[:, None])): L.setdefault(q, []).append(v)
            res[y] = (torch.cat(W), Z[y][1])
        torch.save(res, OO / f"courses_GMcw_{k}.pt")
    L = {q: torch.cat(v) for q, v in L.items()}; print("left-out years, share inside 10-90 % by class of the day-1 outlook (calm to windy), hours 1-6 / 7-12 / 13-24, day mean:")
    for q in range(10):
        i = L["c"] == q; g = lambda n: " ".join(f"{L[n][i][:, p:e].mean():.2f}" for p, e in BL) + f" | {L[n + ' day'][i].mean():.2f}"; print(f"   {q + 1:2d} ({int(i.sum()):5d} hours)  GMc {g('GMc')}   GMcw {g('GMcw')}   shift of the mean {L['shift'][i].mean():+.4f}")
    print("   all", {n: round(L[n].mean().item(), 3) for n in ("GMc", "GMcw", "GMc day", "GMcw day")})


def pick17(sup, need):
    """sup [B,NC,L] plant energy of the courses -> index [B,17], weights [17]"""
    sh = (need - sup).cumsum(-1).amax(-1).clamp(min=0); o = (sh - 1e-3 * sup.mean(-1)).sort(1, descending=True).indices; s = NC // 16; at = [s // 4, 3 * s // 4] + [s * i + s // 2 for i in range(1, 16)]; return o[:, at], torch.tensor([1 / 32] * 2 + [1 / 16] * 15, device=sup.device)


def floor_value(V, f, q, ch, price=90.0):
    """hydrogen below the share q of the tank is worth at least `price` USD/kg at the end of a course. V [m, tank levels, ..], f levels as shares"""
    i = torch.searchsorted(f.contiguous(), q.contiguous()).clamp(1, len(f) - 1); u = ((q - f[i - 1]) / (f[i] - f[i - 1])).clamp(0, 1).view((-1,) + (1,) * (V.dim() - 2)); a = torch.arange(len(V), device=V.device); vf = V[a, i - 1] * (1 - u) + V[a, i] * u; gap = (q[:, None] - f[None]).clamp(min=0) * ch[:, None] * price; gap = gap.view(gap.shape + (1,) * (V.dim() - 2)); return torch.where(gap > 0, torch.maximum(V, vf[:, None] + gap), V)


def shifted(x, cm, cq, L):
    """S1N: N5's 109 outlook numbers of the hour of renewal (natural units, [B,109]) moved on by 1 .. L hours -> [B,L,109]. Hours beyond the 24 known ones: mean cm [B,72] and 10 / 90 % cq [B,72,2] of ALL courses, never a single one;
    day windows: linear between neighbouring days; sun beyond 24 h: same hour a day before times the ratio of the day means"""
    from .n5 import _i, _w
    from .outlook3 import HQ, ND, NQ, NT
    dv = x.device; B = len(x); j = torch.arange(1, L + 1, device=dv); wt, g, sh, sd = x[:, :NT], x[:, NT:NT + 2 * NQ].view(B, NQ, 2), x[:, NT + 2 * NQ:NT + 2 * NQ + 24], x[:, NT + 2 * NQ + 24:]; nh = len(HQ); half = g - torch.cat([wt[:, [h - 1 for h in HQ]], wt[:, 24:24 + ND]], 1)[..., None]
    a, b = _i.to(dv), _w.to(dv)[None, :, None]; hw = half[:, a - 1] * (1 - b) + half[:, a] * b; W = torch.cat([wt[:, :24], cm[:, 24:]], 1); R = torch.cat([hw, cq[:, 24:] - cm[:, 24:, None]], 1); rt = (sd[:, 1] / sd[:, 0].clamp(min=1e-3)).clamp(0.3, 3)[:, None]; S = torch.cat([sh, (sh * rt).clamp(0, 1), (sh * rt).clamp(0, 1)], 1)
    at = lambda v, o: v[:, (j[:, None] + o[None]).clamp(max=71)]; hr = torch.arange(24, device=dv); f = (j / 24)[None, :, None]; k = f.long(); f = f - k; ii = (k[0, :, 0][:, None] + torch.arange(ND, device=dv)[None]); day = lambda v: v[:, ii.clamp(max=ND - 1)] * (1 - f.view((1, L, 1) + (1,) * (v.dim() - 2))) + v[:, (ii + 1).clamp(max=ND - 1)] * f.view((1, L, 1) + (1,) * (v.dim() - 2))      # [B,L,7,..]
    w24 = at(W, hr); D = [day(wt[:, 24 + ND * q:24 + ND * (q + 1)]) for q in range(4)]; hq = torch.tensor(HQ, device=dv) - 1; rg = torch.cat([at(W, hq)[..., None] + at(R, hq), D[0][..., None] + day(half[:, nh:])], 2); return torch.cat([w24] + D + [rg.flatten(2), at(S, hr), day(sd)], 2).clamp(0, 1)


@torch.no_grad()
def decide(st, G, net, d, r, psh, T, C, yi, H, gr=34, own=None):
    """d plant, r series [B]; C = (wind, sun) uint8 [years, T/3, NC, 72] or None (truth as the only course)"""
    B, n, cap = len(r), st.n[r], G.pl.caps.float(); ix17 = torch.arange(B, device=st.dev); J = {}; cum = torch.zeros(B, T // 24 + 1, device=st.dev); need = P.SP_MEOH * P.M_MIN + 0.052 * P.GAMMA * P.M_MIN; ix = lambda a, b: (torch.arange(a, b, device=st.dev)[None] % n[:, None]); L = min(H + STEP - 1, HC); tic = time.time(); rg = torch.Generator(device=st.dev).manual_seed(ONE); at = lambda x, i: x[r[:, None], i].float()
    def fill(t):
        pw, ps = at(st.cf_wind, ix(t - 46, t + 1)), at(st.cf_pv, ix(t - 46, t + 1))                       # 47 known hours, the last is t
        if C is None: w, s, wt = at(st.cf_wind, ix(t + 1, t + 1 + L))[:, None], at(st.cf_pv, ix(t + 1, t + 1 + L))[:, None], torch.ones(1, device=st.dev)
        else:
            if FILE is not None: w, s, wt = [x[ix17, t // STEP].float() for x in FILE]; w, s, k = w[..., :L] / 250, s[..., :L] / 250, torch.arange(w.shape[1], device=st.dev)[None].expand(B, -1)          # the 17 courses of the file, as the LP gets them
            else: w, s = [x[yi, t // STEP].to(st.dev).float()[..., :L] / 255 for x in C]; k, wt = pick17(w * cap[d][:, :1, None] + s * cap[d][:, 1:2, None], need) if w.shape[1] > 1 else (torch.zeros(B, 1, dtype=torch.long, device=st.dev), torch.ones(1, device=st.dev))
            if ONE: k, wt = k.gather(1, torch.multinomial(wt[None].expand(B, -1), 1, generator=rg)), torch.ones(1, device=st.dev)      # K1r: one of the 17, by its weight, new for every plant-year and every renewal
            w, s = [x.gather(1, k[..., None].expand(-1, -1, L)) for x in (w, s)]
        K = w.shape[1]; f = lambda p, x: torch.cat([p[:, None].expand(-1, K, -1), x], 2).flatten(0, 1); XW, XS = f(pw, w), f(ps, s); dd = d.repeat_interleave(K); hod, doy = [q[r[:, None], ix(t + 1, t + 1 + L)].repeat_interleave(K, 0) for q in (st.hod, st.doy)]; out = {q: [] for q in range(STEP)}
        if own is not None: z = C[0][yi, t // STEP].to(st.dev).float() / 255; AH = shifted((own(r, d, t) + 1) / 3, z.mean(1), torch.quantile(z, torch.tensor([.1, .9], device=st.dev), dim=1).permute(1, 2, 0), L) * 3 - 1; del z
        for g in torch.arange(B * K, device=st.dev).split(gr):
            m = len(g); V = None
            for b in range(L, 0, -13):                                  # hours t+a+1 .. t+b of the courses, latest first
                a = max(0, b - 13); e = torch.arange(a, b, device=st.dev); W = torch.stack([XW[g, j:j + 48] for j in range(a, b)], 1); S = torch.stack([XS[g, j:j + 48] for j in range(a, b)], 1); D = dd[g][:, None].expand(-1, b - a).flatten(); c = net(window_of(W.flatten(0, 1), S.flatten(0, 1), hod[g][:, e].flatten(), doy[g][:, e].flatten()), cap[D], *([] if own is None else [AH[g // K][:, e].flatten(0, 1)])); p = plan(G, D, W[..., -1].flatten(), S[..., -1].flatten(), c); p = {k_: v.view((m, b - a) + v.shape[1:]) for k_, v in p.items()}
                if V is None: V = c.view((m, b - a) + c.shape[1:])[:, -1]; V = V if FLOOR is None else floor_value(V, G.f, FLOOR[t].repeat_interleave(K)[g], cap[dd[g], 4])
                for j in range(b - a - 1, -1, -1):
                    V = walk(G, {k_: v[:, j] for k_, v in p.items()}, V); V = V - V[:, :1, :1, :1]        # value after hour t + a + j
                    if a + j < STEP: out[a + j].append(V)
        for q, v in out.items(): v = torch.cat(v); J[t + q] = (v.view((B, K) + v.shape[1:]) * wt.view(-1, K, 1, 1, 1, 1)).sum(1)

    H0 = []
    def fillmin(t, vt):
        """S1-min: every hour of the course after the present one at its best for that course, as the LP plans it, closed by C; at the tonne price of the hour of renewal (kept for the 3 hours)"""
        pw, ps = at(st.cf_wind, ix(t - 46, t + 1)), at(st.cf_pv, ix(t - 46, t + 1)); 
        if FILE is not None: w, s, wt = [x[ix17, t // STEP].float() for x in FILE]; w, s = w[..., :L] / 250, s[..., :L] / 250
        else: w, s = [x[yi, t // STEP].to(st.dev).float()[..., :L] / 255 for x in C]; k, wt = pick17(w * cap[d][:, :1, None] + s * cap[d][:, 1:2, None], need); w, s = [x.gather(1, k[..., None].expand(-1, -1, L)) for x in (w, s)]
        K = w.shape[1]; f = lambda p, x: torch.cat([p[:, None].expand(-1, K, -1), x], 2).flatten(0, 1); XW, XS = f(pw, w), f(ps, s); dd = d.repeat_interleave(K); m = B * K; e = ix(t + L, t + L + 1); c = net(window_of(XW[:, L - 1:], XS[:, L - 1:], *[q[r[:, None], e].flatten().repeat_interleave(K) for q in (st.hod, st.doy)]), cap[dd]); vt = vt.float().repeat_interleave(K)
        i = torch.bucketize(vt.contiguous(), G.q[1:-1].contiguous()); u = ((vt - G.q[i]) / (G.q[i + 1] - G.q[i])).clamp(0, 1).view(-1, 1, 1, 1); a = torch.arange(m, device=st.dev); V = c[a, ..., i] * (1 - u) + c[a, ..., i + 1] * u
        if CF is not None: from .cfit import cal_of; V = V + CF.grid(G, XW[:, L - 1:], XS[:, L - 1:], cal_of(*[q[r[:, None], e].flatten().repeat_interleave(K) for q in (st.hod, st.doy)]), cap[dd], vt)
        for b in range(L, 0, -9):
            z = max(0, b - 9); n_ = b - z; h = hours_(G, dd.repeat_interleave(n_), XW[:, 47 + z:47 + b].flatten(), XS[:, 47 + z:47 + b].flatten()); h = {q: v.view((m, n_) + v.shape[1:]) if torch.is_tensor(v) else v for q, v in h.items()}
            for j in range(n_ - 1, -1, -1):
                if LATE and z + j < STEP: J[t + z + j] = (V.view((B, K) + V.shape[1:]) * wt.view(-1, K, 1, 1, 1)).sum(1)[..., None].expand(-1, -1, -1, -1, G.nq)
                V = least1(G, {q: v[:, j] if torch.is_tensor(v) else v for q, v in h.items()}, V, vt); V = V - V[:, :1, :1, :1]
                if not LATE and z + j < STEP: J[t + z + j] = (V.view((B, K) + V.shape[1:]) * wt.view(-1, K, 1, 1, 1)).sum(1)[..., None].expand(-1, -1, -1, -1, G.nq)        # value after hour t + z + j: hour t + z + j + 1 is already in it

    def pick(t, s):
        if t % STEP == 0: J.clear(); None if MIN and MIX is None else fill(t)
        H0.append(s["H"].clone()) if t == 0 else None; made = s["prod"] + ((s["H"] - H0[0]) / P.GAMMA / 1000 if NET else 0)
        if t % 24 == 0: cum[:, t // 24] = made.float()
        nd = (T + ADD - made).float()                                                    # ADD: year-end rule, aim a few tonnes above 8760
        if MIN and t % STEP == 0:
            pol = dict(J); fillmin(t, P.C_SHORT * psh(t // 24, nd))
            if MIX is not None: J.update({h: (1 - MIX) * J[h] + MIX * pol[h] for h in pol})          # U = (1 - m) x minimum along the course + m x policy inside it
        if t % 480 == 479: print(f"      hour {t}, {time.time() - tic:.0f} s", flush=True)
        return G.act(d, s, st.cf_wind[r, t], st.cf_pv[r, t], J[t], P.C_SHORT * psh(t // 24, nd)).double()
    return play(G.pl, d, st.cf_wind[r, :T], st.cf_pv[r, :T], start(G.pl.caps[d]), pick)


def lptable(k, dv):
    z = np.load(P.ROOT / "in" / "tonne_tables_LP.npz"); assert list(z["plants"]) == list(PL) if "plants" in z else True; return torch.from_numpy(z[f"rollingLP_pass1_{k}"].astype("f4")).to(dv), torch.from_numpy(z[f"years_{k}"].astype("i8")).to(dv)


@torch.no_grad()
def run(a):
    from .vnet import VNet
    st = Store("cuda"); dv = st.dev; k = a.fold; G = Grid(Plants(Plants_caps(st)), 48, joint=True); ck = torch.load(OUT / f"{a.ck}.pt", map_location=dv); assert not ck.get("long") and not (ck.get("own") and not ck.get("two")) and not ck.get("seven"); s1n = bool(ck.get("two")); net = VNet(G, ck["model"]["cmu"], ck["model"]["csd"], False, 109 if s1n else 0).to(dv); net.load_state_dict(ck["model"]); net.eval()
    ys_ = [int(y) for y in ck["years"].split(",")]; assert not set(ys_) & set(FOLD[k]); T = 720 if a.smoke else 8760; tr = torch.cat([series(st, y)[:1 if a.smoke else 11] for y in ys_]); te = torch.cat([series(st, y)[:1] for y in FOLD[k]]); pt = torch.tensor(PL, device=dv); val = lambda r, d, t: net(window_of(*st.wx(r, torch.full_like(r, t), torch.arange(-47, 1, device=dv)), st.hod[r, t], st.doy[r, t]), G.pl.caps.float()[d])
    ahead = None
    if s1n:                                                # S1N: N5 acts inside the courses and closes them
        from .common import ALL, hours, train_years
        from .n5 import Outlook
        assert ck["own"] == k and a.gen not in ("truth", "mean"); O = Outlook(st, st.wid[torch.cat([series(st, y) for y in ALL])], k, train_years(k), seed=1)      # as netval
        def ahead(r, d, t): tt = hours(r, t); p = O.S.pos[st.wid[r]]; return O(p, tt, torch.full((len(r),), 0.5, device=dv), torch.zeros_like(tt), O.S.real[p])
        val = lambda r, d, t: net(window_of(*st.wx(r, torch.full_like(r, t), torch.arange(-47, 1, device=dv)), st.hod[r, t], st.doy[r, t]), G.pl.caps.float()[d], ahead(r, d, t))
    F = table(st, G, val, pt, tr, a.ck + ("_smoke720" if a.smoke else ""), T); ysF = st.source_year[tr]; F, ysF = lptable(k, dv) if a.lptable else (F, ysF); d = pt.repeat_interleave(len(te)); r = te.repeat(len(pt)); pos = torch.arange(len(pt), device=dv).repeat_interleave(len(te)); own = Own(F, ysF, pos, st.source_year[r]); C = None; yi = torch.arange(len(te)).repeat(len(pt))
    if a.gen == "mean":                                    # K = 1: the hourly mean the rolling LP gets (out/outlook/outlook_24h_hourly_14years.npz) as the only course; hours 25 and 26 (and the last day of 2020) = mean of the GMc courses
        assert a.hours == 24; z = torch.load(OO / f"courses_GMc_{k}.pt"); f = np.load(OO / "outlook_24h_hourly_14years.npz"); C = []
        for i, q in enumerate(("wind_mean", "sun_mean")):
            o = []
            for y in FOLD[k]: v = z[y][i].float().mean(1, keepdim=True); g = torch.from_numpy(f[q][list(f["years"]).index(y)])[torch.arange(0, 8760, STEP)].float(); e = (v[:, 0, :24] / 255 - g / 250)[g[:, 0] < 255]; print(q, y, "file against the mean of the GMc courses: mean difference", round(e.mean().item(), 4), "mean size", round(e.abs().mean().item(), 4)); v[:, 0, :24] = torch.where(g == 255, v[:, 0, :24], g / 250 * 255); o.append(v)
            C.append(torch.stack(o).to(dv))
        yi = yi.to(dv)
    elif a.gen.startswith("p15"):                          # the exported files of rl1/p15.py (17 courses with weights, own ones for every plant)
        z = [np.load(P.ROOT / "out" / "share" / a.gen / f"courses17_new_{y}.npz") for y in FOLD[k]]; assert all(list(q["plants"]) == list(PL) for q in z); globals()["FILE"] = [torch.stack([torch.from_numpy(q[n][:, i, :, :HC] if n != "weight" else q[n][:, i]) for i in range(5) for q in z]).to(dv) for n in ("wind", "sun", "weight")]; C = (); print("courses from files of", a.gen, [tuple(x.shape) for x in FILE], flush=True)
    elif a.gen != "truth": z = torch.load(OO / f"courses_{a.gen}_{k}.pt"); C = [torch.stack([z[y][i] for y in FOLD[k]]) for i in (0, 1)]; C = [x.to(dv) for x in C]; yi = yi.to(dv)
    if a.cfit: from .cfit import load; globals()['CF'] = load(k, int(a.cfit[1:]), dv, 'Cp' if a.cfit[0] == 'p' else 'C')
    if a.floor:                                            # head A (rl1/need.py): need of the next 48 h at minimum load, .9 quantile, as known at the hour of renewal
        z = torch.load(OO / "need_table.pt"); yy = st.source_year[r].tolist(); globals()["FLOOR"] = torch.stack([z[y][:8760, p, 10].float() for y, p in zip(yy, d.tolist())], 1).to(dv); assert not torch.isnan(FLOOR).any(); print("floor, share of the tank: mean", round(FLOOR.mean().item(), 3), ".95 quantile", round(FLOOR[::7].quantile(0.95).item(), 3), "highest", round(FLOOR.max().item(), 3), flush=True)
    o = {q: v.cpu() for q, v in decide(st, G, net, d, r, own, T, C, yi, a.hours, own=ahead).items() if q in KEYS}; f = OUT / f"s1_{a.ck}_{a.gen}{f'one{ONE}' if ONE else ''}{'floor' if a.floor else ''}{('minlate' if a.late else 'min2') if a.min else ''}{a.cfit}{'net' if a.net else ''}{'lptab' if a.lptable else ''}{f'r{ADD}' if ADD else ''}{f'mix{MIX}' if MIX is not None else ''}_{a.hours}.pt"
    if not a.smoke: torch.save(dict(rows=te.cpu(), res=o, courses=C[0].shape[2] if C else 1), f)
    b = OUT / f"common_E_{k}.pt"; e = {q: v.view(5, len(te), 11)[..., 0].flatten() for q, v in torch.load(b)["test"].items()} if b.exists() and not a.smoke else o; x = o["settled"]; Y, D = st.source_year[r].cpu(), d.cpu(); z = x - e["settled"]; by = torch.stack([z[Y == y].mean() for y in FOLD[k]])
    print(f"{a.ck} {a.gen}{f' one course, draw {ONE}' if ONE else ''}{' + floor' if a.floor else ''}{' + min' if a.min else ''}{' (late, old error)' if a.late else ''}{' + C ' + a.cfit if a.cfit else ''}{' + net' if a.net else ''}{' + the LP table' if a.lptable else ''}{f' + {ADD} t' if ADD else ''} {a.hours} h: settled {x.mean():.1f} (E {e['settled'].mean():.1f}), minus E {z.mean():+.1f} +- {by.std().item() / len(by) ** 0.5:.1f} over the years | by year {[(y, round(v, 1)) for y, v in zip(FOLD[k], by.tolist())]} by plant {[(p, round(z[D == p].mean().item(), 1)) for p in PL]} | shortage t {o['short'].mean() * 1.752:.1f} ({e['short'].mean() * 1.752:.1f}) unserved MWh {o['uns'].mean() * 4.38:.2f} ({e['uns'].mean() * 4.38:.2f}) cold {o['cold'].mean():.1f} ({e['cold'].mean():.1f}) | peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)


@torch.no_grad()
def export(a):
    """the 17 courses with their weights as `run` uses them with 24 h, for the five plants of the common test, one file per year"""
    st = Store("cuda"); dv = st.dev; pt = torch.tensor(PL, device=dv); cap = Plants_caps(st).float()[pt]; Z = torch.load(OO / f"courses_{a.gen}_{a.fold}.pt"); L = 24 + STEP - 1; need = P.SP_MEOH * P.M_MIN + 0.052 * P.GAMMA * P.M_MIN
    for y, (W, X) in Z.items():
        o = [[], []]
        for i in torch.arange(len(W)).split(64):
            w, s = [x[i].to(dv).float()[..., :L] / 255 for x in (W, X)]; n = len(i); w, s = [x.repeat_interleave(5, 0) for x in (w, s)]; c = cap.repeat(n, 1); k, wt = pick17(w * c[:, :1, None] + s * c[:, 1:2, None], need)
            for q, x in enumerate((w, s)): o[q].append((x.gather(1, k[..., None].expand(-1, -1, L)).view(n, 5, 17, L) * 250).round().byte().cpu())
        w, s = [torch.cat(x).numpy() for x in o]; f = OO / f"courses17_{a.gen}_{y}.npz"; np.savez_compressed(f, wind=w, sun=s, weight=wt.cpu().numpy(), issue_hour=np.arange(len(w)) * STEP, lead_hours=np.arange(1, L + 1), plants=np.array(PL), axes=np.array(["renewal", "plant", "course", "lead"])); print(f.name, w.shape, f.stat().st_size)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--fold", type=int, default=1); ap.add_argument("--ck", default=""); ap.add_argument("--gen", default="GM"); ap.add_argument("--hours", type=int, default=24); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--floor", action="store_true"); ap.add_argument("--one", type=int, default=0, help="K1r: only one of the 17 courses, seed of the draw"); ap.add_argument("--min", action="store_true", help="minimum along each course instead of the network acting"); ap.add_argument("--lptable", action="store_true", help="tonne price table of the rolling LP"); ap.add_argument("--late", action="store_true", help="S1-min as first scored on 27 Dec, value taken one hour too late (error)"); ap.add_argument("--cfit", default="", help="r1 / r2: C refitted on S1-min's own play, rl1/cfit.py"); ap.add_argument("--reserve", type=int, default=0, help="year-end rule: tonnes aimed at above 8760"); ap.add_argument("--net", action="store_true", help="tonnes owed counted with the tank, needs the table of the same kind"); ap.add_argument("--mix", type=float, default=None, help="with --min: share of the policy inside the course, the rest its minimum"); a = ap.parse_args(); ONE = a.one; MIN = a.min; MIX = a.mix; LATE = a.late; NET = a.net; ADD = a.reserve; {"make": make, "centre": centre, "cal": cal, "widen": widen, "run": run, "export": export}[a.cmd](a)
