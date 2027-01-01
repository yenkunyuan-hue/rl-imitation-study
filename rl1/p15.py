"""Batch 15, network P: the network decides, the 17 courses are its input.  V(s') = Cbar(s') + sum_k w_k a(s', z_k) + b(s', g); decision = minimum over the actions of cost now + V; no sweep and no LP at play.
Cbar = E of the fold (own past only), frozen: everything about the future enters through the courses. a: value of one course, learned from backward sweeps along single courses (minimum inside, closed by E). b: what is missing because the course is not known, learned from plays on real training weather.
stages: sun (donor days per fold) -> targets (sweeps, stored) -> a -> plays (stored) -> b -> score
usage: python -m rl1.p15 STAGE --fold k [--single] [--smoke]"""
import argparse
import math
import time

import numpy as np
import torch
import torch.nn as nn

from . import params as P
from . import common as C
from .common import FOLD, KEYS, PL, Own, Plants_caps, series, start as start_state, train_years
from .fast import hours as hours_, least1
from .fores import play
from .grid import NA, NM, Grid, Plants, hour
from .hist import OUT
from .outlook import EDGE, OUT as OO
from .p15gen import NC, NEW, OLD, PO, STEP, fit_mean, start
from .qpred import window_of
from .sim import Sim
from .store import Store

STOP = {1: 3500, 2: 3000, 3: 4500, 4: 2500}; L7 = 168; HC = 72; K = 17; EH = 0.052                        # EH: MWh per kg of hydrogen, rough, only for scaling
DEG = {"p15_b066": 0.66, "p15_b033": 0.33, "p15_b000": 0.0, "p15w_b066": 0.66, "p15w_b033": 0.33, "p15w_b000": 0.0, "p15w2_b066": 0.66, "p15w2_b033": 0.33, "p15w2_b000": 0.0, "p15wh_b066": 0.66, "p15wh_b033": 0.33, "p15wh_b000": 0.0, "p15wh3_b066": 0.66, "p15wh3_b033": 0.33, "p15wh3_b000": 0.0, "p15wh3_s000": 0.0}.get(PO.name, 1.0); CLEAN = PO.name.startswith("p15w")          # CLEAN: courses of rl1/path72.py, 17 picked by the 24-h deficit only, nothing moved after drawing
NMIN = P.SP_MEOH * P.M_MIN + EH * P.GAMMA * P.M_MIN; NFULL = P.SP_MEOH * P.D_MEOH + EH * P.GAMMA * P.D_MEOH; HELD15 = {1: (1984, 1993, 2002, 2006, 2016), 2: (1984, 1993, 2002, 2006, 2018), 3: (1984, 1993, 2002, 2006, 2016), 4: (1984, 1993, 2002, 2005, 2016)}      # training years withheld from b, to see if it holds


class Some:
    """courses of only some years (files with a start every hour are large); asking for another year fails"""
    def __init__(self, x, have, n): self.x = x; self.at = torch.full((n,), 10 ** 7, device=x.device); self.at[torch.tensor(have, device=x.device)] = torch.arange(len(have), device=x.device)
    def __getitem__(self, k): return self.x[(self.at[k[0]],) + tuple(k[1:])] if isinstance(k, tuple) else self.x[self.at[k]]


class World:
    """weather, courses and frozen networks of one fold; years = 1981-2004 (real wind; sun real from 2001, before that days of the fold's training years), the fold's training years, its left-out years"""
    def __init__(self, k, courses=True, only=None):
        """only: load the courses of these years, the others are not asked for"""
        st = self.st = Store("cuda"); dv = self.dv = st.dev; self.k = k; self.G6 = Grid(Plants(Plants_caps(st)), 48, joint=True); self.G = Grid(self.G6.pl, 48, prices=(0.0,), joint=True); self.cap = self.G.pl.caps.float(); self.train = list(OLD) + train_years(k); self.years = self.train + list(FOLD[k]); self.tr = torch.cat([series(st, y)[:1] for y in train_years(k)])
        self.wind = {y: torch.load(PO / f"wind_{y}.pt") for y in self.years}; f = PO / f"sun_{k}.pt"; self.R0 = st.R
        new = torch.stack([self.wind[y]["cf"][:8760] for y in OLD]).to(dv); s = torch.load(f, map_location=dv) if f.exists() else None; old = s["old"] if s else self.oldsun(new); self.extend(new, old); self.row = torch.tensor([self.R0 + i for i in range(len(OLD))] + [int(series(st, y)[0]) for y in self.years[len(OLD):]], device=dv); self.isold = torch.arange(len(self.years), device=dv) < len(OLD)
        for i, y in enumerate(self.years[len(OLD):]): q = torch.arange(200, 8000, 97, device=dv); assert (self.wind[y]["cf"].to(dv)[q] - st.cf_wind[self.row[len(OLD) + i], q]).abs().max() < 0.02
        if courses: hv = [i for i, y in enumerate(self.years) if "hour" in self.wind[y] and (only is None or y in only)]; assert only is None or len(hv) == len([y for y in self.years if y in only]), "years without courses"; f_ = lambda q: torch.stack([self.wind[self.years[i]][q] for i in hv]).to(dv); full = len(hv) == len(self.years); self.have = hv; self.Hw, self.Dw = [f_(q) if full else Some(f_(q), hv, len(self.years)) for q in ("hour", "day")]; assert not s or s["years"] == self.years; self.Sx = s["idx"].to(dv) if s and set(hv) <= set(s.get("have", hv)) else None          # a sun file made for fewer years is not used, the stage sun writes it again
        self.wind = None; self.nearest(torch.zeros(1, dtype=torch.long, device=dv), torch.zeros(1, device=dv), torch.zeros(1, device=dv))

    def extend(self, w, s):
        """24 more weather series behind the store's own; not real for N4's outlook (it is then drawn at the real quality)"""
        st = self.st; n = len(w); like = int(torch.nonzero((st.n == 8760) & st.is_real)[0]); pad = lambda x: torch.cat([x, torch.zeros(n, st.T - 8760, device=x.device)], 1); st.cf_wind, st.cf_pv = torch.cat([st.cf_wind, pad(w).to(st.cf_wind.dtype)]), torch.cat([st.cf_pv, pad(s).to(st.cf_pv.dtype)])
        for q in ("month", "hod", "doy"): x = getattr(st, q); setattr(st, q, torch.cat([x, x[like][None].expand(n, -1)]))
        c = lambda x, v: torch.cat([x, torch.as_tensor(v, device=x.device).to(x.dtype).expand(n)]); st.n = c(st.n, 8760); st.source_year = torch.cat([st.source_year, torch.tensor(OLD, device=self.dv)]); st.is_real = c(st.is_real, False); st.is_val = c(st.is_val, False); st.w_run = torch.cat([st.w_run, st.R + torch.arange(n, device=self.dv)]); st.w_val = c(st.w_val, False); st.wid = torch.cat([st.wid, st.W + torch.arange(n, device=self.dv)]); st.W += n; st.R += n

    def nearest(self, t0, m, prev, not_year=None, n=12):
        """days of the fold's training years within 15 days of the season, same hour, nearest in the wind of the day and the sun of the day before. t0 [N] first hour, m, prev [N,..] -> index [N,..,n] = series * 31 + shift"""
        st, tr = self.st, self.tr; dd = torch.arange(-15, 16, device=self.dv); off = torch.arange(24, device=self.dv); s = (t0[:, None, None] + 24 * dd[None, None]).expand(-1, len(tr), -1)                               # [N,tr,31]
        c = getattr(self, "cum", None)
        if c is None: i = (torch.arange(-24, 8784, device=self.dv)[:, None] + off) % 8760; c = self.cum = (torch.stack([st.cf_wind[r][i].mean(1) for r in tr]), torch.stack([st.cf_pv[r][i].mean(1) for r in tr]))
        j = s % 8760 + 24; a = torch.arange(len(tr), device=self.dv)[None, :, None]; W, Q = c[0][a, j].flatten(1), c[1][a, j - 24].flatten(1); sp = Q.std(1, keepdim=True).clamp(min=1e-3); sh = (len(t0),) + (1,) * (m.dim() - 1) + (-1,)
        e = ((m[..., None] - W.view(sh)) / 0.25) ** 2 + ((prev[..., None] - Q.view(sh)) / sp.view(sh)) ** 2
        if not_year is not None: b = (st.source_year[tr][None] == not_year[:, None]).repeat_interleave(31, 1); e = torch.where(b.view(sh), torch.full_like(e, 1e6), e)
        return e.topk(n, -1, largest=False).indices

    def donor(self, idx, t0, x):
        """hours of the donor day: idx [N,..], t0 [N] -> [N,..,24]"""
        o = torch.arange(24, device=self.dv); sh = (len(t0),) + (1,) * idx.dim(); return x[self.tr[idx // 31][..., None], (t0.view(sh) + 24 * (idx % 31 - 15)[..., None] + o) % 8760].float()

    def oldsun(self, w):
        g = torch.Generator(device=self.dv).manual_seed(81); n = len(w); z = np.load(P.ROOT.parent / "maps" / "sun.npz")["cf"]; real = torch.stack([torch.from_numpy(z[start(y):start(y) + 8760]) for y in OLD]).to(self.dv); out = torch.zeros(n, 8760, device=self.dv); prev = torch.full((n,), 0.03, device=self.dv)
        for d in range(365): t0 = torch.full((n,), 24 * d, device=self.dv); i = self.nearest(t0, w[:, 24 * d:24 * d + 24].mean(1), prev).gather(1, torch.randint(12, (n, 1), generator=g, device=self.dv))[:, 0]; out[:, 24 * d:24 * d + 24] = self.donor(i, t0, self.st.cf_pv); prev = out[:, 24 * d:24 * d + 24].mean(1)
        a = torch.tensor([y >= 2001 for y in OLD], device=self.dv); print("sun of 1981-2000 from donor days, mean", round(out[~a].mean().item(), 4), "| 2001-2004 real", round(real[a].mean().item(), 4), "their donor version", round(out[a].mean().item(), 4), "missing", int(torch.isnan(real[a]).sum())); return torch.where(a[:, None], real.nan_to_num(), out)

    @torch.no_grad()
    def makesun(self):
        u = torch.randint(12, (NC, 7), generator=torch.Generator().manual_seed(5)).to(self.dv); T = torch.arange(0, 8760, STEP, device=self.dv); o = torch.zeros(len(self.years), len(T), NC, 7, dtype=torch.int16); tic = time.time()
        for y in self.have:
            r = self.row[y]; m = torch.cat([self.Hw[y].float().view(len(T), NC, 3, 24).mean(3), self.Dw[y, :, :, 3:].float()], 2) / 255; ny = self.st.source_year[r][None]
            for i in torch.arange(len(T), device=self.dv).split(128):
                prev = self.st.cf_pv[r][(T[i][:, None] - 23 + torch.arange(24, device=self.dv)) % 8760].mean(1)[:, None].expand(-1, NC)
                for b in range(7): t0 = T[i] + 1 + 24 * b; j = self.nearest(t0, m[i, :, b], prev, ny.expand(len(i))).gather(2, u[None, :, b:b + 1].expand(len(i), -1, -1))[..., 0]; o[y, i.cpu(), :, b] = j.short().cpu(); prev = self.cum[1][j // 31, (t0[:, None] + 24 * (j % 31 - 15)) % 8760 + 24]
            if y % 6 == 0: print(self.years[y], f"{time.time() - tic:.0f} s", flush=True)
        torch.save(dict(idx=o, have=self.have, years=self.years, old=self.st.cf_pv[self.R0:, :8760].clone()), PO / f"tmpsun_{self.k}.pt"); (PO / f"tmpsun_{self.k}.pt").rename(PO / f"sun_{self.k}.pt")

    @torch.no_grad()
    def issued(self, y, t0, d, fill=False):
        """17 of 256 courses issued at t0 (a multiple of 3): wind, sun [B,17,168], weights, and the running sums of the wind of all 256"""
        B = len(y); j = t0 // STEP; dv = self.dv; w, dm = self.Hw[y, j].float() / 255, self.Dw[y, j].float() / 255; ix = self.Sx[y, j].long(); c = self.cap[d]; o = t0[:, None] + 1 + 24 * torch.arange(7, device=dv)[None]; x = self.st.cf_pv; r = self.tr[ix // 31]; h0 = (o[:, None] + 24 * (ix % 31 - 15)) % 8760
        s3 = x[r[:, :, :3, None], (h0[:, :, :3, None] + torch.arange(24, device=dv)) % 8760].float().flatten(2); s4 = self.cum[1][ix[:, :, 3:] // 31, h0[:, :, 3:] + 24]; w4 = dm[:, :, 3:]; cw, cs = c[:, :1, None], c[:, 1:2, None]; g = NMIN - (w * cw + s3 * cs); g4 = (NMIN - (w4 * cw + s4 * cs)) * 24; up = lambda v: v.amax(-1).clamp(min=0)
        c1, c2, c4 = g[..., :24].cumsum(-1), g[..., 24:].cumsum(-1), g4.cumsum(-1); e1, e2 = c1[..., -1:], c2[..., -1:]; m1, m2 = up(c1), torch.maximum(up(c2), up(e2 + c4)); tot = torch.maximum(m1, e1[..., 0] + torch.maximum(c2.amax(-1), (e2 + c4).amax(-1))).clamp(min=0); a1, a2, tot = m1 + 4e-5 * e1[..., 0], m2 + 7e-6 * (e2 + c4)[..., -1], tot + 6e-6 * (e1 + e2 + c4)[..., -1]; wst = tot.argmax(1)
        o1 = a1.argsort(1, descending=True).view(B, 4, 64); o2 = o1.gather(2, a2[:, None].expand(-1, 4, -1).gather(2, o1).argsort(2, descending=True)).view(B, 16, 16); k = o2[:, :, 8]; k = torch.where(k == wst[:, None], o2[:, :, 7], k); wt = torch.full((B, 16), 1 / 16, device=dv) - (o2 == wst[:, None, None]).any(2).float() / NC; k, wt = torch.cat([wst[:, None], k], 1), torch.cat([torch.full((B, 1), 1 / NC, device=dv), wt], 1); g_ = lambda v: v.gather(1, k[..., None].expand(-1, -1, v.shape[2]))
        if CLEAN: from .s1 import pick17; k, wt = pick17((w * cw + s3 * cs)[..., :24], NMIN); wt = wt.float().expand(B, -1)
        w17, s17 = g_(w), g_(s3)
        if fill: i4 = g_(ix)[:, :, 3:]; f = lambda v: self.donor(i4.permute(0, 2, 1).reshape(B * 4, K), o[:, 3:].flatten(), v).view(B, 4, K, 24).permute(0, 2, 1, 3); h = fit_mean(torch.logit(f(self.st.cf_wind).clamp(0.01, 0.99)).reshape(-1, 24), g_(w4).flatten()).view(B, K, 96); w17, s17 = torch.cat([w17, h], 2), torch.cat([s17, f(x).flatten(2)], 2)
        else: w17, s17 = torch.cat([w17, g_(w4).repeat_interleave(24, 2)], 2), torch.cat([s17, g_(s4).repeat_interleave(24, 2)], 2)
        full = torch.cat([w, w4.repeat_interleave(24, 2)], 2); q = lambda v: torch.cat([v[..., :HC], v[..., HC:].view(B, -1, 4, 24).mean(3).repeat_interleave(24, 2)], 2)
        for _ in range(0 if CLEAN else 2): w17 = (w17 + full.mean(1, keepdim=True) - (q(w17) * wt[..., None]).sum(1, keepdim=True)).clamp(0, 1)                          # the 17 keep the mean of the 256
        return w17, s17, wt, torch.cat([torch.zeros(B, NC, 1, device=dv), full.cumsum(2)], 2)

    @torch.no_grad()
    def courses(self, y, t, d, fill=False):
        """the courses known at hour t: issued at 3 floor(t/3), hours already past cut off; kept while the same plants and years ask again within the three hours"""
        q = t % STEP; t0 = t - q; L = getattr(self, "last", None)
        if L is None or fill or L[0].shape != y.shape or not (torch.equal(L[0], y) and torch.equal(L[1], t0) and torch.equal(L[2], d)): L = (y, t0, d) + self.issued(y, t0, d, fill); self.last = None if fill else L
        self.sums = (y, t0, L[6]); e = (torch.arange(L7, device=self.dv)[None] + q[:, None]).clamp(max=L7 - 1)[:, None].expand(-1, K, -1); return L[3].gather(2, e), L[4].gather(2, e), L[5]

    def windows(self, y, t, late=0):
        """wind of N4's seven windows up to 168 h, seen from hour t + late, from ALL 256 courses issued last: mean, 10 %, 90 % over the courses [B,3,7]; past hour 168 of the courses nothing is known"""
        a = t % STEP + late; m = getattr(self, "sums", None); t0 = t - t % STEP; j = t0 // STEP
        if m is None or m[0].shape != y.shape or not (torch.equal(m[0], y) and torch.equal(m[1], t0)): w = torch.cat([self.Hw[y, j].float(), self.Dw[y, j, :, 3:].float().repeat_interleave(24, 2)], 2) / 255; c = torch.cat([torch.zeros_like(w[..., :1]), w.cumsum(2)], 2)
        else: c = m[2]
        return self.stat(c, a)

    def stat(self, c, a):
        """c running sums [B,courses,169]"""
        e = torch.tensor(EDGE[:8], device=self.dv); at = (a[:, None] + e[None]).clamp(max=L7); lo = torch.minimum(at[:, :-1], at[:, 1:] - 1); g = lambda i: c.gather(2, i[:, None].expand(-1, c.shape[1], -1)); m = (g(at[:, 1:]) - g(lo)) / (at[:, 1:] - lo)[:, None]; v = m.sort(1).values; n = c.shape[1] - 1; return torch.stack([m.mean(1), v[:, round(0.1 * n)], v[:, round(0.9 * n)]], 1)

    def truth(self, y, t, n=L7): r = self.row[y]; i = (t[:, None] + 1 + torch.arange(n, device=self.dv)) % self.st.n[r][:, None]; return self.st.cf_wind[r[:, None], i].float(), self.st.cf_pv[r[:, None], i].float()

    def past(self, y, t, n=48): r = self.row[y]; i = (t[:, None] + torch.arange(1 - n, 1, device=self.dv)) % self.st.n[r][:, None]; return self.st.cf_wind[r[:, None], i].float(), self.st.cf_pv[r[:, None], i].float()

    def nets(self):
        from .n4 import Outlook
        from .vnet import VNet
        def get(tag, nf): ck = torch.load(OUT / f"{tag}.pt", map_location=self.dv); assert not set(int(v) for v in ck["years"].split(",")) & set(FOLD[self.k]); n = VNet(self.G6, ck["model"]["cmu"], ck["model"]["csd"], False, nf).to(self.dv).eval(); n.load_state_dict(ck["model"]); return n.requires_grad_(False), [int(v) for v in ck["years"].split(",")]
        import os; self.E = get(os.environ.get("ENET", f"c{self.k}E"), 0)[0]; self.N4, ys = get(f"c{self.k}N4_u{STOP[self.k]}", 36); self.O = Outlook(self.st, self.st.wid[self.row], self.k, ys, seed=1)

    def at(self, V, vt):
        """[B,grid,6 prices] at the tonne price vt [B]"""
        q = self.G6.q; i = torch.bucketize(vt.float().contiguous(), q[1:-1].contiguous()); u = ((vt - q[i]) / (q[i + 1] - q[i])).clamp(0, 1).float().view(-1, 1, 1, 1); a = torch.arange(len(V), device=self.dv); return V[a, ..., i] * (1 - u) + V[a, ..., i + 1] * u

    def out36(self, y, t, win):
        """N4's 36 inputs at hour t: wind up to 168 h from the courses (win [B,3,7]), beyond 7 days as before (module on real years, drawn at its quality elsewhere), sun from the own past"""
        r = self.row[y]; p = self.O.S.pos[self.st.wid[r]]; o = self.O(p, t, torch.full((len(y),), 0.5, device=self.dv), torch.zeros_like(t), self.O.S.real[p]).clone().view(-1, 4, 9); o[:, :3, :7] = win * 3 - 1
        if CLEAN:          # beyond 7 days: own site + b (module - own site), both raw, no factor; years without the module's output (before 2005) stay as drawn
            if not hasattr(self, "far"): z = torch.load(OO / "M_raw.pt"); self.far = torch.stack([z[v][:, :, 7:].to(self.dv) if v in z else torch.full((8784, 3, 2), float("nan"), device=self.dv) for v in self.years])
            l = self.O.L[p, t].float()[:, :3, 7:]; q = (l + DEG * (self.far[y, t] - l)) * 3 - 1; real = ~torch.isnan(q).flatten(1).any(1); o[:, :3, 7:] = torch.where(real[:, None, None], q.nan_to_num(), o[:, :3, 7:]); return o.flatten(1)
        if DEG < 1: l = self.O(p, t, torch.zeros(len(y), device=self.dv), torch.zeros_like(t), torch.zeros(len(y), dtype=torch.bool, device=self.dv)).view(-1, 4, 9)[:, :3, 7:]; o[:, :3, 7:] = l + DEG * (o[:, :3, 7:] - l)          # outlook made worse: beyond 7 days own-site numbers + b (module - own-site), mean and range
        return o.flatten(1)

    @torch.no_grad()
    def cbar(self, y, t, d, vt): r = self.row[y]; return self.at(self.E(window_of(*self.past(y, t), self.st.hod[r, t], self.st.doy[r, t]), self.cap[d]), vt)

    @torch.no_grad()
    def n4(self, y, t, d, vt):
        """N4 with its windows from the courses (only to test that input)"""
        r = self.row[y]; return self.at(self.N4(window_of(*self.past(y, t), self.st.hod[r, t], self.st.doy[r, t]), self.cap[d], self.out36(y, t, self.windows(y, t))), vt)

    @torch.no_grad()
    def sweep(self, y, t, d, vt, W, S, L):
        """best along every course: W, S [B,K,>=L] hours t+1.. -> value after hour t for all states [B,K,48,6,5], against the first state"""
        B, K_ = W.shape[:2]; G = self.G6; pw, ps = self.past(y, t, 47); f = lambda p, x: torch.cat([p[:, None].expand(-1, K_, -1), x[..., :L]], 2).flatten(0, 1); XW, XS = f(pw, W), f(ps, S); rp = lambda x: x.repeat_interleave(K_, 0); dd, pr, r = rp(d), rp(vt.float()), rp(self.row[y]); e = (rp(t) + L) % self.st.n[r]; m = B * K_
        x = window_of(XW[:, L - 1:], XS[:, L - 1:], self.st.hod[r, e], self.st.doy[r, e])
        if L < L7: V = self.at(self.N4(x, self.cap[dd], rp(self.out36(y, t, self.windows(y, t, L)))), pr)              # P-single: N4 there, its outlook from hours 25 on of all courses, the same for every course (beyond 7 days and sun: as known at t)
        else: V = self.at(self.E(x, self.cap[dd]), pr)
        for b in range(L, 0, -8):
            a = max(0, b - 8); n = b - a; h = hours_(G, dd.repeat_interleave(n), XW[:, 47 + a:47 + b].flatten(), XS[:, 47 + a:47 + b].flatten()); h = {q: v.view((m, n) + v.shape[1:]) if torch.is_tensor(v) else v for q, v in h.items()}
            for j in range(n - 1, -1, -1): V = least1(G, {q: v[:, j] if torch.is_tensor(v) else v for q, v in h.items()}, V, pr); V = V - V[:, :1, :1, :1]
        return V.view((B, K_) + V.shape[1:])


# ---------------- the network ----------------
def xy(f, m, a, pr): return torch.stack([f, f.sqrt(), torch.exp(-f / 0.02), torch.exp(-f / 0.08), torch.exp(-f / 0.3), m, m * m, a, a * a, pr, pr * pr], -1)


class Att(nn.Module):
    def __init__(self, d, h=4): super().__init__(); self.h, self.n1, self.n2, self.q, self.o, self.f = h, nn.LayerNorm(d), nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d), nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x, bias=None):
        B, N, D = x.shape; q, k, v = self.q(self.n1(x)).view(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4); y = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None if bias is None else bias[:, None, None].expand(B, self.h, N, N)); x = x + self.o(y.transpose(1, 2).reshape(B, N, D)); return x + self.f(self.n2(x))


SV, NB = 3.0e4, 64


class NetP(nn.Module):
    def __init__(self, cmu, csd, single=False, D=64):
        super().__init__(); self.single = single; self.register_buffer("cmu", cmu.float()); self.register_buffer("csd", csd.float()); F = 5; self.t1, self.t3, self.t24 = nn.Linear(F, D), nn.Linear(3 * F, D), nn.Linear(24 * F, D); n = 25 if single else 47; self.pos = nn.Parameter(torch.randn(n, D) * 0.02)
        self.enc = nn.ModuleList([Att(D) for _ in range(2)]); self.out = nn.Sequential(nn.LayerNorm(2 * D), nn.Linear(2 * D, D)); self.ctx = nn.Sequential(nn.Linear(105 + 21 * single, 128), nn.GELU(), nn.Linear(128, D)); hd = lambda: nn.Sequential(nn.LayerNorm(2 * D), nn.Linear(2 * D, 256), nn.GELU(), nn.Linear(256, NB)); bs = lambda: nn.Sequential(nn.Linear(11, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, NB))
        self.ha, self.ba, self.hb, self.bb = hd(), bs(), hd(), bs(); self.ctxb = nn.Sequential(nn.Linear(105 + 21 * single, 128), nn.GELU(), nn.Linear(128, D)); self.fus = nn.ModuleList([Att(D) for _ in range(2)]); [nn.init.zeros_(p) for q in (self.ha, self.hb) for p in q[-1].parameters()]

    def tokens(self, W, S, cap):
        c = cap.view(-1, 1, 1, 5); pw, ps = W * c[..., 0] / NFULL, S * c[..., 1] / NFULL; sup = pw + ps; u = NFULL / EH / c[..., 4]; x = torch.stack([pw, ps, sup / 3, ((sup - NMIN / NFULL).cumsum(-1) * u).clamp(-4, 8) / 2, ((sup - 1).cumsum(-1) * u).clamp(-8, 8) / 2], -1); B, K_ = W.shape[:2]; h = lambda a, b, n: x[:, :, a:b].reshape(B, K_, (b - a) // n, -1)
        return torch.cat([self.t1(h(0, 24, 1)), self.t24(h(0, 24, 24))] if self.single else [self.t1(h(0, 24, 1)), self.t3(h(24, 72, 3)), self.t24(h(0, 168, 24))], 2) + self.pos

    def context(self, pw, ps, cal, cap, n, far=None): return n(torch.cat([pw * 2 - 0.7, ps * 3 - 0.3, cal, (cap - self.cmu) / self.csd] + ([far] if self.single else []), 1))              # far: P-single only, the windows beyond hour 24 that close its sweeps, the same for every course

    def encode(self, W, S, cap):
        x = self.tokens(W, S, cap); B, K_ = x.shape[:2]; x = x.flatten(0, 1)
        for f in self.enc: x = f(x)
        return self.out(torch.cat([x.mean(1), x.amax(1)], 1)).view(B, K_, -1)

    def coef_a(self, z, c): return self.ha(torch.cat([z, c[:, None].expand(-1, z.shape[1], -1)], 2))

    def coef_b(self, z, wt, c):
        x = z.detach(); lw = wt.clamp(min=1e-6).log()
        for f in self.fus: x = f(x, lw)
        return self.hb(torch.cat([(x * wt[..., None]).sum(1), c], 1))


def farwin(W, net, y, t): return W.windows(y, t, 24).flatten(1) * 3 - 1 if net.single else None


def grid_xy(G, vt): f, m, a = torch.meshgrid(G.f, G.m / P.M_MAX, G.fa, indexing="ij"); e = lambda x: x.reshape(1, -1).expand(len(vt), -1); return xy(e(f), e(m), e(a), (vt.float() / 5000)[:, None].expand(-1, f.numel()))


def calendar(W, y, t): r = W.row[y]; a, b = W.st.hod[r, t] * (2 * math.pi / 24), W.st.doy[r, t] * (2 * math.pi / 365.25); return torch.stack([a.sin(), a.cos(), b.sin(), b.cos()], 1).float()


class Player:
    """value after the hour on the grid, for the play: courses renewed every 3 hours; how: normal | truth, truth24, truth72 | shuffle (day paths exchanged between the courses) | mean | nob"""
    def __init__(self, W, net, how="normal"): self.W, self.net, self.how = W, net, how

    @torch.no_grad()
    def __call__(self, y, t, d, vt, parts=False):
        W, n = self.W, self.net; cap = W.cap[d]; w, s, wt = W.courses(y, t, d); C0 = W.n4(y, t, d, vt) if self.how == "N4" else W.cbar(y, t, d, vt); C0 = C0 - C0[:, :1, :1, :1]
        if n is None: return C0
        if self.how.startswith("truth"): w, s = self.true(w, s, y, t, int(self.how[5:] or L7))
        if self.how == "mean": w, s = [(x * wt[..., None]).sum(1, keepdim=True).expand(-1, K, -1) for x in (w, s)]
        if self.how == "shuffle": g = torch.Generator(device=W.dv).manual_seed(int(t[0]) // STEP); k = torch.rand(len(y), K, device=W.dv, generator=g).argsort(1)[..., None].expand(-1, -1, L7 - 24); w, s = [torch.cat([x[..., :24], x[..., 24:].gather(1, k)], 2) for x in (w, s)]
        with torch.autocast("cuda", dtype=torch.bfloat16): pw, ps = W.past(y, t); cal = calendar(W, y, t); far = farwin(W, n, y, t); z = n.encode(w, s, cap); ca = (n.coef_a(z, n.context(pw, ps, cal, cap, n.ctx, far)) * wt[..., None]).sum(1); cb = n.coef_b(z, wt, n.context(pw, ps, cal, cap, n.ctxb, far))
        X = grid_xy(W.G, vt); A = SV * torch.einsum("bn,bgn->bg", ca.float(), n.ba(X)).view(C0.shape); B = SV * torch.einsum("bn,bgn->bg", cb.float(), n.bb(X)).view(C0.shape); A, B = A - A[:, :1, :1, :1], B - B[:, :1, :1, :1]
        return (C0, A, B) if parts else C0 + A + (0 if self.how == "nob" else B)

    def true(self, w, s, y, t, h): return [torch.cat([a[:, None, :h].expand(-1, K, -1), b[..., h:]], 2) for a, b in zip(self.day(*self.W.truth(y, t)), (w, s))]        # hours 1 .. h true, the rest as drawn

    def day(self, w, s): f = lambda x: torch.cat([x[:, :72], x[:, 72:].view(len(x), 4, 24).mean(2).repeat_interleave(24, 1)], 1); return f(w), f(s)


# ---------------- stage 1: sweeps ----------------
def draw(W, n, g, pool):
    dv = W.dv; y = pool[torch.randint(len(pool), (n,), generator=g, device=dv)]; new = torch.nonzero(~W.isold[pool]).flatten(); h = n // 2; y[:h] = pool[new[torch.randint(len(new), (h,), generator=g, device=dv)]]                          # half of the draws from 2005 on (real module, real sun), half 1981-2004
    t = torch.randint(48, 8760 - 2 * L7 - 80, (n,), generator=g, device=dv); d = torch.randint(25, (n,), generator=g, device=dv); f5 = torch.tensor(PL, device=dv); d[::2] = f5[torch.randint(5, (len(d[::2]),), generator=g, device=dv)]
    vt = torch.where(torch.rand(n, generator=g, device=dv) < 0.35, torch.full((n,), 5000.0, device=dv), 5000 * torch.rand(n, generator=g, device=dv)); return y, t, d, vt


def pools(W): held = torch.tensor([y in HELD15[W.k] for y in W.train], device=W.dv); i = torch.arange(len(W.train), device=W.dv); return i[~held], i[held]


@torch.no_grad()
def targets(a):
    """stored: 17 courses + the mean course, value after hour t for all states at one tonne price, and Cbar there. multi: 168 h, single: 24 h"""
    W = World(a.fold); W.nets(); g = torch.Generator(device=W.dv).manual_seed(a.fold * 10 + a.part); fit, held = pools(W); B = 16; tic = time.time(); L = 24 if a.single else L7; buf = []; n = 2 if a.smoke else a.n
    for i in range(n):
        y, t, d, vt = draw(W, B, g, held if i % 16 == 15 else fit); w, s, wt = W.courses(y, t, d); wf, sf, _ = W.courses(y, t, d, True); m = lambda x: torch.cat([x, (x * wt[..., None]).sum(1, keepdim=True)], 1)
        V = W.sweep(y, t, d, vt, m(wf), m(sf), L); C0 = W.cbar(y, t, d, vt); buf.append([x.cpu() for x in (y, t, d, vt, (V / 1000).half(), ((C0 - C0[:, :1, :1, :1]) / 1000).half())])
        if i == 1 or i % 200 == 199: print(f"fold {a.fold} {'single' if a.single else 'multi'}: {i + 1} of {n} batches of {B}, {(time.time() - tic) / (i + 1):.2f} s each, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB | spread of the value of a full tank between the courses {V[:, :K, -1, 0, 0].std(1).mean() / 1000:.1f}, Cbar {(C0[:, -1, 0, 0] - C0[:, 0, 0, 0]).mean() / 1000:.1f}, weighted mean of the sweeps {(V[:, :K, -1, 0, 0] * wt).sum(1).mean() / 1000:.1f} thousand USD", flush=True)
        if not a.smoke and (i % 400 == 399 or i == n - 1): torch.save([torch.cat(x) for x in zip(*buf)], PO / f"tar_{a.fold}_{'s' if a.single else 'm'}_{a.part}_{i // 400}.pt"); buf = []


def d3(V, f, ch):
    """differences between neighbouring states, scaled as in rl1/vnet.py; V [..,48,6,5], ch [..]"""
    dH = (f[1:] - f[:-1]).view(-1, 1, 1) * ch[..., None, None, None]; return (V[..., 1:, :, :] - V[..., :-1, :, :]) / dH / 20, (V[..., 1:, :] - V[..., :-1, :]) / 200, (V[..., 1:] - V[..., :-1]) / 100


def loss3(e, f, ch, w=None):
    o = [(q ** 2).flatten(-3).mean(-1) for q in d3(e, f, ch)]; x = o[0] + 0.02 * o[1] + 0.005 * o[2]; return x if w is None else (x * w).sum(-1)


def tag(a): return f"{'P1' if a.single else 'Pm'}_{a.fold}"


def fit_a(a):
    W = World(a.fold); dv = W.dv; torch.manual_seed(0); L = "s" if a.single else "m"; F = sorted(PO.glob(f"tar_{a.fold}_{L}_*.pt")); D = [torch.cat(x) for x in zip(*[torch.load(f) for f in F])]; y, t, d, vt = [x.to(dv) for x in D[:4]]; V, C0 = D[4].to(dv), D[5].to(dv); held = torch.isin(y, pools(W)[1]); I, H = torch.nonzero(~held).flatten(), torch.nonzero(held).flatten(); H = H[:: max(1, len(H) // 1024)] if len(H) else I[:32]; print(f"{tag(a)}: {len(I)} issues to fit on, {len(H)} of withheld training years", flush=True)
    net = NetP(W.cap.mean(0), W.cap.std(0).clamp(min=1e-6), a.single).to(dv); pa = [p for n, p in net.named_parameters() if not n.startswith(("hb", "bb", "fus", "ctxb"))]; opt = torch.optim.AdamW(pa, lr=1e-3, weight_decay=0.01); g = torch.Generator(device=dv).manual_seed(0); U = 20 if a.smoke else a.updates; tic = time.time(); acc = []; print(sum(p.numel() for p in net.parameters()), "parameters")
    def run(i, mean):
        w, s, wt = W.courses(y[i], t[i], d[i]); cap = W.cap[d[i]]; T = V[i].float() * 1000; T, Tm = T[:, :K], T[:, K:]
        if mean: w, s = [(x * wt[..., None]).sum(1, keepdim=True) for x in (w, s)]; T, wt = Tm, torch.ones(len(i), 1, device=dv)
        pw, ps = W.past(y[i], t[i])
        with torch.autocast("cuda", dtype=torch.bfloat16): z = net.encode(w, s, cap); c = net.coef_a(z, net.context(pw, ps, calendar(W, y[i], t[i]), cap, net.ctx, farwin(W, net, y[i], t[i])))
        A = SV * torch.einsum("bkn,bgn->bkg", c.float(), net.ba(grid_xy(W.G, vt[i]))).view(T.shape); R = T - C0[i].float()[:, None] * 1000; ch = cap[:, 4]; e = A - R; return loss3(e, W.G.f, ch[:, None].expand(-1, e.shape[1]), wt), loss3((e * wt[..., None, None, None]).sum(1), W.G.f, ch), loss3((R * wt[..., None, None, None]).sum(1), W.G.f, ch), loss3(R, W.G.f, ch[:, None].expand(-1, e.shape[1]), wt)
    for u in range(1, U + 1):
        for q in opt.param_groups: q["lr"] = 1e-3 * min(1, u / 200) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * u / U)))
        l = run(I[torch.randint(len(I), (32,), generator=g, device=dv)], u % 4 == 0); x = (l[0] + 2 * l[1]).mean(); opt.zero_grad(); x.backward(); nn.utils.clip_grad_norm_(pa, 1.0); opt.step(); acc.append(torch.stack([v.mean() for v in l]).detach())
        if u % (10 if a.smoke else 1000) == 0:
            with torch.no_grad(): h = torch.stack([torch.stack([v.mean() for v in run(i, False)]) for i in H.split(32)]).mean(0)
            q = torch.stack([v for j, v in enumerate(acc) if j % 4 != 3]).mean(0); acc = []; print(f"{tag(a)} a, {u}: share of the squared slopes beyond Cbar explained, single course {1 - q[0] / q[3]:.3f}, mean over the courses {1 - q[1] / q[2]:.3f} | withheld years {1 - h[0] / h[3]:.3f} {1 - h[1] / h[2]:.3f} | {(time.time() - tic) / u:.3f} s/update, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
    None if a.smoke else torch.save(dict(net=net.state_dict(), stage="a"), PO / f"{tag(a)}_a.pt")


def load(W, a, stage): n = NetP(W.cap.mean(0), W.cap.std(0).clamp(min=1e-6), a.single).to(W.dv).eval(); n.load_state_dict(torch.load(PO / f"{tag(a)}_{stage}.pt", map_location=W.dv)["net"]); return n.requires_grad_(False)


# ---------------- stage 2: plays on real training weather ----------------
@torch.no_grad()
def options(G, d, s, w, p, V, vt, g, n=3):
    """the best action and n-1 others (drawn with chance exp(-extra cost / 30 USD) among the allowed ones, other tank or load than the best) -> actions [B,n,4], state after [B,n,3] (tank share, load share, warm share), cost now [B,n], V there [B,n]"""
    c = G.pl.caps[d].float(); B = len(d); f = lambda x: x.float(); N = c[:, 2]; v5 = lambda x: x.view(-1, 1, 1, 1, 1); m0 = f(s["m"]); lo, hi = (m0 - P.RAMP).clamp(min=P.M_MIN)[:, None], (m0 + P.RAMP).clamp(max=P.M_MAX)[:, None]; m = torch.cat([lo, hi, torch.linspace(P.M_MIN, P.M_MAX, 21, device=G.dev)[None].expand(B, -1)], 1); ok = (m >= lo - 1e-3) & (m <= hi + 1e-3); Ek = (1 - P.LOSS) * f(s["E"]); bm = P.C_RATE * c[:, 3]
    chm = torch.minimum(bm, (P.SOC_MAX * c[:, 3] - Ek) / P.ETA_CH).clamp(min=0); dim = torch.minimum(bm, P.ETA_DIS * (Ek - P.SOC_MIN * c[:, 3])).clamp(min=0); A = f(s["n_on"] + s["n_sb"])[:, None]; h = hour(G.pl, d, w, p, f(s["H"])[:, None], m, bat=(chm, dim), ncap=A); i, fh = G.idx(h["H1"], v5(c[:, 4])); x = m.contiguous(); j = (torch.searchsorted(G.m, x, right=True) - 1).clamp(0, NM - 2); fm = ((x - G.m[j]) / (G.m[j + 1] - G.m[j])).clamp(0, 1).view(B, 1, -1, 1, 1); j = j.view(B, 1, -1, 1, 1).expand_as(i); A1 = h["n"] + h["nsb"]
    val = (G.value(V[..., None], i, fh, j, A1, v5(N)) * (1 - fm[..., None]) + G.value(V[..., None], i, fh, j + 1, A1, v5(N)) * fm[..., None])[..., 0]; now = h["cost"] + P.C_COLD * (h["n"] - A.view(-1, 1, 1, 1, 1)).clamp(min=0) - vt.float().view(-1, 1, 1, 1, 1) * m.view(B, 1, -1, 1, 1) / 1000; fl = torch.zeros_like(m, dtype=torch.bool); fl[:, 0] = True; bad = (~ok.view(B, 1, -1, 1, 1) | ((h["uns"] > 1e-3) & ~fl.view(B, 1, -1, 1, 1))).expand_as(val); q = torch.where(bad, torch.full_like(val, 1e30), now + val).reshape(B, -1); k0 = q.argmin(1, keepdim=True)
    r = lambda y: y.expand_as(val).reshape(B, -1); H1, M1 = r(h["H1"]) / c[:, 4:5], r(m.view(B, 1, -1, 1, 1)) / P.M_MAX; ap = ((H1 - H1.gather(1, k0)).abs() * c[:, 4:5] > 15) | ((M1 - M1.gather(1, k0)).abs() > 0.03); e = torch.where(ap & (q < 1e29), torch.exp(-(q - q.gather(1, k0)) / 30) + 1e-7, torch.zeros_like(q)); one = e.sum(1) > 0; e[~one] = 1e-9; k = torch.cat([k0, torch.multinomial(e, n - 1, generator=g)], 1); k = torch.where(q.gather(1, k) < 1e29, k, k0); t = lambda y: r(y).gather(1, k)
    return torch.stack([t(h["P"]) / (P.M_PEM * N[:, None]), t(m.view(B, 1, -1, 1, 1)), t(h["b"][..., None, None]) / bm[:, None], t(h["nsb"]) / N[:, None]], -1).double(), torch.stack([H1.gather(1, k), M1.gather(1, k), t(A1) / N[:, None]], -1), t(now), t(val)


def grid1(W, d, x, V):
    """V [B,48,6,5] at the states x [B,3]"""
    G = W.G; c = W.cap[d]; i, fh = G.idx(x[:, 0:1] * c[:, 4:5], c[:, 4:5]); m = (x[:, 1] * P.M_MAX).contiguous(); j = (torch.searchsorted(G.m, m, right=True) - 1).clamp(0, NM - 2); f = ((m - G.m[j]) / (G.m[j + 1] - G.m[j])).clamp(0, 1)[:, None, None]; j = j[:, None]; A = x[:, 2:3] * c[:, 2:3]; return (G.value(V[..., None], i, fh, j, A, c[:, 2:3]) * (1 - f) + G.value(V[..., None], i, fh, j + 1, A, c[:, 2:3]) * f)[:, 0, 0]


@torch.no_grad()
def plays(a):
    W = World(a.fold); W.nets(); dv = W.dv; G = W.G; g = torch.Generator(device=dv).manual_seed(100 * a.round + a.part); fit, held = pools(W); me = Player(W, load(W, a, "a" if a.round == 1 else f"b{a.round - 1}")); pre = Player(W, None); B, n = a.B, 3; tic = time.time(); buf = []; N = 2 if a.smoke else a.n; H = 24 if a.smoke else L7; un = lambda x: x.repeat_interleave(n, 0)
    for b in range(N):
        y, t, d, vt = draw(W, B, g, held if b % 8 == 7 else fit); t = t - t % STEP + b % STEP; r = W.row[y]; cp = G.pl.caps[d]; f = lambda lo, hi: lo + (hi - lo) * torch.rand(B, generator=g, device=dv, dtype=torch.float64); A = torch.round(f(0, 1) * cp[:, 2]); s = dict(E=f(P.SOC_MIN, P.SOC_MAX) * cp[:, 3], H=f(0, 1) ** 1.5 * cp[:, 4], m=f(P.M_MIN, P.M_MAX), n_on=torch.zeros_like(A), n_sb=A, prod=torch.zeros_like(A)); sim = Sim(cp, hard=True); wx = lambda t: (W.st.cf_wind[r, t], W.st.cf_pv[r, t])
        for _ in range(4 if a.smoke else 48): w, p = wx(t); s, _i = sim.step(s, G.act(d, s, w, p, pre(y, t, d, vt)[..., None], vt).double(), w.double(), p.double()); t = t + 1
        w, p = wx(t); C0, Aa, Bb = me(y, t, d, vt, True); acts, x, now, _ = options(G, d, s, w, p, C0 + Aa + Bb, vt, g, n); D, Y, R, V2, X = un(d), un(y), un(r), un(vt), x.flatten(0, 1); known, ce = grid1(W, D, X, un(C0 + Aa)), grid1(W, D, X, un(C0)).view(B, n); sim = Sim(G.pl.caps[D], hard=True); s = {q: un(v) for q, v in s.items()}; tt = un(t); c = torch.zeros(B * n, device=dv, dtype=torch.float64); act = acts.flatten(0, 1)
        for h in range(H + 1):
            w, p = W.st.cf_wind[R, tt], W.st.cf_pv[R, tt]
            if h: act = G.act(D, s, w, p, me(Y, tt, D, V2)[..., None], V2).double()
            s, o = sim.step(s, act, w.double(), p.double())
            if h: c += o["c_run"] + o["c_uns"] + o["c_cold"] - V2 * o["m_MeOH"] / 1000
            else: chk = (s["H"].float() / W.cap[D, 4] - X[:, 0]).abs().max()
            last = tt; tt = tt + 1
        e = torch.stack([(s["H"] / G.pl.caps[D, 4]).float(), (s["m"] / P.M_MAX).float(), ((s["n_on"] + s["n_sb"]) / G.pl.caps[D, 2]).float()], 1); c += grid1(W, D, e, me(Y, last, D, V2)).double(); T = (c.float() - known).view(B, n); buf.append([v.cpu() for v in (y, t, d, vt, x, c.float().view(B, n) - ce, now)]); df = T[:, 1:] - T[:, :1]
        if b == 1 or b % 25 == 24: print(f"{tag(a)} plays, round {a.round}: {b + 1} of {N} batches of {B} x {n}, {(time.time() - tic) / (b + 1):.1f} s each | difference of realised cost minus C and a, other minus best: mean {df.mean():+.1f}, spread {df.std():.0f} USD, per 100 kg of tank {(df * (x[:, 1:, 0] - x[:, :1, 0]) * W.cap[d, 4:5]).sum() / ((x[:, 1:, 0] - x[:, :1, 0]) * W.cap[d, 4:5]).pow(2).sum() * 100:+.1f} | state check {chk:.1e} | peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        if not a.smoke and (b % 100 == 99 or b == N - 1): torch.save([torch.cat(v) for v in zip(*buf)], PO / f"play_{tag(a)}_r{a.round}_{a.part}.pt")


def fit_b(a):
    W = World(a.fold); dv = W.dv; torch.manual_seed(1); F = sorted(PO.glob(f"play_{tag(a)}_r*_*.pt")); y, t, d, vt, x, T, now = [torch.cat(v).to(dv) for v in zip(*[torch.load(f) for f in F])]; held = torch.isin(y, pools(W)[1]); I, H = torch.nonzero(~held).flatten(), torch.nonzero(held).flatten(); net = load(W, a, "a").train(); pb = [p.requires_grad_(True) for n, p in net.named_parameters() if n.startswith(("hb", "bb", "fus", "ctxb"))]; opt = torch.optim.AdamW(pb, lr=5e-4, weight_decay=0.1); g = torch.Generator(device=dv).manual_seed(1); U = 20 if a.smoke else a.updates; tic = time.time(); acc = []
    if not len(H): H = I[:8]
    PL_ = Player(W, None)
    @torch.no_grad()
    def slope():
        """mean change of b per 100 kg of tank, tank 5 to 60 % full, load and warm modules as in the stored states"""
        i = H[:512]; w, s, wt = W.courses(y[i], t[i], d[i]); cap = W.cap[d[i]]; z = net.encode(w, s, cap); c = net.coef_b(z, wt, net.context(*W.past(y[i], t[i]), calendar(W, y[i], t[i]), cap, net.ctxb, farwin(W, net, y[i], t[i]))); v = [SV * (c * net.bb(xy(torch.full((len(i),), q, device=dv), x[i, 0, 1], x[i, 0, 2], vt[i] / 5000))).sum(1) for q in (0.05, 0.6)]; return ((v[1] - v[0]) / (0.55 * cap[:, 4]) * 100).mean().item()
    def run(i, how=""):
        """T = realised value minus C_E at the three states; the part of a is taken off with a's answer to the courses SHOWN here"""
        w, s, wt = W.courses(y[i], t[i], d[i]); cap = W.cap[d[i]]; pw, ps = W.past(y[i], t[i])
        if how == "mean": w, s = [(v * wt[..., None]).sum(1, keepdim=True).expand(-1, K, -1) for v in (w, s)]
        if how.startswith("truth"): w, s = PL_.true(w, s, y[i], t[i], int(how[5:] or L7))
        far = farwin(W, net, y[i], t[i]); cal = calendar(W, y[i], t[i]); X = xy(x[i, :, 0], x[i, :, 1], x[i, :, 2], (vt[i] / 5000)[:, None].expand(-1, x.shape[1])); f = lambda c, bs: SV * torch.einsum("bn,bjn->bj", c.float(), bs(X)); df = lambda v: v[:, 1:] - v[:, :1]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16): z = net.encode(w, s, cap); ca = (net.coef_a(z, net.context(pw, ps, cal, cap, net.ctx, far)) * wt[..., None]).sum(1)
        with torch.autocast("cuda", dtype=torch.bfloat16): c = net.coef_b(z, wt, net.context(pw, ps, cal, cap, net.ctxb, far))
        with torch.no_grad(): q = df(T[i]) - df(f(ca, net.ba))
        return df(f(c, net.bb)), q * 0 if how == "truth" else q
    print(f"{tag(a)} b, round {a.round}: {len(I)} states to fit on, {len(H)} withheld", flush=True)
    kinds = ["truth", "truth24", "mean", ""] * 2 + ["mean"] * 3 + [""] * 9                                         # of 20 batches: 2 all true (nothing unknown, b = 0; P-single: true as far as it sees), 2 true in hours 1-24 only, 5 the mean course
    for u in range(1, U + 1):
        for q in opt.param_groups: q["lr"] = 5e-4 * min(1, u / 100) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * u / U)))
        p, q = run(I[torch.randint(len(I), (256,), generator=g, device=dv)], kinds[u % 20]); l = nn.functional.huber_loss(p / 100, q / 100, delta=3.0); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(pb, 1.0); opt.step(); acc.append(l.item())
        if u % (10 if a.smoke else 500) == 0:
            with torch.no_grad(): h = [torch.cat(v) for v in zip(*[run(i) for i in H.split(256)])]; hb = nn.functional.huber_loss; e = (hb(h[0] / 100, h[1] / 100, delta=3.0, reduction="none") - hb(h[1] * 0, h[1] / 100, delta=3.0, reduction="none")).mean(1); yh = y[H]; by = torch.stack([e[yh == v].mean() for v in torch.unique(yh)])
            print(f"{tag(a)} b, {u}: loss {sum(acc) / len(acc):.4f} | withheld years, loss with b minus without {e.mean():+.5f} +- {by.std() / len(by) ** 0.5:.5f} over {len(by)} years, slope of the truth on b {(h[0] * h[1]).sum() / (h[0] ** 2).sum():.2f}, size of b {h[0].abs().mean():.1f} USD, mean slope over the tank {slope():+.1f} USD per 100 kg | {(time.time() - tic) / u:.3f} s/update", flush=True); acc = []
    None if a.smoke else torch.save(dict(net=net.state_dict(), stage="b", slope=((h[0] * h[1]).sum() / (h[0] ** 2).sum()).item()), PO / f"{tag(a)}_b{a.round}.pt")


# ---------------- score ----------------
@torch.no_grad()
def score(a):
    """exam: real left-out years of the fold | held: the five training years withheld from a and b, for every choice (table, with or without b)"""
    W = World(a.fold); W.nets(); st, dv, k = W.st, W.dv, a.fold; T = 240 if a.smoke else 8760; o_ = torch.load(OUT / f"twotables_c{k}N4_u{STOP[k]}.pt", map_location=dv); F, ys = o_[a.table], o_["years"]
    te = len(W.train) + torch.arange(len(FOLD[k]), device=dv) if a.where == "exam" else pools(W)[1]; Yn = [W.years[i] for i in te.tolist()]; n = len(te); pt = torch.tensor(PL, device=dv); d = pt.repeat_interleave(n); y = te.repeat(5); r = W.row[y]; own = Own(F, ys, torch.arange(5, device=dv).repeat_interleave(n), st.source_year[r]); N0 = {q: v.view(5, n, 11)[..., 0].flatten() for q, v in torch.load(OUT / (f"reserve{a.reserve}_N4_{k}.pt" if a.reserve else f"common_N4_{k}.pt"))["test"].items()} if a.where == "exam" else None; Y = st.source_year[r].cpu(); nm0 = "N4"
    for how in a.how.split(","):
        net = None if how in ("N4", "E") else load(W, a, a.stage); pl = Player(W, net, how); tic = time.time()
        def pick(t, s): vt = P.C_SHORT * own(t // 24, (T + a.reserve - s["prod"]).float()); tt = torch.full((len(r),), t, device=dv); return W.G.act(d, s, st.cf_wind[r, t], st.cf_pv[r, t], pl(y, tt, d, vt)[..., None], vt).double()
        o = {q: v.cpu() for q, v in play(W.G.pl, d, st.cf_wind[r, :T], st.cf_pv[r, :T], start_state(W.G.pl.caps[d]), pick).items() if q in KEYS}
        if N0 is None: N0, nm0 = o, how
        z = o["settled"] - N0["settled"]; by = torch.stack([z[Y == v].mean() for v in Yn]); df = lambda q, c: f"{o[q].mean() * c:.1f} ({(o[q] - N0[q]).mean() * c:+.1f})"; None if a.smoke else torch.save(dict(rows=r.cpu(), years=Yn, res=o), OUT / f"{PO.name}_{tag(a)}_{a.stage}_{how}_{a.where}_{a.table}_r{a.reserve}.pt")
        print(f"{tag(a)} {a.stage} {how}, {a.where} years, table {a.table}, aim 8760 + {a.reserve} t: settled {o['settled'].mean():.1f}, minus {nm0} {z.mean():+.1f} +- {by.std() / n ** 0.5:.1f} | by year {[(v, round(q, 1)) for v, q in zip(Yn, by.tolist())]} by plant {[(p, round(z[d.cpu() == p].mean().item(), 1)) for p in PL]} | USD/t: shortage {df('short', 1)} unserved {df('uns', 1)} cold {df('coldc', 1)} running {df('run', 1)}; missing t {df('short', 1.752)} | {time.time() - tic:.0f} s", flush=True)


@torch.no_grad()
def export(a):
    """the 17 courses P sees, for the rolling LP: left-out years of the fold, five plants, one file per year"""
    from .fuse import chosen
    W = World(a.fold, only=None if STEP > 1 else FOLD[a.fold]); dv = W.dv; T = torch.arange(0, 8760, STEP, device=dv); pt = torch.tensor(PL, device=dv); f8 = lambda x: (x * 250).round().byte().cpu().numpy(); (P.ROOT / "out" / "share" / PO.name).mkdir(exist_ok=True)
    for i, yy in enumerate(FOLD[a.fold]):
        o = [[], [], [], [], []]
        for t in T.split(32): n = len(t); y = torch.full((n * 5,), len(W.train) + i, device=dv); w, s, wt, _ = W.issued(y, t.repeat_interleave(5), pt.repeat(n)); [q.append(v.view((n, 5) + v.shape[1:])) for q, v in zip(o, (w, s, wt))]; mw, ms, _ = chosen(W, y, t.repeat_interleave(5), pt.repeat(n), 256); [q.append(v.mean(1).view(n, 5, 72)) for q, v in zip(o[3:], (mw, ms))]
        w, s, wt, mw, ms = [torch.cat(q) for q in o]; day = lambda x: x[..., 72:].view(x.shape[:3] + (4, 24)).mean(-1); f = P.ROOT / "out" / "share" / PO.name / f"courses17_new_{yy}.npz"
        np.savez_compressed(f, wind=f8(w[..., :72]), sun=f8(s[..., :72]), wind_day4_7=f8(day(w)), sun_day4_7=f8(day(s)), weight=wt.float().cpu().numpy(), mean_wind=f8(mw), mean_sun=f8(ms), issue_hour=T.cpu().numpy(), lead_hours=np.arange(1, 73), plants=np.array(PL), scale=250, axes=np.array(["renewal", "plant", "course", "lead"])); print(f.name, tuple(w.shape), f.stat().st_size, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--fold", type=int, required=True); ap.add_argument("--single", action="store_true"); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--part", type=int, default=0); ap.add_argument("--n", type=int, default=1200); ap.add_argument("--B", type=int, default=96); ap.add_argument("--round", type=int, default=1); ap.add_argument("--updates", type=int, default=12000); ap.add_argument("--stage", default="b2"); ap.add_argument("--where", default="exam"); ap.add_argument("--table", default="now"); ap.add_argument("--reserve", type=int, default=40, help="year-end rule, chosen on training years with N4"); ap.add_argument("--how", default="normal,nob,truth,truth24,truth72,shuffle,mean"); a = ap.parse_args()
    dict(sun=lambda a: World(a.fold).makesun(), targets=targets, a=fit_a, plays=plays, b=fit_b, score=score, export=export)[a.cmd](a)
