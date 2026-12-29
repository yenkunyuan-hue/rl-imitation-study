"""Batch 9, N4: E with outlook numbers as inputs: for the nine windows of rl1/outlook.py the wind mean, 10 % and 90 % and the sun mean (capacity factors) = 36 numbers.
Real years: wind from the own module M (past maps, trained on 1981-2004). Synthetic years have no maps: the outlook is DRAWN,
  r = truth - local outlook, outlook = local + q r + sqrt(q (1 - q)) sigma e, width = local width x sqrt(1 - q):  the slope of the truth on it is 1, the share of r it explains is q.
  q_real and sigma depend on the window and on the level of the local outlook (five classes, linear in between), sigma also on the season; sigma = s x width of the local outlook; the spectrum of e is fitted so that the drawn part has the covariance over windows and issue hours of the real module's
  (outlook - local); negative eigenvalues cut. q_real, s and the spectra come from the real TRAINING years of the fold.
  Quality level of a path, L uniform in 0..1: q = 2 L q_real below 1/2, q_real + (2 L - 1) (1 - q_real) above.
Real years: the module is mixed with the local outlook, local + b (module - local), b per window fitted on the training years, so that the slope of the truth on it is 1 as for the drawn ones.
Local outlook (wind quantiles, sun mean): network on the site's own past, trained on the training years, cross-fitted by source year; sun is local for real and synthetic years.
usage: python -m rl1.n4 --fold 1    (fits everything, prints the checks, saves out/outlook/n4_{fold}.pt)"""
import argparse
import math
import time

import numpy as np
import torch
import torch.nn as nn

from . import params as P
from .outlook import EDGE, NW, OUT as OO, pin

FO, POOL = 6, 256
HW = torch.tensor([b - a for a, b in zip(EDGE, EDGE[1:])], dtype=torch.float32)


class Series:
    """windows of all needed weather series: truth of the nine windows for wind and sun, past features"""
    def __init__(self, st, W):
        dev = st.dev; self.st, self.W, self.T = st, W, st.T; self.pos = torch.full((st.W,), -1, device=dev); self.pos[W] = torch.arange(len(W), device=dev); self.r = st.w_run[W]; self.n = st.n[self.r]; self.sy = st.source_year[self.r]; self.real = st.is_real[self.r]
        i = torch.arange(3 * self.T, device=dev)[None] % self.n[:, None]; self.c = [torch.cat([torch.zeros(len(W), 1, device=dev, dtype=torch.float64), x[self.r[:, None], i].double().cumsum(1)], 1) for x in (st.cf_wind, st.cf_pv)]      # circle, as the environment itself

    def truth(self, p, t, k):
        e = torch.tensor(EDGE, device=t.device); c = self.c[k][p[:, None], (t + self.n[p])[:, None] + 1 + e[None]]; return ((c[:, 1:] - c[:, :-1]) / (e[1:] - e[:-1])).float()

    def past(self, p, t):
        st = self.st; r = self.r[p]; w, s = st.wx(r, t, torch.arange(-71, 1, device=t.device)); j = torch.arange(3, 30, device=t.device)[None]; e = (t + self.n[p])[:, None] + 1 - 24 * j; D = [((c[p[:, None], e] - c[p[:, None], e - 24]) / 24).float() for c in self.c]
        a, b = st.hod[r, t] * (2 * math.pi / 24), st.doy[r, t] * (2 * math.pi / 365.25); return torch.cat([w.float() * 2 - 0.7, s.float() * 3 - 0.3, D[0] * 2 - 0.7, D[1] * 3 - 0.3, torch.stack([a.sin(), a.cos(), b.sin(), b.cos(), (2 * b).sin(), (2 * b).cos()], 1).float()], 1)


def mlp(): return nn.Sequential(nn.Linear(144 + 54 + 6, 512), nn.GELU(), nn.Dropout(0.2), nn.Linear(512, 512), nn.GELU(), nn.Dropout(0.2), nn.Linear(512, NW * 5))


def split(z):
    """-> wind mean [B,9], quantiles [B,9,3], sun mean [B,9]"""
    z = z.view(-1, NW, 5); f = nn.functional.softplus; return z[..., 0] * 0.3 + 0.35, torch.stack([z[..., 1] - f(z[..., 2]), z[..., 1], z[..., 1] + f(z[..., 3])], -1) * 0.3 + 0.35, z[..., 4] * 0.15 + 0.12


class Local:
    def __init__(self, S, k, years, steps=6000):
        dev = S.st.dev; self.fold = {y: i % FO for i, y in enumerate(sorted(years))}; self.nets = [mlp().to(dev) for _ in range(FO)]; f = OO / f"local_c{k}.pt"
        if f.exists():
            for n, s in zip(self.nets, torch.load(f, map_location=dev)): n.load_state_dict(s); n.eval()
            return
        fo = torch.tensor([self.fold.get(int(y), -1) for y in S.sy], device=dev); tic = time.time()
        for i, n in enumerate(self.nets):
            torch.manual_seed(i); g = torch.Generator(device=dev).manual_seed(i); w = torch.nonzero((fo >= 0) & (fo != i)).flatten(); opt = torch.optim.AdamW(n.parameters(), lr=1e-3, weight_decay=0.05); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.05)
            for _ in range(steps):
                p = w[torch.randint(len(w), (2048,), generator=g, device=dev)]; t = (torch.rand(2048, generator=g, device=dev) * S.n[p]).long(); m, q, s = split(n(S.past(p, t))); y, z = S.truth(p, t, 0), S.truth(p, t, 1); l = ((m - y) ** 2).mean() * 10 + pin(q, y).mean() * 3 + ((s - z) ** 2).mean() * 40; opt.zero_grad(); l.backward(); opt.step(); sch.step()
            n.eval()
        torch.save([n.state_dict() for n in self.nets], f); print(f"local outlook, {FO} networks, {time.time() - tic:.0f} s", flush=True)

    @torch.no_grad()
    def table(self, S):
        """for every hour of every series [W,T,9] each: wind mean, q10, q90, sun mean"""
        o = torch.zeros(len(S.W), S.T, 4, NW, device=S.st.dev, dtype=torch.float16)
        for i in range(len(S.W)):
            n = int(S.n[i]); y = int(S.sy[i]); t = torch.arange(n, device=S.st.dev); x = S.past(torch.full_like(t, i), t); L = [split(m(x)) for m in ([self.nets[self.fold[y]]] if y in self.fold else self.nets)]; m, q, s = [torch.stack([l[j] for l in L]).mean(0) for j in range(3)]
            o[i, :n] = torch.stack([m, torch.minimum(q[..., 0], m - 0.005), torch.maximum(q[..., 2], m + 0.005), s], 1).clamp(0, 1).half()
        return o


def spectra(x, n):
    """x [Y,N,9] -> smoothed spectral matrices on n/2+1 frequencies, averaged over the years; sum over frequencies = covariance"""
    X = torch.fft.rfft(x - x.mean(1, keepdim=True), n=n, dim=1) / n; S = torch.einsum("yfi,yfj->fij", X, X.conj()) / len(x) * (n / x.shape[1]); S[1:] *= 2; w = 4; k = torch.arange(-w, w + 1, device=x.device); i = (torch.arange(len(S), device=x.device)[:, None] + k[None]).abs().clamp(max=len(S) - 1); return S[i].mean(1)


class Outlook:
    """the 36 inputs. mode 'train': quality level per path; 'score' + src local | module | truth"""
    def __init__(self, st, W, k, years, fit=False, seed=0):
        dev = st.dev; self.S = S = Series(st, W); self.k = k; f = OO / f"n4_{k}.pt"; self.L = Local(S, k, years).table(S); tt = torch.arange(S.T, device=dev); self.Tw = torch.stack([S.truth(torch.full_like(tt, i), tt % S.n[i], 0).half() for i in range(len(W))])                    # [W,T,9]
        self.R = self.real_module(st, W); self.sea = lambda i: ((st.month[S.r[i]] + 1).clamp(0, 12) % 12 // 3)                    # 0 = Dec-Feb, 1 = Mar-May, ..
        if fit: self.fit(years, f)
        self.take(torch.load(f, map_location=dev), seed); S.c = None; torch.cuda.empty_cache()

    def real_module(self, st, W):
        """M's outlook [W,T,3,9] in capacity factor for the real series, nan elsewhere (synthetic years, last day of 2020)"""
        z = torch.load(OO / "M_table.pt", map_location=st.dev); I = torch.nonzero(self.S.real).flatten().tolist(); self.ri = torch.full((len(W),), len(I), device=st.dev); o = torch.full((len(I) + 1, st.T, 3, NW), float("nan"), device=st.dev, dtype=torch.float16)
        for a, i in enumerate(I): x = z[int(self.S.sy[i])]; m = min(int(self.S.n[i]), len(x)); o[a, :m] = x[:m].half(); self.ri[i] = a
        return o

    def width(self, i, t): return (self.L[i, t, 2] - self.L[i, t, 1]).float().clamp(min=0.02) / 2.563                                          # sd of a normal with this 10-90 % range

    def hat(self, L):
        """weights [..,9,5] of the five classes of the local outlook (tenth with the lowest, 10-30, 30-60, 60-85, top 15 %), linear between the class medians x [5,9]"""
        x = self.x.T; v = torch.minimum(torch.maximum(L, x[:, 0]), x[:, -1])[..., None]; a, b = x[:, :-1], x[:, 1:]; u = ((v - a) / (b - a)).clamp(0, 1); o = torch.zeros(L.shape + (5,), device=L.device); o[..., 0] = 1; return torch.cat([o[..., :1] - u[..., :1], u[..., :-1] - u[..., 1:], u[..., -1:]], -1)

    def fit(self, years, f):
        """b per window; q and sigma per window and class (sigma also by season); e = (module - local - q (truth - local)) / (sqrt(q (1 - q)) sigma) gives the spectrum; width factors per class so that the 10-90 % range holds 80 %"""
        S = self.S; I = [i for i in torch.nonzero(S.real).flatten().tolist() if int(S.sy[i]) in years]; n = 8760 - 720; t = torch.arange(n, device=S.st.dev); dv = t.device; r, z, w, L = [], [], [], []
        for i in I: l = self.L[i, :n, 0].float(); L.append(l); r.append(self.Tw[i, :n].float() - l); z.append(self.R[self.ri[i], :n, 0].float() - l); w.append(self.width(i, t))
        r, z, w, L = [torch.stack(v) for v in (r, z, w, L)]; z = z.nan_to_num(); bl = ((r * z).sum((0, 1)) / (z ** 2).sum((0, 1))).clamp(0, 1); z = z * bl; Q = torch.tensor([0, .1, .3, .6, .85, 1], device=dv); fl = L.flatten(0, 1); K = torch.quantile(fl, Q, dim=0); self.x = torch.quantile(fl, (Q[1:] + Q[:-1]) / 2, dim=0); K[0] -= 1; K[-1] += 1
        m = torch.stack([(L > K[c]) & (L <= K[c + 1]) for c in range(5)]).float(); av = lambda v, k: (v * k).sum((0, 1)) / k.sum((0, 1)); se = torch.stack([self.sea(i)[:n] for i in I]); s4 = torch.stack([av((r / w) ** 2, (se == q)[..., None].float().expand_as(r)).sqrt() for q in range(4)]); s5 = torch.stack([av((r / (w * s4[se])) ** 2, m[c]).sqrt() for c in range(5)])
        q5 = torch.stack([1 - av((r - z) ** 2, m[c]) / av(r ** 2, m[c]) for c in range(5)]).clamp(0.02, 0.98); H = self.hat(L); q = (H * q5.T).sum(-1); sg = (H * s5.T).sum(-1) * s4[se] * w; e = (z - q * r) / ((q * (1 - q)).sqrt() * sg); Se = spectra(e.double().cpu(), 8760); v = Se.real.sum(0).diagonal(); Se = Se / (v[:, None] * v[None]).sqrt()
        o = dict(b=bl, x=self.x, q=q5, s=s4, sc=s5, k0=torch.ones(5, NW, device=dv), k1=torch.ones(5, NW, device=dv), kr=torch.ones(5, NW, device=dv), chol=torch.linalg.cholesky(Se + 1e-10 * torch.eye(NW)).to(torch.complex64), years=sorted(years)); self.take(o, 0)
        p = torch.tensor(I, device=dv).repeat_interleave(n); tt = t.repeat(len(I)); y = self.Tw[p, tt].float(); mk = m.flatten(1, 2) > 0
        for nm, l, real in (("k0", 0.0, False), ("k1", 0.5, False), ("kr", 0.5, True)):
            X = torch.cat([self.wind(a, b, torch.full((len(a),), l, device=dv), torch.zeros_like(a), torch.full((len(a),), real, device=dv)) for a, b in zip(p.split(20000), tt.split(20000))]); d = y - X[:, 0]; g = torch.where(d < 0, d / (X[:, 1] - X[:, 0]).clamp(max=-1e-3), d / (X[:, 2] - X[:, 0]).clamp(min=1e-3))
            for c in range(5):
                for j in range(NW): o[nm][c, j] = torch.quantile(g[mk[c, :, j], j], 0.8).clamp(0.3, 4)
        torch.save(o, f); g = lambda v: [[round(a, 2) for a in b] for b in v.tolist()]; print(f"fold {self.k}: real training years {sorted(int(S.sy[i]) for i in I)}\n   weight of the module against the local outlook {g(bl[None])[0]}\n   classes of the local outlook, lowest to highest (rows), windows (columns)\n   explained share q {g(q5)}\n   sigma factor {g(s5)}, by season {g(s4)}\n   width factor local {g(o['k0'])}\n   width factor drawn {g(o['k1'])}\n   width factor real {g(o['kr'])}\n   variance of e before scaling {g(v[None])[0]}", flush=True)

    def take(self, o, seed): self.q, self.s, self.b, self.x, self.sc, self.k0, self.k1, self.kr = [o[k].to(self.S.st.dev) for k in ("q", "s", "b", "x", "sc", "k0", "k1", "kr")]; self.E = self.noise(o["chol"].to(self.S.st.dev), seed)

    def noise(self, C, seed):
        """e [POOL,8760,9]: circular years with the fitted spectrum; a series takes number p modulo POOL, shifted by off (training: random)"""
        g = torch.Generator(device=C.device).manual_seed(seed); o = []
        for _ in range(POOL):
            u = torch.view_as_complex(torch.randn((len(C), NW, 2), generator=g, device=C.device, dtype=torch.float64 if C.dtype == torch.complex128 else torch.float32)).to(C.dtype) / 2; u[0] = u[0].real * 2; x = torch.fft.irfft((C @ u[..., None])[..., 0], n=8760, dim=0) * 8760; o.append(x.half())
        return torch.stack(o)

    def wind(self, p, t, lev, off, real):
        """p series, t hour, lev [B] quality level 0..1 (0 local only, 0.5 as the real module, 1 truth), off shift of the noise, real [B]: take the module's own outlook where it exists -> [B,3,9]"""
        L = self.L[p, t].float(); m, a, b, _ = L.unbind(1); H = self.hat(m); f = lambda T: (H * T.T).sum(-1); q0, lev = f(self.q), lev[:, None]; q = torch.where(lev < 0.5, 2 * lev * q0, q0 + (2 * lev - 1) * (1 - q0)); r = self.Tw[p, t].float() - m; sg = self.s[self.st_season(p, t)] * f(self.sc) * self.width(p, t); e = self.E[(p + off) % POOL, (t + off) % 8760].float()
        o = m + q * r + (q * (1 - q)).clamp(min=0).sqrt() * sg * e; u = (2 * lev).clamp(max=1); k = (1 - q).clamp(min=0).sqrt() * ((1 - u) * f(self.k0) + u * f(self.k1)); X = torch.stack([o, o - (m - a) * k, o + (b - m) * k], 1)
        R = self.R[self.ri[p], t].float(); c = m + self.b * (R[:, 0] - m); kr = f(self.kr); Z = torch.stack([c, c + (R[:, 1] - R[:, 0]) * kr, c + (R[:, 2] - R[:, 0]) * kr], 1); return torch.where(real[:, None, None] & ~torch.isnan(Z), Z.nan_to_num(), X).clamp(0, 1)

    def __call__(self, p, t, lev, off, real): return torch.cat([self.wind(p, t, lev, off, real).flatten(1), self.L[p, t, 3].float()], 1) * 3 - 1

    def st_season(self, p, t): return (self.S.st.month[self.S.r[p], t] + 1) % 12 // 3


@torch.no_grad()
def checks(X, years):
    """on the real training years: truth regressed on (outlook, local), drawn against real module; all hours and the calmest tenth; effect of the cut at 0 and 1"""
    S = X.S; I = torch.tensor([i for i in torch.nonzero(S.real).flatten().tolist() if int(S.sy[i]) in years], device=S.st.dev); t = torch.arange(0, 8760 - 720, 5, device=S.st.dev); p = I.repeat_interleave(len(t)); tt = t.repeat(len(I)); q = torch.full((len(p),), 0.5, device=p.device); no = torch.zeros(len(p), dtype=torch.bool, device=p.device); y = X.Tw[p, tt].float(); L = X.L[p, tt, 0].float(); un = lambda z: (z[:, :27].view(-1, 3, NW) + 1) / 3
    D, R = un(X(p, tt, q, torch.zeros_like(tt), no)), un(X(p, tt, q, torch.zeros_like(tt), ~no)); f = lambda v: [round(x, 3) for x in v.tolist()]
    def ex(o, m):
        out = []
        for j in range(NW):
            k = m[:, j]; a = torch.stack([torch.ones(int(k.sum()), device=o.device), o[k, j], L[k, j]], 1).double(); u = y[k, j].double(); c = torch.linalg.lstsq(a, u).solution; out.append((1 - ((u - a @ c) ** 2).mean() / u.var(), c[1], c[2]))
        return [torch.stack(x) for x in zip(*out)]
    al = torch.ones_like(y, dtype=torch.bool); calm = torch.stack([y[:, j] <= torch.quantile(y[:, j], 0.1) for j in range(NW)], 1); lowL = torch.stack([L[:, j] <= torch.quantile(L[:, j], 0.1) for j in range(NW)], 1)
    for nm, m in (("all hours", al), ("tenth with the lowest local outlook", lowL)):
        a, b = ex(D[:, 0], m), ex(R[:, 0], m); print(f"{nm}: explained drawn {f(a[0])}\n   real {f(b[0])}\n   slope of the truth on the outlook, drawn {f(a[1])}\n   real {f(b[1])}")
    print("truth in its calmest tenth: mean of the drawn outlook minus truth", f(((D[:, 0] - y) * calm).sum(0) / calm.sum(0)), "real module", f(((R[:, 0] - y) * calm).sum(0) / calm.sum(0)))
    for nm, o in (("drawn", D), ("real", R)): print(f"inside the 10-90 % range, {nm}", f(((y >= o[:, 1]) & (y <= o[:, 2])).float().mean(0)), "| in the tenth with the lowest local outlook", f((((y >= o[:, 1]) & (y <= o[:, 2])) * lowL).sum(0) / lowL.sum(0)))
    ac = lambda z, l: (lambda v: [round(((v[:, l:] * v[:, :-l]).mean((0, 1)) / (v ** 2).mean((0, 1)))[j].item(), 2) for j in (3, 5, 6, 8)])((z - L).view(len(I), len(t), NW))
    for l in (1, 5, 10, 34): print(f"correlation of (outlook - local) over {5 * l} h, windows 12-24 / 48-72 / 72-168 / 336-720: drawn {ac(D[:, 0], l)} real {ac(R[:, 0], l)}")


@torch.no_grad()
def month_outlook(st, R, caps, k, years):
    """expected mean power, MW, of the next 30 days [plant, series, day] from the outlook (real module on real years, drawn at its quality on siblings); only hours before the end of the year count"""
    X = Outlook(st, st.wid[R], k, years, seed=1); d = torch.arange(366, device=st.dev) * 24; t = (d - 1).clamp(min=0, max=8759); h = (8760 - d).clamp(min=0, max=720); e = torch.tensor(EDGE, device=st.dev); g = (torch.minimum(h[:, None], e[None, 1:]) - e[None, :-1]).clamp(min=0).float(); g = g / g.sum(1, keepdim=True).clamp(min=1); o = []
    for i in range(len(R)): p = torch.full_like(t, int(X.S.pos[st.wid[R[i]]])); z = (X(p, t, torch.full((len(t),), 0.5, device=t.device), torch.zeros_like(t), X.S.real[p]) + 1) / 3; w, s = (z[:, :NW] * g).sum(1), (z[:, 27:] * g).sum(1); o.append(caps[:, 0:1].float() * w + caps[:, 1:2].float() * s)
    return torch.stack(o, 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--fold", type=int, default=1); ap.add_argument("--module", action="store_true", help="write M's outlook of 2005-2020 once"); ap.add_argument("--export", action="store_true", help="outlook of the 14 real years as N4 gets it, cross-fitted by fold, for the rolling LP"); ap.add_argument("--local", action="store_true", help="only train the local networks"); a = ap.parse_args()
    if a.module:
        from .outlook import Data, T0
        from .outlook2 import Best
        D = Data(); M = Best(D); z = {}
        for y in range(2005, 2021):
            if y in (2014, 2015): continue
            t0 = int((np.datetime64(f"{y}-01-01T00") - T0) / np.timedelta64(1, "h")); n = min(int((np.datetime64(f"{y + 1}-01-01T00") - np.datetime64(f"{y}-01-01T00")) / np.timedelta64(1, "h")), D.N - t0); t = torch.arange(t0, t0 + n, device=D.dev); 
            with torch.autocast("cuda", dtype=torch.bfloat16): p, q = M(t)
            p, q = p.float(), q.float(); s = D.season(t).float(); z[y] = torch.stack([p * D.ysd + s, q[..., 0] * D.ysd + s, q[..., 2] * D.ysd + s], 1).clamp(0, 1).cpu(); print(y, flush=True)
        torch.save(z, OO / "M_table.pt"); print("module table", {y: len(v) for y, v in z.items()}); return
    from .store import Store
    from .common import ALL, series, train_years
    st = Store("cuda")
    if a.export:
        from .common import FOLD
        o = {}
        for k in FOLD:
            R = torch.cat([series(st, y)[:1] for y in FOLD[k]]); X = Outlook(st, st.wid[R], k, train_years(k)); one = lambda t: torch.ones_like(t, dtype=torch.bool)
            for i, y in enumerate(FOLD[k]): n = int(X.S.n[i]); assert int(X.S.sy[i]) == y and bool(X.S.real[i]); t = torch.arange(n, device=st.dev); p = torch.full_like(t, i); W = X.wind(p, t, torch.full((n,), 0.5, device=st.dev), torch.zeros_like(t), one(t)); o[y] = (W, X.L[p, t, 3].float(), X.Tw[p, t].float())
        f8 = lambda x: (x.clamp(0, 1) * 250).round().byte().cpu().numpy(); ys = sorted(o); T = max(len(o[y][0]) for y in ys); pad = lambda x: np.concatenate([x, np.full((T - len(x),) + x.shape[1:], 255, dtype=np.uint8)]); np.savez_compressed(OO / "outlook_14years.npz", wind_mean=np.stack([pad(f8(o[y][0][:, 0])) for y in ys]), sun_mean=np.stack([pad(f8(o[y][1])) for y in ys]), years=np.array(ys), edges=np.array(EDGE), hours=np.array([len(o[y][0]) for y in ys]))
        for y in ys: w, _, z = o[y]; print(y, "explained share of the wind windows", [round(1 - (((w[:-720, 0] - z[:-720]) ** 2).mean(0) / z[:-720].var(0))[j].item(), 2) for j in range(NW)])
        print("written", OO / "outlook_14years.npz", (OO / "outlook_14years.npz").stat().st_size); return
    ys = train_years(a.fold); W = torch.unique(torch.cat([st.wid[torch.cat([series(st, y) for y in ALL])], torch.nonzero(~st.w_val & torch.isin(st.source_year[st.w_run], torch.tensor(ys, device=st.dev))).flatten()])); 
    if a.local: Local(Series(st, W), a.fold, ys); return
    X = Outlook(st, W, a.fold, ys, fit=True); checks(X, ys); print("done, peak", round(torch.cuda.max_memory_allocated() / 1e9, 1), "GB")


if __name__ == "__main__":
    main()
