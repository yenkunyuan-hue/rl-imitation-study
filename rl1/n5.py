"""Batch 10, N5: E with the two-level outlook of rl1/outlook3.py (52 wind numbers: 24 hours, days 1-7 mean / calm share / strong share / calm across the end; 13 ranges; sun of the 24 hours and 7 days
from the local network) = 109 inputs. Same recipe as rl1/n4.py: real years get the module, mixed with the local outlook (b per number); synthetic years a drawn one,
  outlook = local + q r + sqrt(q (1 - q)) sigma e,  r = truth - local;  q and sigma per number and class of the local outlook, sigma also by season, ranges set so that they hold 80 %.
Nothing is stored per hour except the real module: local outlook and truth are computed when asked for.
usage: python -m rl1.n5 --local --fold k | --module | --fold k [--export]"""
import argparse
import math
import time

import numpy as np
import torch
import torch.nn as nn

from . import params as P
from .n4 import FO, POOL, Outlook as O4, Series, spectra
from .outlook import OUT as OO
from .outlook3 import HQ, ND, NQ, NT, QI, SHOW, targets

NS = 24 + ND; DIM = NT + 2 * NQ + NS
_h = torch.arange(1, 25).float(); _i = torch.bucketize(_h, torch.tensor(HQ).float()).clamp(1, len(HQ) - 1); _a, _b = torch.tensor(HQ).float()[_i - 1], torch.tensor(HQ).float()[_i]; _w = ((_h - _a) / (_b - _a)).clamp(0, 1)


def net(): return nn.Sequential(nn.Linear(204, 768), nn.GELU(), nn.Dropout(0.2), nn.Linear(768, 768), nn.GELU(), nn.Dropout(0.2), nn.Linear(768, NT + 2 * NQ + NS))


class Local5:
    def __init__(self, S, k, years, steps=6000):
        self.S = S; dev = S.st.dev; self.fold = {y: i % FO for i, y in enumerate(sorted(years))}; self.nets = [net().to(dev) for _ in range(FO)]; self.fo = torch.tensor([self.fold.get(int(y), -1) for y in S.sy], device=dev); f = OO / f"local5_c{k}.pt"
        if f.exists():
            o = torch.load(f, map_location=dev); self.mu, self.sd = o["mu"], o["sd"]
            for n, s in zip(self.nets, o["nets"]): n.load_state_dict(s)
        else:
            tic = time.time(); g = torch.Generator(device=dev).manual_seed(0); w = torch.nonzero(self.fo >= 0).flatten(); p = w[torch.randint(len(w), (20000,), generator=g, device=dev)]; y = self.truth(p, (torch.rand(20000, generator=g, device=dev) * S.n[p]).long()); self.mu, self.sd = y.mean(0), y.std(0).clamp(min=0.02); lam = torch.tensor([0.1, 0.9], device=dev)
            for i, n in enumerate(self.nets):
                torch.manual_seed(i); g = torch.Generator(device=dev).manual_seed(i); w = torch.nonzero((self.fo >= 0) & (self.fo != i)).flatten(); opt = torch.optim.AdamW(n.parameters(), lr=1e-3, weight_decay=0.05); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.05)
                for _ in range(steps): p = w[torch.randint(len(w), (2048,), generator=g, device=dev)]; t = (torch.rand(2048, generator=g, device=dev) * S.n[p]).long(); y = (self.truth(p, t) - self.mu) / self.sd; m, q = self.split(n(S.past(p, t))); e = y[:, QI, None] - q; l = ((m - y) ** 2).mean() + torch.maximum(lam * e, (lam - 1) * e).mean(); opt.zero_grad(); l.backward(); opt.step(); sch.step()
            torch.save(dict(nets=[n.state_dict() for n in self.nets], mu=self.mu, sd=self.sd), f); print(f"local two-level outlook, {FO} networks, {time.time() - tic:.0f} s", flush=True)
        for n in self.nets: n.eval()
        self.kx = None; self.cf = OO / f"local5_c{k}_curve.pt"; o = torch.load(self.cf, map_location=dev) if self.cf.exists() else None; self.kx, self.ky = o if o else (None, None); self.calibrate() if o is None else None      # the curve of the training run (its own series), so that scoring uses the same one

    @torch.no_grad()
    def calibrate(self, n=200000):
        """the far numbers of the single networks scatter too much against the truth: one curve per number, truth on outlook, over the training years, each hour predicted by the network that did not see its year"""
        g = torch.Generator(device=self.mu.device).manual_seed(7); w = torch.nonzero(self.fo >= 0).flatten(); p = w[torch.randint(len(w), (n,), generator=g, device=w.device)]; t = (torch.rand(n, generator=g, device=w.device) * self.S.n[p]).long(); m, y = [], []
        for a, b in zip(p.split(16384), t.split(16384)): m.append(self(a, b)[0]); y.append(self.truth(a, b))
        m, y = torch.cat(m), torch.cat(y); o = m.sort(0).indices.split(n // 12); kx = torch.stack([m.gather(0, v).mean(0) for v in o[:12]]); ky = torch.stack([y.gather(0, v).mean(0) for v in o[:12]]).cummax(0).values      # 12 equal groups of the outlook: mean outlook -> mean truth, never falling
        self.kx = (kx + torch.arange(12, device=kx.device)[:, None] * 1e-5).T.contiguous(); self.ky = ky.T.contiguous(); b = (self.ky[:, -1] - self.ky[:, 0]) / (self.kx[:, -1] - self.kx[:, 0])
        print("curve of the truth on the local outlook, rise over the whole range", {k: round(b[i].item(), 2) for k, i in SHOW.items()}, "sun days", [round(v, 2) for v in b[-ND:].tolist()], flush=True)

    def line(self, m):
        """[B,83] through the 12 points, flat steps outside"""
        x = m.T.contiguous(); i = torch.searchsorted(self.kx, x).clamp(1, 11); a, b, c, d = self.kx.gather(1, i - 1), self.kx.gather(1, i), self.ky.gather(1, i - 1), self.ky.gather(1, i); return (c + ((x - a) / (b - a)).clamp(-0.5, 1.5) * (d - c)).T

    def split(self, z): m = torch.cat([z[:, :NT], z[:, NT + 2 * NQ:]], 1); s = nn.functional.softplus(z[:, NT:NT + 2 * NQ]).view(-1, NQ, 2); c = m[:, QI].detach(); return m, torch.stack([c - s[..., 0], c + s[..., 1]], -1)

    def seq(self, p, t, x, n): S = self.S; r = S.r[p]; return x[r[:, None], (t[:, None] + torch.arange(1, n + 1, device=t.device)[None]) % S.n[p][:, None]].float()

    def truth(self, p, t): """[B,52 + 31]"""; st = self.S.st; s = self.seq(p, t, st.cf_pv, 24 * ND); return torch.cat([targets(self.seq(p, t, st.cf_wind, 24 * ND + 3)), s[:, :24], s.view(-1, ND, 24).mean(2)], 1)

    @torch.no_grad()
    def __call__(self, p, t):
        """mean [B,83], ranges [B,13,2], width as a sd [B,52] (1 for the counts)"""
        x = self.S.past(p, t); f = self.fo[p]; z = torch.stack([n(x) for n in self.nets]); w = torch.where(f[None] < 0, torch.full_like(z[:, :, 0], 1 / FO), (torch.arange(FO, device=t.device)[:, None] == f[None]).float()); m, q = [], []
        for i in range(FO): a, b = self.split(z[i]); m.append(a); q.append(b)
        m = (torch.stack(m) * w[..., None]).sum(0) * self.sd + self.mu; q = (torch.stack(q) * w[..., None, None]).sum(0) * self.sd[QI][:, None] + self.mu[QI][:, None]; m = m.clamp(0, 1); v = m if self.kx is None else self.line(m); q = q + (v - m)[:, QI][..., None]; m = v.clamp(0, 1); q = q.clamp(0, 1); d = (q[..., 1] - q[..., 0]).clamp(min=0.02) / 2.563; i, v = _i.to(t.device), _w.to(t.device); return m, q, torch.cat([d[:, i - 1] * (1 - v) + d[:, i] * v, d[:, len(HQ):], torch.ones(len(p), 3 * ND, device=t.device)], 1)


class Outlook:
    hat = O4.hat; st_season = O4.st_season

    def __init__(self, st, W, k, years, fit=False, seed=0):
        dev = st.dev; self.S = S = Series(st, W); self.k = k; self.L = Local5(S, k, years); f = OO / f"n5_{k}.pt"; z = torch.load(OO / "Two_table.pt", map_location=dev); I = torch.nonzero(S.real).flatten().tolist(); self.ri = torch.full((len(W),), len(I), device=dev); self.R = torch.full((len(I) + 1, st.T, NT + 2 * NQ), float("nan"), device=dev, dtype=torch.float16)
        for a, i in enumerate(I): x = z[int(S.sy[i])]; m = min(int(S.n[i]), len(x)); self.R[a, :m] = x[:m].half(); self.ri[i] = a
        if fit: self.fit(years, f)
        self.take(torch.load(f, map_location=dev), seed); torch.cuda.empty_cache()

    def take(self, o, seed):
        for k in ("b", "x", "q", "s", "sc", "k0", "k1", "kr"): setattr(self, k, o[k].to(self.S.st.dev))
        C = o["chol"].to(self.S.st.dev); g = torch.Generator(device=C.device).manual_seed(seed); e = []
        for _ in range(POOL): u = torch.view_as_complex(torch.randn((len(C), NT, 2), generator=g, device=C.device)) / 2; u[0] = u[0].real * 2; e.append((torch.fft.irfft((C @ u[..., None])[..., 0], n=8760, dim=0) * 8760).half())
        self.E = torch.stack(e)

    def fit(self, years, f):
        S = self.S; dv = S.st.dev; I = [i for i in torch.nonzero(S.real).flatten().tolist() if int(S.sy[i]) in years]; n = 8760 - 171; t = torch.arange(n, device=dv); r, z, w, L = [], [], [], []
        for i in I: p = torch.full_like(t, i); m, _, d = self.L(p, t); m = m[:, :NT]; L.append(m); r.append(self.L.truth(p, t)[:, :NT] - m); z.append(self.R[self.ri[i], :n, :NT].float() - m); w.append(d)
        r, z, w, L = [torch.stack(v) for v in (r, z, w, L)]; z = z.nan_to_num(); bl = ((r * z).sum((0, 1)) / (z ** 2).sum((0, 1))).clamp(0, 1); z = z * bl; Q = torch.tensor([0, .1, .3, .6, .85, 1], device=dv); fl = L.flatten(0, 1); K = torch.quantile(fl, Q, dim=0); self.x = torch.quantile(fl, (Q[1:] + Q[:-1]) / 2, dim=0) + torch.arange(5, device=dv)[:, None] * 1e-5; K[0] -= 1; K[-1] += 1
        mk = torch.stack([(L > K[c]) & (L <= K[c + 1]) for c in range(5)]); av = lambda v, k: (v * k).sum((0, 1)) / k.sum((0, 1)).clamp(min=1); se = torch.stack([self.st_season(torch.full_like(t, i), t) for i in I]); s4 = torch.stack([av((r / w) ** 2, (se == q)[..., None].float().expand_as(r)).sqrt() for q in range(4)]).clamp(min=1e-3); s5 = torch.stack([av((r / (w * s4[se])) ** 2, mk[c].float()).sqrt() for c in range(5)]).clamp(min=0.05)
        q5 = torch.stack([1 - av((r - z) ** 2, mk[c].float()) / av(r ** 2, mk[c].float()).clamp(min=1e-9) for c in range(5)]).clamp(0.02, 0.98); H = self.hat(L); q = (H * q5.T).sum(-1); sg = (H * s5.T).sum(-1) * s4[se] * w; e = (z - q * r) / ((q * (1 - q)).sqrt() * sg); e = e.clamp(-8, 8); Se = spectra(e.double().cpu(), 8760); v = Se.real.sum(0).diagonal(); Se = Se / (v[:, None] * v[None]).sqrt(); one = lambda: torch.ones(5, NQ, device=dv)
        o = dict(b=bl, x=self.x, q=q5, s=s4, sc=s5, k0=one(), k1=one(), kr=one(), chol=torch.linalg.cholesky(Se + 1e-9 * torch.eye(NT)).to(torch.complex64), years=sorted(years)); self.take(o, 0); p = torch.tensor(I, device=dv).repeat_interleave(n); tt = t.repeat(len(I)); y = (r + L).flatten(0, 1)[:, QI]; mq = mk.flatten(1, 2)[:, :, QI]
        for nm, l, real in (("k0", 0.0, False), ("k1", 0.5, False), ("kr", 0.5, True)):
            X = [self.wind(a, b, torch.full((len(a),), l, device=dv), torch.zeros_like(a), torch.full((len(a),), real, device=dv)) for a, b in zip(p.split(16384), tt.split(16384))]; c = torch.cat([v[0][:, QI] for v in X]); R = torch.cat([v[1] for v in X]); d = y - c; g = torch.where(d < 0, d / (R[..., 0] - c).clamp(max=-1e-3), d / (R[..., 1] - c).clamp(min=1e-3))
            for a in range(5):
                for j in range(NQ): o[nm][a, j] = torch.quantile(g[mq[a, :, j], j], 0.8).clamp(0.3, 4)
        torch.save(o, f); g = lambda v: {n: round(v[i].item(), 2) for n, i in SHOW.items()}; print(f"fold {self.k}: real training years {sorted(int(S.sy[i]) for i in I)}\n   weight of the module {g(bl)}\n   explained share q, class with the lowest local outlook {g(q5[0])}\n   middle class {g(q5[2])}\n   sd of e before scaling {g(v.sqrt())}", flush=True)

    def wind(self, p, t, lev, off, real, L=None):
        """-> mean [B,52], ranges [B,13,2]; lev 0 local only, 0.5 quality of the real module, 1 truth"""
        m, rg, w = L if L is not None else self.L(p, t); m = m[:, :NT]; H = self.hat(m); f = lambda T: (H * T.T).sum(-1); Hq = H[:, QI]; fq = lambda T: (Hq * T.T).sum(-1); q0, l = f(self.q), lev[:, None]; q = torch.where(l < 0.5, 2 * l * q0, q0 + (2 * l - 1) * (1 - q0)); r = self.L.truth(p, t)[:, :NT] - m; sg = self.s[self.st_season(p, t)] * f(self.sc) * w; e = self.E[(p + off) % POOL, (t + off) % 8760].float()
        o = m + q * r + (q * (1 - q)).clamp(min=0).sqrt() * sg * e; u = (2 * l).clamp(max=1); k = (1 - q[:, QI]).clamp(min=0).sqrt() * ((1 - u) * fq(self.k0) + u * fq(self.k1)); c = o[:, QI]; mq = m[:, QI]; X = torch.stack([c + (rg[..., 0] - mq) * k, c + (rg[..., 1] - mq) * k], -1)
        R = self.R[self.ri[p], t].float(); M, G = R[:, :NT], R[:, NT:].view(-1, NQ, 2); a = m + self.b * (M - m); kr = fq(self.kr); Z = torch.stack([a[:, QI] + (G[..., 0] - M[:, QI]) * kr, a[:, QI] + (G[..., 1] - M[:, QI]) * kr], -1); use = real & ~torch.isnan(R).any(1); return torch.where(use[:, None], a.nan_to_num(), o).clamp(0, 1), torch.where(use[:, None, None], Z.nan_to_num(), X).clamp(0, 1)

    def __call__(self, p, t, lev, off, real): L = self.L(p, t); m, g = self.wind(p, t, lev, off, real, L); return torch.cat([m, g.flatten(1), L[0][:, NT:]], 1) * 3 - 1


@torch.no_grad()
def checks(X, years):
    S = X.S; I = torch.tensor([i for i in torch.nonzero(S.real).flatten().tolist() if int(S.sy[i]) in years], device=S.st.dev); t = torch.arange(0, 8760 - 171, 5, device=S.st.dev); p = I.repeat_interleave(len(t)); tt = t.repeat(len(I)); h = torch.full((len(p),), 0.5, device=p.device); no = torch.zeros(len(p), dtype=torch.bool, device=p.device); y = X.L.truth(p, tt)[:, :NT]; L = X.L(p, tt)[0][:, :NT]; o0 = torch.zeros_like(tt); D, R = X.wind(p, tt, h, o0, no), X.wind(p, tt, h, o0, ~no)
    low = L <= torch.quantile(L, 0.1, dim=0); al = torch.ones_like(low); g = lambda v: " ".join(f"{n}:{v[i].item():.2f}" for n, i in SHOW.items()); av = lambda v, m: (v * m).sum(0) / m.sum(0)
    for nm, m in (("all hours", al), ("tenth with the lowest local outlook", low)):
        for n, o in (("drawn", D[0]), ("real", R[0])): c = av(o, m); my = av(y, m); sl = av((o - c) * (y - my), m) / av((o - c) ** 2, m).clamp(min=1e-9); print(f"{nm}, {n}: explained {g(1 - av((y - o) ** 2, m) / av((y - L) ** 2, m).clamp(min=1e-9))} (of truth minus local)\n      slope {g(sl)}\n      mean minus truth {g(c - my)}")
        yq = y[:, QI]; mq = m[:, QI]; print("   inside 10-90 %:", " | ".join(f"{n} {' '.join(f'{v:.2f}' for v in av(((yq >= o[1][..., 0]) & (yq <= o[1][..., 1])).float(), mq).tolist())}" for n, o in (("drawn", D), ("real", R))))
    for l in (1, 5, 10): ac = lambda o: (lambda v: g((v[:, l:] * v[:, :-l]).mean((0, 1)) / (v ** 2).mean((0, 1)).clamp(min=1e-9)))((o - L).view(len(I), len(t), NT)); print(f"correlation of (outlook - local) over {5 * l} h: drawn {ac(D[0])}\n      real {ac(R[0])}")


@torch.no_grad()
def gate(X, years):
    """limits written down on 27 Dec 16:10, before any fit of the finished module was seen (the dry run of fold 1 with the unfinished one was). Pass -> file n5_{k}.ok, fail -> n5_{k}.fail with the reasons"""
    S = X.S; dv = S.st.dev; I = torch.tensor([i for i in torch.nonzero(S.real).flatten().tolist() if int(S.sy[i]) in years], device=dv); t = torch.arange(0, 8760 - 171, 5, device=dv); p = I.repeat_interleave(len(t)); tt = t.repeat(len(I)); h = torch.full((len(p),), 0.5, device=dv); no = torch.zeros(len(p), dtype=torch.bool, device=dv); y = X.L.truth(p, tt)[:, :NT]; L = X.L(p, tt)[0][:, :NT]; o0 = torch.zeros_like(tt)
    O = dict(drawn=X.wind(p, tt, h, o0, no), real=X.wind(p, tt, h, o0, ~no)); low = (L <= torch.quantile(L, 0.1, dim=0)).float(); al = torch.ones_like(low); av = lambda v, m: (v * m).sum(0) / m.sum(0); near = list(range(2, 24)) + [24, 25, 26]; bad = []; nm = {i: n for n, i in SHOW.items()}; ex = {}
    def lim(what, v, lo, hi, idx):
        w = [(nm.get(j, f"h{j + 1}"), round(v[j].item(), 3)) for j in idx if not lo <= v[j].item() <= hi]
        if w: bad.append(f"{what} outside {lo} .. {hi}: {w}")
    for n, (m, q) in O.items():
        assert torch.isfinite(m).all() and torch.isfinite(q).all(); c, my = av(m, al), av(y, al); lim(f"{n}, mean minus truth, all hours", c - my, -0.03, 0.03, range(NT)); lim(f"{n}, mean minus truth, lowest tenth", av(m, low) - av(y, low), -0.05, 0.05, near); lim(f"{n}, slope", av((m - c) * (y - my), al) / av((m - c) ** 2, al).clamp(min=1e-9), 0.8, 1.25, near)
        yq = y[:, QI]; f = ((yq >= q[..., 0]) & (yq <= q[..., 1])).float(); full = torch.full((NT,), 0.8, device=dv)
        for w_, m_, a, b in (("all hours", al, 0.74, 0.86), ("lowest tenth", low, 0.70, 0.90)): v = full.clone(); v[QI] = av(f, m_[:, QI]); lim(f"{n}, share inside 10-90 %, {w_}", v, a, b, QI)
        ex[n] = 1 - av((y - m) ** 2, al) / av((y - L) ** 2, al).clamp(min=1e-9)
    lim("explained share, drawn minus real", ex["drawn"] - ex["real"], -0.08, 0.08, near); [(OO / f"n5_{X.k}.{e}").unlink(missing_ok=True) for e in ("ok", "fail")]; (OO / f"n5_{X.k}.{'fail' if bad else 'ok'}").write_text("\n".join(bad) + "\n"); print(f"GATE fold {X.k}: {'FAILED, ' + '; '.join(bad) if bad else 'passed'}", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--fold", type=int, default=1); ap.add_argument("--module", action="store_true"); ap.add_argument("--local", action="store_true"); a = ap.parse_args()
    if a.module:
        from .outlook import Data, T0
        from .outlook2 import Cells
        from .outlook3 import TwoModule
        D = Data(); M = TwoModule(D, Cells(D)); z = {}
        for y in range(2005, 2021):
            if y in (2014, 2015): continue
            h = lambda q: int((np.datetime64(f"{q}-01-01T00") - T0) / np.timedelta64(1, "h")); t = torch.arange(h(y), min(h(y + 1), D.N), device=D.dev); m, q = M(t); z[y] = torch.cat([m, q.flatten(1)], 1).cpu(); print(y, flush=True)
        torch.save(z, OO / "Two_table.pt"); print("two-level table", {y: len(v) for y, v in z.items()}); return
    from .store import Store
    from .common import ALL, series, train_years
    st = Store("cuda"); ys = train_years(a.fold); W = torch.unique(torch.cat([st.wid[torch.cat([series(st, y) for y in ALL])], torch.nonzero(~st.w_val & torch.isin(st.source_year[st.w_run], torch.tensor(ys, device=st.dev))).flatten()]))
    if a.local: Local5(Series(st, W), a.fold, ys); return
    X = Outlook(st, W, a.fold, ys, fit=True); checks(X, ys); gate(X, ys); print("done, peak", round(torch.cuda.max_memory_allocated() / 1e9, 1), "GB")


if __name__ == "__main__":
    main()
