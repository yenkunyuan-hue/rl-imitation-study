"""Batch 12, N7: N5 + the 24 numbers of head A (rl1/need.py): need and room of the plant itself for the next 24 / 48 / 72 h, quantiles .5 .8 .9 .95, as shares of the tank. 109 + 24 = 133 inputs.
Real years get the head's numbers (trained on 1984-2000), synthetic years drawn ones. Per plant and number, in five classes of the local value (own past only, cross-fitted by source year), on the scale of the square root:
  number = local + a + b (truth - local) + s e,   a, b, s fitted on the real training years of the fold; e has the joint spectrum of all 24 numbers and of N5's 52 wind numbers, so both parts of a drawn outlook fit together.
  quality level 0 = local, 1/2 = the real head, 1 = truth, as in N5.
Windows at or before calms of 48 h or more (3 days before to the lowest point) are drawn three times as often, weight 1/3 (used in rl1/vnet.py).
usage: python -m rl1.n7 --fold k      (needs out/outlook/need_table.pt; writes n7_{k}.pt and prints the checks)"""
import argparse
import time

import torch
import torch.nn as nn

from . import params as P
from .n4 import FO, POOL, spectra
from .n5 import NT, OO, Outlook as O5
from .need import HZ, NO, TAU, Tank, pin

TIMES = 3.0


class LocalNeed:
    """24 numbers from the own past of the site and the plant sizes; six networks, each source year predicted by the one that did not see it; one factor per number from the predictions of unseen years"""
    def __init__(self, S, K, k, L5, steps=4000):
        self.S, self.K, self.fo = S, K, L5.fo; dev = S.st.dev; mk = lambda: nn.Sequential(nn.Linear(209, 512), nn.GELU(), nn.Dropout(0.2), nn.Linear(512, 512), nn.GELU(), nn.Dropout(0.2), nn.Linear(512, NO)); self.nets = [mk().to(dev) for _ in range(FO)]; f = OO / f"local7_c{k}.pt"
        if f.exists():
            o = torch.load(f, map_location=dev); self.sd, self.f = o["sd"], o["f"]; [n.load_state_dict(s) for n, s in zip(self.nets, o["nets"])]
        else:
            tic = time.time(); nd = len(K.c); w = torch.nonzero(self.fo >= 0).flatten(); g = torch.Generator(device=dev).manual_seed(0); ri = lambda n: torch.randint(n, (30000,), generator=g, device=dev); p = w[ri(len(w))]; t = (torch.rand(30000, generator=g, device=dev) * S.n[p]).long(); d = ri(nd); y = self.truth(p, t, d); self.sd = y.std(0).clamp(min=1e-3); self.f = torch.ones(3, 2, len(TAU), device=dev)
            for i, n in enumerate(self.nets):
                torch.manual_seed(i); g_ = torch.Generator(device=dev).manual_seed(i); w_ = torch.nonzero((self.fo >= 0) & (self.fo != i)).flatten(); opt = torch.optim.AdamW(n.parameters(), lr=1e-3, weight_decay=0.05); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.05)
                for _ in range(steps): p_ = w_[torch.randint(len(w_), (2048,), generator=g_, device=dev)]; t_ = (torch.rand(2048, generator=g_, device=dev) * S.n[p_]).long(); d_ = torch.randint(nd, (2048,), generator=g_, device=dev); l = pin(self.head(n(torch.cat([S.past(p_, t_), K.z[d_]], 1))), self.truth(p_, t_, d_) / self.sd).mean(); opt.zero_grad(); l.backward(); opt.step(); sch.step()
            [n.eval() for n in self.nets]; q = self(p, t, d); c = torch.linspace(0.5, 1.8, 131, device=dev); self.f = c[torch.stack([pin(q * v, y).mean(0) for v in c]).argmin(0)]; torch.save(dict(nets=[n.state_dict() for n in self.nets], sd=self.sd, f=self.f), f); print(f"local need and room, {FO} networks, {time.time() - tic:.0f} s, factors {self.f.flatten().round(decimals=2).tolist()}", flush=True)
        [n.eval() for n in self.nets]

    def head(self, z): o = z.view(-1, 3, 2, len(TAU)); return torch.cat([o[..., :1], o[..., :1] + nn.functional.softplus(o[..., 1:]).cumsum(-1)], -1)

    def truth(self, p, t, d): """[B,3,2] shares of the tank, the series as a circle like the environment"""; S = self.S; r = S.r[p]; i = (t[:, None] + torch.arange(1, 73, device=t.device)[None]) % S.n[p][:, None]; return self.K(d, S.st.cf_wind[r[:, None], i].float(), S.st.cf_pv[r[:, None], i].float())

    @torch.no_grad()
    def __call__(self, p, t, d):
        x = torch.cat([self.S.past(p, t), self.K.z[d]], 1); f = self.fo[p]; z = torch.stack([self.head(n(x)) for n in self.nets]); w = torch.where(f[None] < 0, torch.full_like(z[:, :, 0, 0, 0], 1 / FO), (torch.arange(FO, device=t.device)[:, None] == f[None]).float()); return ((z * w[..., None, None, None]).sum(0) * self.sd[..., None]).clamp(min=0) * self.f


class Outlook(O5):
    def __init__(self, st, W, k, years, fit=False, seed=0):
        from .common import Plants_caps
        super().__init__(st, W, k, years, seed=seed); dev = st.dev; self.K = Tank(Plants_caps(st)); self.N = LocalNeed(self.S, self.K, k, self.L); z = torch.load(OO / "need_table.pt", map_location="cpu"); I = torch.nonzero(self.S.real).flatten().tolist(); self.R7 = torch.full((len(I) + 1, st.T, len(self.K.c), NO), float("nan"), device=dev, dtype=torch.float16)
        for i in I: x = z[int(self.S.sy[i])]; m = min(int(self.S.n[i]), len(x)); self.R7[self.ri[i], :m] = x[:m].to(dev)
        f = OO / f"n7_{k}.pt"
        if fit: self.fit7(years, f)
        self.take7(torch.load(f, map_location=dev), seed); torch.cuda.empty_cache()

    def take7(self, o, seed):
        for k in ("x7", "a7", "b7", "s7"): setattr(self, k, o[k].to(self.S.st.dev))
        C = o["chol"].to(self.S.st.dev); g = torch.Generator(device=C.device).manual_seed(seed); a, b = [], []
        for _ in range(POOL): u = torch.view_as_complex(torch.randn((len(C), NT + NO, 2), generator=g, device=C.device)) / 2; u[0] = u[0].real * 2; e = (torch.fft.irfft((C @ u[..., None])[..., 0], n=8760, dim=0) * 8760).half(); a.append(e[:, :NT]); b.append(e[:, NT:])
        self.E, self.E7 = torch.stack(a), torch.stack(b)

    def hat7(self, l, d):
        """l [B,24] local on the root scale -> weights [B,24,5]; the class goes by the .8 quantile of the same horizon and kind"""
        v = l.view(-1, 6, len(TAU))[:, :, 1].repeat_interleave(len(TAU), 1); x = self.x7[d]; v = torch.minimum(torch.maximum(v, x[..., 0]), x[..., -1])[..., None]; a, b = x[..., :-1], x[..., 1:]; u = ((v - a) / (b - a)).clamp(0, 1); one = torch.ones_like(v); return torch.cat([one - u[..., :1], u[..., :-1] - u[..., 1:], u[..., -1:]], -1)

    def fit7(self, years, f):
        S = self.S; dv = S.st.dev; I = [i for i in torch.nonzero(S.real).flatten().tolist() if int(S.sy[i]) in years]; n = 8760 - 171; t = torch.arange(n, device=dv); nd = len(self.K.c); Q = torch.tensor([0, .1, .3, .6, .85, 1], device=dv); rt = lambda v: v.clamp(min=0).sqrt(); st_ = {q: [] for q in ("x7", "a7", "b7", "s7")}; tot = 0
        e5 = []                                               # N5's own noise on the same hours, by its own formula
        for i in I: p = torch.full_like(t, i); m, _, w = self.L(p, t); m = m[:, :NT]; r = self.L.truth(p, t)[:, :NT] - m; z = (self.R[self.ri[i], :n, :NT].float() - m).nan_to_num() * self.b; H = self.hat(m); g = lambda T: (H * T.T).sum(-1); q = g(self.q); e5.append(((z - q * r) / ((q * (1 - q)).sqrt() * self.s[self.st_season(p, t)] * g(self.sc) * w)).clamp(-8, 8))
        e5 = torch.stack(e5)
        for d in range(nd):
            l, y, m = [], [], []
            for i in I: p = torch.full_like(t, i); dd = torch.full_like(t, d); l.append(rt(self.N(p, t, dd).flatten(1))); y.append(rt(self.N.truth(p, t, dd)).flatten(1).repeat_interleave(len(TAU), 1)); m.append(rt(self.R7[self.ri[i], :n, d].float()))
            l, y, m = torch.stack(l), torch.stack(y), torch.stack(m); m = torch.where(torch.isnan(m), l, m); c8 = l.view(len(I), n, 6, len(TAU))[..., 1].repeat_interleave(len(TAU), 2); fl = c8.flatten(0, 1); K = torch.quantile(fl, Q, dim=0); x = torch.quantile(fl, (Q[1:] + Q[:-1]) / 2, dim=0) + torch.arange(5, device=dv)[:, None] * 1e-4; k = (c8[..., None] > K[1:-1].T.contiguous()).sum(-1); r, z = y - l, m - l; A = []
            for c in range(5): w = (k == c).float(); N_ = w.sum((0, 1)).clamp(min=1); av = lambda v: (v * w).sum((0, 1)) / N_; r0, z0 = av(r), av(z); b = (av((r - r0) * (z - z0)) / av((r - r0) ** 2).clamp(min=1e-9)).clamp(0, 1); a = z0 - b * r0; A.append(torch.stack([a, b, av((z - a - b * r) ** 2).sqrt().clamp(min=1e-3)]))
            A = torch.stack(A, -1); st_["x7"].append(x.T.contiguous()); [st_[q].append(A[j]) for j, q in enumerate(("a7", "b7", "s7"))]; o = torch.stack([A[j][None, None].expand(len(I), n, -1, -1).gather(3, k[..., None])[..., 0] for j in range(3)]); e = ((z - o[0] - o[1] * r) / o[2]).clamp(-8, 8); tot = tot + spectra(torch.cat([e5, e], 2).double(), 8760).cpu() / nd
        v = tot.real.sum(0).diagonal(); tot = tot / (v[:, None] * v[None]).sqrt(); o = {q: torch.stack(v_) for q, v_ in st_.items()}; o["chol"] = torch.linalg.cholesky(tot + 1e-8 * torch.eye(NT + NO)).to(torch.complex64); torch.save(o, f); z = lambda v_: [round(q, 2) for q in v_.mean(0).view(6, len(TAU), 5)[:, 1].mean(0).tolist()]; print(f"fold {self.k}: b by class of the local value, low to high need, mean over plants and numbers at quantile .8: {z(o['b7'])}, noise {z(o['s7'])}", flush=True)

    def need(self, p, t, lev, off, real, d):
        """[B,24] shares of the tank"""
        rt = lambda v: v.clamp(min=0).sqrt(); l = rt(self.N(p, t, d).flatten(1)); y = rt(self.N.truth(p, t, d)).flatten(1).repeat_interleave(len(TAU), 1); H = self.hat7(l, d); g = lambda T: (H * T[d]).sum(-1); u = (2 * lev[:, None]).clamp(max=1); v = (2 * lev[:, None] - 1).clamp(min=0); e = self.E7[(p + off) % POOL, (t + off) % 8760].float(); o = l + u * (g(self.a7) + g(self.b7) * (y - l)) + u.sqrt() * g(self.s7) * e; o = ((1 - v) * o + v * y).clamp(min=0) ** 2
        R = self.R7[self.ri[p], t, d].float(); return torch.where((real & ~torch.isnan(R).any(1))[:, None], R.nan_to_num(), o).view(-1, 6, len(TAU)).sort(-1).values.flatten(1)

    def __call__(self, p, t, lev, off, real, d): return torch.cat([super().__call__(p, t, lev, off, real), self.need(p, t, lev, off, real, d).clamp(max=2).sqrt() * 2 - 0.5], 1)


@torch.no_grad()
def rich(st, W, K, M, least=48, before=72):
    """[W, plants, T] start hours whose first M hours touch a calm of `least` hours or more (rl1/whyE.py: from the highest cumulated surplus over the need at minimum load to the lowest point) or the `before` hours ahead of it"""
    from .whyE import NEED
    r = st.w_run[W]; T, dv = st.T, st.dev; out = torch.zeros(len(W), len(K.c), T, dtype=torch.bool, device=dv)
    for d in range(len(K.c)):
        e = st.cf_wind[r].double() * K.caps[d, 0] + st.cf_pv[r].double() * K.caps[d, 1] - NEED; c = e.cumsum(1); n = st.n[r]; s0 = torch.zeros(len(r), dtype=torch.long, device=dv); ref = c[:, 0].clone(); lo = ref.clone(); at = s0.clone(); D = torch.zeros(len(r), T + 1, device=dv); ix = torch.arange(len(r), device=dv)
        for t in range(1, T + 1):
            x = c[:, t] if t < T else torch.full_like(ref, 1e18); x = torch.where(t < n, x, torch.full_like(x, 1e18)); up = x >= ref; hit = (up & (at - s0 >= least)).float(); D[ix, (s0 - before - M).clamp(min=0)] += hit; D[ix, at + 1] -= hit; low = ~up & (x < lo); lo = torch.where(up, x, torch.where(low, x, lo)); at = torch.where(up | low, torch.full_like(at, t).clamp(max=T - 1), at); s0 = torch.where(up, torch.full_like(s0, t), s0); ref = torch.where(up, x, ref)
        out[:, d] = D[:, :T].cumsum(1) > 0
    return out


@torch.no_grad()
def checks(X, years):
    from .common import PL
    S = X.S; dv = S.st.dev; I = torch.tensor([i for i in torch.nonzero(S.real).flatten().tolist() if int(S.sy[i]) in years], device=dv); t = torch.arange(0, 8760 - 171, 5, device=dv); pl = torch.tensor(PL, device=dv); p = I.repeat_interleave(len(t)).repeat(len(PL)); tt = t.repeat(len(I) * len(PL)); d = pl.repeat_interleave(len(I) * len(t)); h = torch.full((len(p),), 0.5, device=dv); no = torch.zeros(len(p), dtype=torch.bool, device=dv); f = lambda *q: torch.cat([X.need(*[v[i] for v in q]) for i in torch.arange(len(p), device=dv).split(16384)]).view(-1, 3, 2, len(TAU)); o0 = torch.zeros_like(tt); D, R, L = f(p, tt, h, o0, no, d), f(p, tt, h, o0, ~no, d), f(p, tt, h * 0, o0, no, d); y = torch.cat([X.N.truth(p[i], tt[i], d[i]) for i in torch.arange(len(p), device=dv).split(16384)]); s = lambda v: " ".join(f"{q:.2f}" for q in v.tolist()); bad = []
    for nm, m in (("all hours", torch.ones_like(y[:, 0, 0], dtype=torch.bool)), ("tenth with the highest local need, 72 h", L[:, 2, 0, 1] >= L[:, 2, 0, 1].quantile(0.9))):
        for q, w in enumerate(("need", "room")):
            for i, hz in enumerate(HZ):
                b = pin(L[m][:, i, q], y[m][:, i, q]).mean(0); a = {n: (1 - pin(v[m][:, i, q], y[m][:, i, q]).mean(0) / b, (y[m][:, i, q, None] <= v[m][:, i, q] + 1e-6).float().mean(0)) for n, v in (("drawn", D), ("real", R))}; print(f"{nm}, {w} {hz} h: loss of the local value removed, drawn {s(a['drawn'][0])} real {s(a['real'][0])} | truth below, drawn {s(a['drawn'][1])} real {s(a['real'][1])} | mean at .8, drawn {D[m][:, i, q, 1].mean():.3f} real {R[m][:, i, q, 1].mean():.3f} truth {y[m][:, i, q].mean():.3f}"); j = (a["drawn"][0] - a["real"][0]).abs().max().item(); j > 0.15 and bad.append((nm, w, hz, round(j, 2)))
    w5 = lambda real: torch.cat([X.wind(p[i], tt[i], h[i], o0[i], real[i])[0][:, 24:27] for i in torch.arange(len(p), device=dv).split(16384)]); co = lambda a, b: torch.corrcoef(torch.stack([a, b]))[0, 1].item(); l5 = torch.cat([X.L(p[i], tt[i])[0][:, 24:27] for i in torch.arange(len(p), device=dv).split(16384)]); print("correlation of (need 72 h at .8 minus local) with (mean wind of day 1 / 2 / 3 minus local):", {n: [round(co(v[:, 2, 0, 1] - L[:, 2, 0, 1], (w5(k_) - l5)[:, j]), 2) for j in range(3)] for n, v, k_ in (("drawn", D, no), ("real", R, ~no))}); print("differences of the removed loss, drawn against real, above .15:", bad or "none")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--fold", type=int, required=True); a = ap.parse_args()
    from .store import Store
    from .common import ALL, series, train_years
    st = Store("cuda"); ys = train_years(a.fold); wid = torch.nonzero(~st.w_val & torch.isin(st.source_year[st.w_run], torch.tensor(ys, device=st.dev))).flatten(); W = torch.unique(torch.cat([st.wid[torch.cat([series(st, y) for y in ALL])], wid])); X = Outlook(st, W, a.fold, ys, fit=True); checks(X, ys); tic = time.time(); q = rich(st, wid, X.K, 144); print(f"start hours that touch a calm of 48 h or more: {q.float().mean():.3f}, by plant 0 3 9 15 24 {[round(q[:, i].float().mean().item(), 3) for i in (0, 3, 9, 15, 24)]}, {time.time() - tic:.0f} s; peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
