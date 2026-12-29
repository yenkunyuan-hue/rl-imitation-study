"""Batch 8, N1 / N2: long calms and long past, all from the training years of a fold and from the past.
Calm: trailing 24-h mean power (this plant) below 35 % of the plant's mean power over the TRAINING years (not of the year itself, which would look ahead).
Time runs in a circle inside a series as everywhere in this code (hour 0 follows the last hour of the same series)."""
import math

import torch

from . import params as P

DAYS, NEAR, LONG = 30, 168, 85


class Past:
    def __init__(self, st, W, caps, train_w, strict=False):
        """W: weather ids that are needed, caps [D,5], train_w: weather ids of the training years (climate)"""
        dev = st.dev; self.st, self.W, self.caps = st, W, caps.float(); self.pos = torch.full((st.W,), -1, device=dev); self.pos[W] = torch.arange(len(W), device=dev); r = st.w_run[W]; self.r, self.n = r, st.n[r]; self.T = st.T; i = torch.arange(2 * self.T, device=dev)[None] % self.n[:, None]
        X2 = [x[r[:, None], i].double() for x in (st.cf_wind, st.cf_pv)]
        if strict:                                                          # hours before 1 January: end of the previous source year (its real series) if that is a training year, else the training mean of the date
            H0 = 40 * 24; rt = st.w_run[train_w]; e = lambda q, m: st.n[q][:, None] - m + torch.arange(m, device=dev)[None]; clim = [x[rt[:, None], e(rt, H0)].double().mean(0) for x in (st.cf_wind, st.cf_pv)]; real = {int(st.source_year[q]): q for q in rt.tolist() if bool(st.is_real[q])}; self.prev = {}
            for a, q in enumerate(r.tolist()):
                y = int(st.source_year[q]); m = int(self.n[a]); z = real.get(y - 1); self.prev[y] = z is not None
                for x, c, o in zip((st.cf_wind, st.cf_pv), clim, X2): o[a, m - H0:m] = c if z is None else x[z, int(st.n[z]) - H0:int(st.n[z])].double()
        self.cw, self.cs = [torch.cat([torch.zeros(len(W), 1, device=dev, dtype=torch.float64), x.cumsum(1)], 1) for x in X2]                    # two rounds, first index = sum before hour 0
        t = torch.arange(self.T, device=dev)[None].expand(len(W), -1); a, b = self.day(torch.arange(len(W), device=dev)[:, None].expand_as(t), t, 0); rt = st.w_run[train_w]; m = (torch.arange(self.T, device=dev)[None] < st.n[rt][:, None]).double(); self.mean = [((x[rt] * m).sum() / m.sum()).item() for x in (st.cf_wind, st.cf_pv)]
        c = self.caps; lim = 0.35 * (self.mean[0] * c[:, 0] + self.mean[1] * c[:, 1]); low = torch.stack([(a * c[d, 0] + b * c[d, 1]) < lim[d] for d in range(len(c))], 1)                                                                   # [W,D,T]
        L = torch.zeros(low.shape, dtype=torch.int16, device=dev); run = torch.zeros(low.shape[:2], device=dev, dtype=torch.int16); w = torch.arange(len(W), device=dev)
        for k in range(2 * self.T):
            j = k % self.n; run = torch.where(low[w, :, j], run + 1, torch.zeros_like(run)).clamp(max=5000); L[w, :, j] = run
        if strict: L = torch.minimum(L, (torch.arange(self.T, device=dev) + 1).clamp(min=48).to(torch.int16)[None, None])
        self.L = L                                                          # hours the present calm has lasted, up to and with this hour

    def day(self, p, t, j):
        """mean cf wind, cf sun over the 24 hours that end j days before hour t (t included for j = 0)"""
        e = t + self.n[p] + 1 - 24 * j; return ((self.cw[p, e] - self.cw[p, e - 24]) / 24).float(), ((self.cs[p, e] - self.cs[p, e - 24]) / 24).float()

    def rich(self, M):
        """[W,D,T] start hours whose first M hours touch a calm of 85 h or longer or the 7 days before it"""
        dev = self.st.dev; w = torch.arange(len(self.W), device=dev); full = torch.zeros_like(self.L); nxt = torch.zeros(self.L.shape[:2], device=dev, dtype=torch.int16)
        for k in range(2 * self.T - 1, -1, -1):                              # final length of the calm an hour belongs to
            j = k % self.n; l = self.L[w, :, j]; nxt = torch.where(l > 0, torch.maximum(nxt, l), torch.zeros_like(l)); full[w, :, j] = nxt
        o = torch.zeros(self.L.shape, dtype=torch.bool, device=dev); g = full >= LONG; dist = torch.full(self.L.shape[:2], 30000, device=dev, dtype=torch.int16)
        for k in range(2 * self.T - 1, -1, -1):
            j = k % self.n; dist = torch.where(g[w, :, j], torch.zeros_like(dist), (dist + 1).clamp(max=30000)); o[w, :, j] = dist < M + NEAR
        return o


class Long(Past):
    """N2 inputs: 18 outlook numbers (10 / 50 / 90 % of mean wind and sun of the next 6 / 24 / 72 h, own network, cross-fitted), 30 daily means of wind and of sun, length of the calm"""
    DIM = 18 + 2 * DAYS + 2

    def __init__(self, st, W, caps, train_w, k, years, strict=False):
        super().__init__(st, W, caps, train_w, strict); from .qfut import Fut, inputs, quant
        f = P.ROOT / "out" / "batch6" / f"qfut_c{k}.pt"; assert f.exists(); net = Fut(st, years, name=f"c{k}"); self.Q = torch.zeros(len(W), self.T, 18, device=st.dev, dtype=torch.float16); sy = st.source_year[self.r].tolist()
        with torch.no_grad():
            for i, y in enumerate(sy):
                n = int(self.n[i]); x = inputs(st, self.r[i].expand(n), torch.arange(n, device=st.dev)); q = [quant(m(x)).flatten(1) for m in (net.nets if y not in net.fold else [net.nets[net.fold[y]]])]; self.Q[i, :n] = torch.stack(q).mean(0).half()

    def __call__(self, r, t, d):
        p = self.pos[self.st.wid[r]]; j = torch.arange(DAYS, device=r.device)[None]; a, b = self.day(p[:, None].expand(-1, DAYS), t[:, None].expand(-1, DAYS), j); l = self.L[p, d, t].float()
        return torch.cat([self.Q[p, t].float() * 3 - 0.8, a * 3 - 1, b * 6 - 1, torch.stack([torch.log1p(l) / 3, l / 100], 1)], 1)


def checks(st, X, G=None):
    """calm length against a direct count on random hours; outlook and daily means against direct sums"""
    g = torch.Generator(device=st.dev).manual_seed(1); bad = 0
    for _ in range(200):
        i = int(torch.randint(len(X.W), (1,), generator=g, device=st.dev)); d = int(torch.randint(len(X.caps), (1,), generator=g, device=st.dev)); t = int(torch.randint(int(X.n[i]), (1,), generator=g, device=st.dev)); r = X.r[i][None]; w, s = st.wx(r, torch.tensor([t], device=st.dev), torch.arange(-1500, 1, device=st.dev)); p = (w * X.caps[d, 0] + s * X.caps[d, 1])[0].double(); q = p.unfold(0, 24, 1).mean(1); lim = 0.35 * (X.mean[0] * X.caps[d, 0] + X.mean[1] * X.caps[d, 1]); c = 0
        for v in q.flip(0).tolist():
            if v < lim: c += 1
            else: break
        bad += abs(c - int(X.L[i, d, t])) > 0
    print("calm lengths that differ from a direct count:", bad, "of 200", flush=True)
