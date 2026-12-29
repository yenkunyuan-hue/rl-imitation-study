"""Batch 22, first step: lines of 18 days. Hours 1-72 = one course of the head w3 issued at t; then the head is called again every 72 h with the line's own last hours as its past, raw draws appended, nothing changed afterwards.
After hour 72 no maps are left that the head knows how to read (it learned ages 0-2 h only), so every later call is made at the own-site level (b = 0). The own-site forecast on a line: ridge as rl1/p15deg.py, but on speed and power only, because a line has no wind direction; cross-fitted in the same three groups.
usage: python -m rl1.core.lines check [--b 1] | write --b 1 --fold 2 --n 2400   -> out/core/lines_{b}_{k}.pt"""
import argparse, math, time
import torch
from .. import params as P
from .. import path72 as M
from ..outlook import curve
from ..outlook3 import future
from ..path72c import Head3, Set3
from ..p15gen import HC, NEW, OLD, pool, start

O = P.ROOT / "out" / "core"; SEG = 6; HL = 72 * SEG


class Lines:
    def __init__(self, name="w3"):
        Set3.plain = False; M.Head = Head3; self.D = D = M.Data(); D.X = None; torch.cuda.empty_cache(); self.S = M.Cells(D); self.T = Set3(D, self.S); self.dv = D.dev; self.H = M.heads(name, self.dv); self.z = M.fixed(self.dv); self.v = self.T.v; self.fit()

    def hist(self, t): i = t[:, None] + torch.arange(-719, 1, device=self.dv); return self.v[i].float(), self.D.cf[i].float()

    def X(self, v, c, cal):
        """v, c [N,720] past, newest last"""
        d = c.view(len(c), 30, 24).mean(2).flip(1) * 3 - 1; k = cal.float(); r = c.flip(1)[:, :12]; return torch.cat([torch.ones(len(v), 1, device=self.dv), c[:, -48:] * 3 - 1, v[:, -48:] / 6 - 1, d, k, r ** 2, r[:, :1] ** 3, (r[:, :4, None] * k[:, None]).flatten(1), r.mean(1, keepdim=True) * k], 1).double()

    def fit(self):
        D = self.D; A = []; Y = lambda t: (lambda f: torch.cat([f[:, :24], f.view(-1, 7, 24).mean(2)], 1).double())(future(self.S, t, torch.zeros_like(t), 168)); er = []
        for g in range(3):
            a = [0, 0, 0]; t = pool(D, g, True); t = t[t >= 744]
            for q in t.split(8192): x, y = self.X(*self.hist(q), D.cal[q]), Y(q); a = [a[0] + x.T @ x, a[1] + x.T @ y, a[2] + len(q)]
            A.append(a)
        def solve(gs): G, b, n = [sum(A[g][j] for g in gs) for j in range(3)]; return torch.linalg.solve(G + 3e-3 * n * torch.diag((G.diag() / n).clamp(min=1e-6)), b)
        self.w = [solve([h for h in range(3) if h != g]) for g in range(3)] + [solve([0, 1, 2])]
        for g in range(3): t = pool(D, g, True)[744::97]; e = (self.own(*self.hist(t), D.cal[t], g) - Y(t).float()); e0 = self.T.M[t, 1] - Y(t).float(); er.append(torch.stack([e.pow(2).mean(0).sqrt(), e0.pow(2).nanmean(0).sqrt()]))
        e = torch.stack(er).mean(0)[:, [0, 2, 5, 11, 23, 24, 25, 27, 30]]; print("own-site forecast, error at hours 1 3 6 12 24 | days 1 2 4 7: speed only", [round(v, 3) for v in e[0].tolist()], "with wind direction (present)", [round(v, 3) for v in e[1].tolist()], flush=True)

    def own(self, v, c, cal, g): return (self.X(v, c, cal) @ self.w[3 if g is None else g]).float().clamp(0, 1)

    @torch.no_grad()
    def first(self, t, b, g, n=256):
        q = self.T.inp(t, torch.full((len(t),), float(b), device=self.dv)); f = lambda h, i: self.H[h](*q, [v[:, i].expand((len(t),) + v[:, i].shape[1:]) for v in self.z[h]])
        return f(g, slice(0, n)) if g is not None else torch.cat([f(h, i) for h, i in enumerate((slice(0, 86), slice(86, 171), slice(171, 256)))], 1)

    @torch.no_grad()
    def go(self, t, b, g, gen, n=256, seg=SEG):
        """t [N] hours of the data, g: head of the years (None from 2005) -> power [N,n,72 seg]; the first 72 h are the course as issued"""
        N = len(t); v = self.first(t, b, g, n).float(); n = v.shape[1]; hv, hc = self.hist(t); ex = lambda x: x[:, None].expand((N, n) + x.shape[1:]).flatten(0, 1); hv, hc = ex(hv), ex(hc); out = [curve(v)]; hs = torch.full((N * n,), g if g is not None else 0, device=self.dv)
        if g is None: k = torch.arange(n, device=self.dv); hs = ex0 = ((k >= 86).long() + (k >= 171).long())[None].expand(N, -1).flatten()
        x = v.flatten(0, 1)
        for s in range(1, seg):
            hv, hc = torch.cat([hv[:, 72:], x], 1), torch.cat([hc[:, 72:], curve(x)], 1); tt = ex(t) + 72 * s; tt = torch.where(tt >= self.D.N, tt - 8766, tt); cal = self.D.cal[tt]; x = torch.empty(N * n, HC, device=self.dv)
            for h in hs.unique().tolist():
                for i in torch.nonzero(hs == h).flatten().split(6144): o = self.own(hv[i], hc[i], cal[i], g); c = torch.cat([cal[i], M.inv(o) / 6 - 1, torch.zeros(len(i), 3, device=self.dv)], 1); p = torch.stack([hv[i, -6:] / 6 - 1, hc[i, -6:] * 2 - 1], 2); x[i] = self.H[h](o, torch.zeros(len(i), device=self.dv), p, c, M.noise(len(i), 1, self.dv, gen))[:, 0].float()
            out.append(curve(x).view(N, n, HC))
        return torch.cat(out, 2)


def calm(c, k=24):
    """running 24-h mean below .10: hours in a row, longest within the line; c [..,L]"""
    s = torch.nn.functional.pad(c.double().cumsum(-1), (1, 0)); q = ((s[..., k:] - s[..., :-k]) / k < .1); L = torch.zeros(q.shape[:-1], device=c.device); best = L.clone()
    for h in range(q.shape[-1]): L = (L + 1) * q[..., h]; best = torch.maximum(best, L)
    return best + (best > 0) * (k - 1)


@torch.no_grad()
def check(a):
    G = Lines(); D = G.D; gen = torch.Generator(device=G.dv).manual_seed(22); R = {b: [] for b in (1., 0.)}; Y = []; B = []; tic = time.time()
    for g in range(3):
        t = pool(D, g, True); t = t[(t >= 744) & (t < D.N - HL - 24) & ~torch.isnan(G.T.M[t]).any(2).any(1)][::a.step]; i = t[:, None] + 1 + torch.arange(HL, device=G.dv); Y.append(D.cf[i].float()); B.append(D.cf[t[:, None] + torch.arange(-23, 1, device=G.dv)].float())
        for b in R: R[b].append(torch.cat([G.go(q, b, g, gen, 32) for q in t.split(256)]).half())
    Y, B = torch.cat(Y), torch.cat(B); print(f"{len(Y)} starts, 32 lines each, {time.time() - tic:.0f} s, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True); now = B.mean(1) < .1; days = lambda c: c.unflatten(-1, (-1, 24)).mean(-1)
    def show(nm, c, one):
        d = days(c.float()); lo = d < .1; run = lo.long().cumprod(-1).sum(-1); last = lambda w, k: (w >= k).float().mean().item() * 100; pick = run[now]; lg = calm(c.float()); f = lambda v: " ".join(f"{q:5.1f}" for q in v)
        s = (P.SP_MEOH * P.M_MIN + .052 * P.GAMMA * P.M_MIN); return f"{nm:8s} calm now, lasts another 1 2 4 8 days, %: {f([last(pick, k) for k in (1, 2, 4, 8)])} | longest calm of the 18 days over 1.5 2 3 4 6 8 days, %: {f([(lg >= 24 * k).float().mean().item() * 100 for k in (1.5, 2, 3, 4, 6, 8)])} | mean by 3 days: {f((c.float().unflatten(-1, (SEG, 72)).mean(-1).flatten(0, -2).mean(0) * 100).tolist())} | days under .1 by 3 days, %: {f((lo.float().unflatten(-1, (SEG, 3)).mean(-1).flatten(0, -2).mean(0) * 100).tolist())} | sd of 6-day means {c.float().unflatten(-1, (3, 144)).mean(-1).std().item():.3f}, hour to hour {(c[..., 1:].float() - c[..., :-1].float()).std().item():.4f}"
    print(show("truth", Y, 1)); [print(show(f"b = {b:.0f}", torch.cat(R[b]), 0), flush=True) for b in R]; print("starts in a calm:", int(now.sum()))


@torch.no_grad()
def write(a):
    """n starts of the fold's training years (withheld ones apart), severe hours not favoured here; all 256 lines of every start"""
    from ..common import FOLD, train_years
    from ..p15 import HELD15
    G = Lines(); D = G.D; O.mkdir(exist_ok=True); ys = [y for y in list(OLD) + train_years(a.fold) if y not in HELD15[a.fold]]; assert not set(ys) & set(FOLD[a.fold]) and max(ys) < 2021; r = torch.Generator().manual_seed(100 + a.fold); yi = torch.tensor(ys)[torch.randint(len(ys), (a.n,), generator=r)]; h = torch.randint(48, 8760 - 1, (a.n,), generator=r); t = torch.tensor([start(y) for y in yi.tolist()]) + h; ok = (t >= 747) & (t < D.N - 200); yi, h, t = yi[ok], h[ok], t[ok].to(G.dv); gen = torch.Generator(device=G.dv).manual_seed(int(200 + a.fold + 10 * a.b)); out = torch.empty(len(t), 256, HL, dtype=torch.uint8); gr = torch.where(yi < 2005, (yi - 1981) % 3, torch.full_like(yi, 3)); tic = time.time()
    for g in gr.unique().tolist():
        for i in torch.nonzero(gr == g).flatten().split(32): out[i] = (G.go(t[i.to(G.dv)], a.b, None if g == 3 else g, gen) * 255).round().byte().cpu()
    torch.save(dict(x=out, year=yi, hour=h), O / f"lines_{int(a.b * 100):03d}_{a.fold}.pt"); print(f"{len(t)} starts x 256 lines, years {min(ys)}-{max(ys)}, {time.time() - tic:.0f} s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--b", type=float, default=1.); ap.add_argument("--fold", type=int, default=2); ap.add_argument("--n", type=int, default=2400); ap.add_argument("--step", type=int, default=37); a = ap.parse_args(); dict(check=check, write=write)[a.cmd](a)
