"""Width rules for a new issue of the batch 15 generators (28 Dec 12:05), 1981-2004 only, every year by the generator and the module that did not see it; widths fitted on two of the three groups of years, tested on the third. No exam year, no cost.
rules: var = spread equals error (as new2) | cov = 80 % of the truth inside 10-90 %, factor on the logit scale per lead and fifth of the mean | lin = the GMcf rules: shape moved to the mean, then distance from the hourly mean times a factor on the scale of cf, cut to 0..1 (hours 1-6 per hour and fifth, 7-12 and 13-24 per tenth of the day mean), 80 %
python scripts/fitcov.py b100 b066 b033 b000"""
import sys
import torch
from rl1.common import Plants_caps
from rl1.outlook import OUT as OO, Data
from rl1.outlook2 import Cells
from rl1.outlook3 import future
from rl1.p15 import NMIN
from rl1.p15gen import NB, NC, ND, lead, lgt, meanof, nets, pool, sample, shift
from rl1.s1 import pick17
from rl1.store import Store

BL = ((6, 12), (12, 24)); Q = lambda n: torch.linspace(0, 1, n + 1, device="cuda")[1:-1]
cls = lambda v, e: torch.bucketize(v.contiguous(), e.contiguous())


def cover(x, y):
    q = torch.quantile(x, torch.tensor([.1, .9], device=x.device), dim=1); return ((y >= q[0]) & (y <= q[1])).float()


def edges(m, n=NB): return torch.quantile(m, Q(n), dim=0).T.contiguous()


def fit_logit(z, y, m, rule):
    e = edges(m); c = torch.stack([cls(m[:, i], e[i]) for i in range(30)], 1); mu = z.mean(1, keepdim=True); lo, hi = torch.full((30, NB), .02, device=z.device), torch.full((30, NB), 6., device=z.device); one = torch.nn.functional.one_hot(c, NB).float(); n = one.sum(0); er = (((m - y) ** 2)[..., None] * one).sum(0) / n
    for _ in range(13):
        f = (lo + hi) / 2; w = f[torch.arange(30, device=z.device)[None], c]; v = shift(mu + (z - mu) * w[:, None], m)
        if rule == "var": up = (v.var(1)[..., None] * one).sum(0) / n < er
        else: up = (torch.cat([cover(v[:, :, i:i + 6], y[:, i:i + 6]) for i in range(0, 30, 6)], 1)[..., None] * one).sum(0) / n < .8
        lo, hi = torch.where(up, f, lo), torch.where(up, hi, f)
    l = f.log(); k = l.clone(); k[1:23] = (l[0:22] + 2 * l[1:23] + l[2:24]) / 4; return dict(edge=e, f=k.exp())


def use_logit(z, m, o): c = torch.stack([cls(m[:, i], o["edge"][i]) for i in range(30)], 1); mu = z.mean(1, keepdim=True); return shift(mu + (z - mu) * o["f"][torch.arange(30, device=z.device)[None], c][:, None], m)


def fit_lin(z, y, m):
    v = shift(z, m); o = dict(e5=edges(m[:, :6]), f5=torch.ones(6, NB, device=z.device), e10=torch.quantile(m[:, :24].mean(1), Q(10)), f10=torch.ones(10, 2, device=z.device), days=fit_logit(z, y, m, "cov"))
    def fac(x, t, hi):
        lo = .05; mu = x.mean(1, keepdim=True)
        for _ in range(13): g = (lo + hi) / 2; lo, hi = (g, hi) if cover((mu + (x - mu) * g).clamp(0, 1), t).mean() < .8 else (lo, g)
        return g
    for h in range(6):
        c = cls(m[:, h], o["e5"][h])
        for j in range(NB): o["f5"][h, j] = fac(v[c == j][:, :, h:h + 1], y[c == j][:, h:h + 1], 4.)
    c = cls(m[:, :24].mean(1), o["e10"])
    for j in range(10):
        for b, (p, q) in enumerate(BL): o["f10"][j, b] = fac(v[c == j][:, :, p:q], y[c == j][:, p:q], 6.)
    return o


def use_lin(z, m, o):
    v = shift(z, m); w = torch.ones(len(m), 24, device=m.device); c = cls(m[:, :24].mean(1), o["e10"])
    for h in range(6): w[:, h] = o["f5"][h][cls(m[:, h], o["e5"][h])]
    for b, (p, q) in enumerate(BL): w[:, p:q] = o["f10"][c, b][:, None]
    mu = v[..., :24].mean(1, keepdim=True); return torch.cat([(mu + (v[..., :24] - mu) * w[:, None]).clamp(0, 1), use_logit(z, m, o["days"])[..., 24:]], 2)


def gate(v, y, cw):
    """wind only, plant 0; 256 and the 17 of the 24-h deficit"""
    r = []; k, wt = pick17(v[..., :24] * cw, NMIN); s = v.gather(1, k[..., None].expand(-1, -1, 30))
    for x, w in ((v, torch.full((NC,), 1 / NC, device=v.device)), (s, wt)):
        for h in (1, 2, 3, 12, 24): a, b = x[..., :h].mean(2), y[:, :h].mean(1); m = (a * w).sum(1); r += [(b < a.amin(1)).float().mean() * 100, (b > a.amax(1)).float().mean() * 100, (((a - m[:, None]) ** 2 * w).sum(1).mean() / ((m - b) ** 2).mean()).sqrt()]
        r += [((x[..., 0] < .02) * w).sum(1).mean() * 100]
    a = v[..., :24].mean(2); b = y[:, :24].mean(1); so = a.sort(1).values; i = torch.arange(1, NC + 1, device=v.device); cr = (a - b[:, None]).abs().mean(1) - ((2 * i - NC - 1) * so).sum(1) / NC ** 2
    a1 = v[..., 0]; so1 = a1.sort(1).values; cr1 = (a1 - y[:, :1]).abs().mean(1) - ((2 * i - NC - 1) * so1).sum(1) / NC ** 2; return torch.stack(r + [cr1.mean() * 1000, cr.mean() * 1000, (v[..., :24].mean(1) - y[:, :24]).mean() * 1000, (y[:, 0] < .02).float().mean() * 100])


@torch.no_grad()
def main():
    D = Data(); S = Cells(D); N = nets(D, False); cw = float(Plants_caps(Store("cuda"))[0, 0]); torch.manual_seed(2); Z, Y, T = [], [], []
    for g in range(3): t = pool(D, g, True, 17); d, x = sample(D, S, [N[g]], t, NC); f = future(S, t, torch.zeros_like(t), 168); Z.append(lgt(lead(d, x))); Y.append(torch.cat([f[:, :24], f.view(-1, ND, 24).mean(2)[:, 1:]], 1)); T.append(t)
    print([len(t) for t in T], "hours per group", flush=True)
    for lev in sys.argv[1:]:
        M = torch.load(OO / (("" if lev == "b100" else lev + "_") + "Mean15.pt")); P_ = [(lambda q: torch.cat([q[:, :24], q[:, 25:31]], 1).clamp(.005, .995))(meanof(M, D, t)) for t in T]; R = {}
        for g in range(3):
            i = [h for h in range(3) if h != g]; z, y, m = [torch.cat([A[h] for h in i]) for A in (Z, Y, P_)]
            for rule in ("var", "cov", "lin"):
                o = fit_lin(z, y, m) if rule == "lin" else fit_logit(z, y, m, rule); v = (use_lin if rule == "lin" else use_logit)(Z[g], P_[g], o); R.setdefault(rule, []).append(gate(v, Y[g], cw)); del v
                if g == 0: print(lev, rule, "factors hour 1", [round(q, 2) for q in (o["f5"][0] if rule == "lin" else o["f"][0]).tolist()], "hour 3", [round(q, 2) for q in (o["f5"][2] if rule == "lin" else o["f"][2]).tolist()], flush=True)
            torch.cuda.empty_cache()
        print(f"\n{lev}, 1981-2004, each group of years by widths fitted on the other two\n      | 256: below all, % h 1 2 3 12 24 | above all, %          | spread/error h 1 2 3 12 24 | calm h1 || 17: below all, %        | above all, %          | spread/error             | calm | truth calm | CRPS x1000 h1, 24 h | mean error x1000")
        for rule, q in R.items(): q = torch.stack(q).mean(0).tolist(); f = lambda o, s, p: " ".join(f"{q[o + s + 3 * j]:{p}}" for j in range(5)); print(f"{rule:5s} | {f(0, 0, '4.1f')}        | {f(0, 1, '4.1f')} | {f(0, 2, '4.2f')}   | {q[15]:4.1f}  || {f(16, 0, '4.1f')} | {f(16, 1, '4.1f')} | {f(16, 2, '4.2f')} | {q[31]:4.1f} | {q[35]:4.1f} | {q[32]:.2f} {q[33]:.2f} | {q[34]:+.1f}", flush=True)


main()
