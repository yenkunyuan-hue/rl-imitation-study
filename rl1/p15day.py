"""Days 4-7 of the wind courses drawn day after day: in new2 the seven day means come out of one shared noise and days 3-7 hang together too closely. Hours 1-72 of new2 stay as they are; day d = 4..7 is drawn from the days before it in the same course, the finished mean of the module and its own noise. The head learns the spread itself: no width factor and no shift afterwards.
Cross-fitted as p15gen: head g learns on 1981-2004 without (year - 1981) % 3 == g, on courses and means that did not see the year either, and is checked on and used for that third; 2005-2020: the head of each course's own generator.
usage: python -m rl1.p15day train [--steps 3000] | check | write     -> out/p15/day47_g{g}.pt, out/p15d/wind_{year}.pt"""
import argparse, math, time, torch
import torch.nn as nn
from . import params as P
from .p15gen import MEAN, NC, ND, NEW, OLD, PO, STEP, fit_mean
from .outlook3 import es
R = P.ROOT / "out"; NEWPO = PO if PO.name.startswith("p15w") else R / "p15d"          # clean family: days 4-7 are written into the same files
Z = 8; lgt = lambda x: torch.logit(x.clamp(0.004, 0.996)); sq = lambda l: (1.04 * torch.sigmoid(l) - 0.02).clamp(0, 1)


class Head(nn.Module):
    def __init__(self, D=64): super().__init__(); self.a = nn.Linear(7 + 2 + 7 + 4 + Z, D); self.b = nn.ModuleList([nn.Linear(D, D) for _ in range(2)]); self.o = nn.Linear(D, 2); self.n = nn.ModuleList([nn.LayerNorm(D) for _ in range(2)]); nn.init.zeros_(self.o.weight); nn.init.zeros_(self.o.bias); self.s = nn.Parameter(torch.tensor(0.0))

    def forward(self, m, s, d, z):
        """m [N,31] module's mean, s [N,2] season, d [N,n,3] days 1-3 of the course, z [N,n,4,Z] noise -> days 4-7 [N,n,4]"""
        N, n = d.shape[:2]; ex = lambda v: v[:, None].expand(-1, n, -1); lm = lgt(m); p = torch.cat([lgt(d) - ex(lm[:, 24:27]), torch.zeros(N, n, 4, device=d.device)], 2); out = []          # deviation of every day before from the module's mean
        for j in range(4):
            e = torch.zeros(N, n, 4, device=d.device); e[..., j] = 1; x = torch.nn.functional.gelu(self.a(torch.cat([ex(lm[:, 24:]) / 2 + .5, ex(s), p, e, z[:, :, j]], 2)))
            for l, k in zip(self.b, self.n): x = x + torch.nn.functional.gelu(l(k(x)))
            o = self.o(x); l = ex(lm[:, 27:])[..., j] + o[..., 0] + torch.exp(self.s + o[..., 1]) * z[:, :, j, 0]; v = sq(l); out.append(v); p = p.clone(); p[..., 3 + j] = (l - ex(lm[:, 27:])[..., j]).clamp(-6, 6)
        return torch.stack(out, 2)


def pathscore(x, y):
    """x [N,n,7], y [N,7]: days 3-7 together, their running means, the mean of days 4-7, the changes from day to day and the sums of neighbours (the link)"""
    k = torch.arange(1, 6, device=y.device); c = lambda v: v[..., 2:].cumsum(-1) / k; df = lambda v: v[..., 3:] - v[..., 2:-1]; ad = lambda v: (v[..., 3:] + v[..., 2:-1]) / 2; w = lambda f: sum(es(f(x)[..., i:i + 1], f(y)[..., i:i + 1]) for i in range(4)) / 4; return es(x[..., 3:], y[..., 3:]) + es(c(x), c(y)) + es(x[..., 3:].mean(-1, keepdim=True), y[..., 3:].mean(-1, keepdim=True)) + w(lambda v: v[..., 3:]) + w(df) + w(ad)


def load(years, dv):
    """-> days 1-3 [T,256,3], mean [T,31], truth [T,7], season [T,2], old days 4-7, year; every 3 hours"""
    M = torch.load(MEAN); A = []
    for y in years: o = torch.load(PO / f"wind_{y}.pt"); T = torch.arange(0, 8760, STEP); cf = o["cf"]; f = cf[(T[:, None] + 1 + torch.arange(168)[None]).clamp(max=len(cf) - 1)].view(len(T), 7, 24).mean(2); ph = T * (2 * math.pi / 8766); A.append((o["hour"].view(len(T), NC, 3, 24).float().mean(3) / 255, M[y][T].float().clamp(0.005, 0.995), f.float(), torch.stack([ph.sin(), ph.cos()], 1), o["day"][:, :, 3:].float() / 255, torch.full((len(T),), y)))
    return [torch.cat(v).to(dv) for v in zip(*A)]


def train(a):
    dv = "cuda"; d3, m, y, s, old, yr = load(OLD, dv); g_ = (yr - 1981) % 3; ok = torch.arange(len(y), device=dv) % 2920 < 2860
    for g in range(3):
        torch.manual_seed(g); net = Head().to(dv); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=.1); I = torch.nonzero((g_ != g) & ok).flatten(); C = torch.nonzero((g_ == g) & ok).flatten()[::23]; tic = time.time()
        for u in range(a.steps + 1):
            if u % 500 == 0:
                with torch.no_grad(): x = torch.cat([torch.cat([d3[i], net(m[i], s[i], d3[i], torch.randn(len(i), NC, 4, Z, device=dv))], 2) for i in C.split(256)]); print(f"head {g}: {u} updates, checking years: score {torch.stack([pathscore(x[j, :32], y[C][j]) for j in torch.arange(len(C), device=dv).split(256)]).mean():.4f} (new2 {pathscore(torch.cat([d3[C], old[C]], 2)[:, :32], y[C]):.4f}); link courses / truth " + links(x, y[C]) + f" | {time.time() - tic:.0f} s", flush=True)
            if u == a.steps: break
            for q in opt.param_groups: q["lr"] = 1e-3 * min(1, u / 100) * (.02 + .98 * .5 * (1 + math.cos(math.pi * u / a.steps)))
            i = I[torch.randint(len(I), (512,), device=dv)]; c = torch.randint(NC, (24,), device=dv); d = d3[i][:, c]; x = torch.cat([d, net(m[i], s[i], d, torch.randn(len(i), 24, 4, Z, device=dv))], 2); l = pathscore(x, y[i]); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
        torch.save({k: v.cpu() for k, v in net.state_dict().items()}, PO / f"day47_g{g}.pt")


def links(x, y):
    mu = x.mean(1); R_ = x - mu[:, None]; z = y - mu; c = lambda a, b: (a * b).mean() / ((a * a).mean() * (b * b).mean()).sqrt(); return ", ".join(f"{a + 1}-{b + 1} {c(R_[:, :, a], R_[:, :, b]):.2f}/{c(z[:, a], z[:, b]):.2f}" for a, b in ((2, 3), (3, 4), (4, 5), (5, 6), (1, 3), (2, 4), (3, 5)))


def heads(dv):
    H = []
    for g in range(3): n = Head().to(dv).eval(); n.load_state_dict(torch.load(PO / f"day47_g{g}.pt", map_location=dv)); H.append(n.requires_grad_(False))
    return H


def noise(dv): return torch.randn(3, NC, 4, Z, device=dv, generator=torch.Generator(device=dv).manual_seed(47))          # the same all the year, as the generators' own


@torch.no_grad()
def draw(H, yr, m, s, d3, z):
    """1981-2004: the head that did not see the year; 2005-2020: courses 0-85, 86-170, 171-255 are of generators 0, 1, 2"""
    e = lambda g, i: H[g](m, s, d3[:, i], z[g][i][None].expand(len(m), -1, -1, -1)); return e((yr - 1981) % 3, slice(None)) if yr < 2005 else torch.cat([e(g, i) for g, i in enumerate((slice(0, 86), slice(86, 171), slice(171, 256)))], 1)


@torch.no_grad()
def check(a):
    dv = "cuda"; H = heads(dv); z = noise(dv)
    for nm, Y in (("1981-2004, every year by the head that did not see it", OLD), ("2005-2020 (only reported)", NEW)):
        X, O, Q = [], [], []
        for yr in Y: d3, m, y, s, old, _ = [v[:2860] for v in load([yr], dv)]; X.append(torch.cat([d3, draw(H, yr, m, s, d3, z)], 2)); O.append(torch.cat([d3, old], 2)); Q.append(y)
        X, O, y = torch.cat(X)[::3], torch.cat(O)[::3], torch.cat(Q)[::3]; print(f"\n{nm}, {len(y)} issues; wind only")
        for n, x in (("new head", X), ("new2", O)):
            f = lambda v: " ".join(f"{q:.3f}" for q in v.tolist()); mu = x.mean(1); mc = y.mean(0); print(f" {n}: score {torch.stack([pathscore(x[i, :32], y[i]) for i in torch.arange(len(y), device=dv).split(256)]).mean():.4f} | link courses / truth {links(x, y)}\n   days 4-7: mean of courses {f(mu[:, 3:].mean(0))}, truth {f(mc[3:])} | error of the mean {f(((mu - y)[:, 3:] ** 2).mean(0).sqrt())}, spread {f(x[..., 3:].var(1).mean(0).sqrt())}")
            for q, w in (("day 4", lambda v: v[..., 3]), ("day 7", lambda v: v[..., 6]), ("days 4-7", lambda v: v[..., 3:].mean(-1)), ("days 2-7", lambda v: v[..., 1:].mean(-1))): c = w(x); t = w(y); lo, hi = torch.quantile(c, torch.tensor([.1, .9], device=dv), dim=1); T = c.mean(1).argsort().chunk(10); print(f"   {q}: below 10 % {(t < lo).float().mean():.3f}, above 90 % {(t > hi).float().mean():.3f} | by tenths of the forecast, below / above " + " ".join(f"{(t[i] < lo[i]).float().mean():.2f}/{(t[i] > hi[i]).float().mean():.2f}" for i in T))
            for th in (.1, .15, .25): a_, b_ = x[..., 2] < th, y[:, 2] < th; print(f"   day 3 below {th}: days 4-7 all below too, courses {((x[..., 3:] < th).all(2) & a_).float().sum() / a_.sum():.3f}, truth {((y[:, 3:] < th).all(1) & b_).float().sum() / b_.sum():.3f} | any four days in a row, courses {(torch.stack([(x[..., i:i + 4] < th).all(2) for i in range(4)]).any(0)).float().mean():.4f}, truth {(torch.stack([(y[:, i:i + 4] < th).all(1) for i in range(4)]).any(0)).float().mean():.4f}")


@torch.no_grad()
def write(a):
    dv = "cuda"; NEWPO.mkdir(exist_ok=True); H = heads(dv); z = noise(dv)
    for yr in OLD + NEW: d3, m, y, s, _, _ = load([yr], dv); o = torch.load(PO / f"wind_{yr}.pt"); n = torch.cat([draw(H, yr, m[i], s[i], d3[i], z) for i in torch.arange(len(m), device=dv).split(512)]); o["day"] = torch.cat([o["day"][:, :, :3], (n * 255).round().byte().cpu()], 2); torch.save(o, NEWPO / f"wind_{yr}.pt")
    print("written", len(OLD + NEW))


if __name__ == "__main__": ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--steps", type=int, default=3000); a = ap.parse_args(); dict(train=train, check=check, write=write)[a.cmd](a)
