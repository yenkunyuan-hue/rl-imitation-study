"""Courses issued EVERY hour. Until now a course was issued every 3 h and used up to 2 h later on old wind.
Known at start hour t: own wind up to t (own-site ridge forecast of hour t, last 6 h), the module's output of its last 3-hourly run (hour t - age, age = t % 3 = 0 1 2 h). The output is only read at the right lead: hours 1..24-age of the issue are its hours age+1..24, the last ones its day 2; day means are weighted by the hours they share. Nothing newer than t enters.
--plain: the present head w2 (own + b (module - own), as rl1/path72b.py), only started at the other hours. Without: head w3, which also gets the own-site forecast at every level and the age, trained on starts at every hour; losses, steps and cross-fit as w2.
usage: python -m rl1.path72c train --name w3 --g G | gate --name w3 [--plain] --levels 1,0.66,0.33,0 | write --name w3 [--plain] --b 1 --to p15wh_b100 --old p15w2_b100 --years 1984,1993"""
import math
import torch
import torch.nn as nn
from . import path72 as M
from . import path72b as B2
from .outlook import OUT as OO
from .p15gen import HC, NC, NEW, OLD, pool, start

AGES = 3


class Set3(M.Set):
    plain = False; grid = False

    def __init__(self, D, S):
        self.D, self.S = D, S; self.v = D.own[:, 1:3].mul(6).pow(2).sum(1).sqrt(); f = lambda n: {y: x.to(D.dev).float() for y, x in torch.load(OO / n).items()}; A, B = f("Raw15.pt"), f("b000_Mean15.pt")
        self.M = torch.full((D.N, 2, 31), float("nan"), device=D.dev)
        for y, x in A.items(): t = torch.arange(len(x), device=D.dev); assert start(y) % AGES == 0; self.M[start(y) + t] = torch.stack([x[t - t % AGES], B[y]], 1)
        if self.grid: self.M[torch.arange(D.N, device=D.dev) % AGES > 0] = float("nan")

    def module(self, t):
        r = self.M[t, 0]; a = (t % AGES)[:, None]; i = a + torch.arange(24, device=t.device); h = torch.where(i < 24, r.gather(1, i.clamp(max=23)), r[:, 25:26]); d = r[:, 24:]; n = torch.cat([d[:, 1:], d[:, -1:]], 1); return torch.cat([h, ((24 - a) * d + a * n) / 24], 1)

    def inp(self, t, b):
        own = self.M[t, 1]; m = (own + b[:, None] * (self.module(t) - own)).clamp(0, 1); i = t[:, None] + torch.arange(-5, 1, device=t.device); cal = self.D.cal[t]
        if not self.plain: cal = torch.cat([cal, M.inv(own) / 6 - 1, nn.functional.one_hot(t % AGES, AGES).float() * b[:, None]], 1)          # at b = 0 there are no maps and no age
        return m, b, torch.stack([self.v[i] / 6 - 1, self.D.cf[i].float() * 2 - 1], 2), cal


class X0(nn.Module):
    def __init__(self, C): super().__init__(); self.c = nn.Conv1d(9 + 2 * M.ZL, C, 1); self.own = None
    def forward(self, x): o = self.own; return self.c(torch.cat([x, o[:, None].expand(-1, len(x) // len(o), -1).flatten(0, 1)[:, None].to(x.dtype)], 1))


class Head3(B2.Head2):
    def __init__(self, C=96, drop=0.1): super().__init__(C, drop); e = 31 + AGES; self.cond[0] = nn.Linear(48 + e, C); self.rs[0] = nn.Linear(48 + e, 64); self.x0 = X0(C)

    def forward(self, m, b, p, cal, z):
        o = cal[:, 4:35]; j = (self.h - .5) / 24 - .5; a = j.floor().long().clamp(0, 3); u = (j - a).clamp(0, 1); D3 = o[:, 24:29]; self.x0.own = torch.cat([o[:, :24], (D3[:, a] * (1 - u) + D3[:, a + 1] * u)[:, 24:]], 1); return super().forward(m, b, p, cal, z)


def ranks(x, y):
    """mean over hours 1..h: spread / error and rank of the truth"""
    n = x.shape[1]; L = []
    for h in (1, 2, 3, 6, 24): c, t = x[..., :h].mean(2), y[:, :h].mean(1); e = (c.mean(1) - t).pow(2).mean().sqrt(); s = (c.var(1) * (1 + 1 / n)).mean().sqrt(); r = ((c < t[:, None]).float().sum(1) + torch.rand(len(t), device=x.device) * ((c == t[:, None]).float().sum(1) + 1)) / (n + 1); L.append(f"       hours 1-{h:<2d}: error {e:.4f}, spread / error {s / e:.2f}, below all {(t < c.amin(1)).float().mean() * 100:.1f} %, above all {(t > c.amax(1)).float().mean() * 100:.1f} %, rank tenths " + " ".join(f"{v:4.1f}" for v in (torch.histc(r, 10, 0, 1) / len(t) * 100).tolist()))
    return "\n".join(L)


@torch.no_grad()
def gate(a):
    from .common import Plants_caps
    from .p15 import NMIN
    from .s1 import pick17
    from .store import Store
    D = M.Data(); S = M.Cells(D); T = M.Set(D, S); dv = D.dev; H = M.heads(a.name, dv); z = M.fixed(dv); cw = float(Plants_caps(Store("cuda"))[0, 0]); torch.manual_seed(3); ok = lambda t: t[~torch.isnan(T.M[t]).any(2).any(1)]; P = [(g, ok(pool(D, g, True))) for g in range(3)]
    for b in [float(v) for v in a.levels.split(",")]:
        for age in range(AGES):
            X, Y = [], []; [(X.append(M.draw(H, T, t, b, z, g)), Y.append(T.truth(t)[0])) for g, q in P for t in q[q % AGES == age][::a.step].split(256)]; X, Y = torch.cat(X), torch.cat(Y); print(f"\n{a.name}, b = {b}, starts {age} h after the last maps / the 3-h grid, 1981-2004, every year by the head that did not see it, {len(Y)} starts\n" + ranks(X, Y) + "\n" + M.table(X, Y, cw, NMIN, pick17), flush=True); del X; torch.cuda.empty_cache()


@torch.no_grad()
def write(a):
    """one file per year: hours 1-72, day means 1-7 (days 4-7 by the heads of rl1/p15day.py of the level's v2 files), a start every hour; years not asked for keep only their real wind"""
    from . import p15day as D7
    D = M.Data(); T = M.Set(D, M.Cells(D)); dv = D.dev; H = M.heads(a.name, dv); z = M.fixed(dv); R = M.P.ROOT / "out"; new, old = R / a.to, R / a.old; new.mkdir(exist_ok=True); f8 = lambda v: (v * 255).round().byte().cpu(); G = []; z7 = D7.noise(dv); sv = lambda q, f: (torch.save(q, f.with_suffix(".tmp")), f.with_suffix(".tmp").rename(f)); ys = [int(v) for v in a.years.split(",")] if a.years else OLD + NEW
    for g in range(3): n = D7.Head().to(dv).eval(); n.load_state_dict(torch.load(old / f"day47_g{g}.pt", map_location=dv)); G.append(n)
    for y in OLD + NEW:
        o = torch.load(old / f"wind_{y}.pt"); f = new / f"wind_{y}.pt"
        if y not in ys: None if f.exists() else sv(dict(cf=o["cf"]), f); continue
        if f.exists() and "hour" in torch.load(f): continue          # written before with the same head
        T_ = torch.arange(8760, device=dv); t = (start(y) + T_).clamp(min=747, max=D.N - 1); g = (y - 1981) % 3 if y < 2005 else None; h, d = [], []
        for i in T_.split(256): x = M.draw(H, T, t[i], a.b, z, g); own = T.M[t[i], 1]; m = (own + a.b * (T.module(t[i]) - own)).clamp(.005, .995); ph = i * (2 * math.pi / 8766); d3 = x.view(len(i), NC, 3, 24).mean(3); d.append(f8(torch.cat([d3, D7.draw(G, y, m, torch.stack([ph.sin(), ph.cos()], 1).float(), d3, z7)], 2))); h.append(f8(x))
        sv(dict(hour=torch.cat(h), day=torch.cat(d), cf=o["cf"]), f); print("written", f, flush=True)


if __name__ == "__main__":
    ap = M.argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--name", default="w3"); ap.add_argument("--plain", action="store_true"); ap.add_argument("--steps", type=int, default=4000); ap.add_argument("--step", type=int, default=6); ap.add_argument("--levels", default="1,0.66,0.33,0"); ap.add_argument("--b", type=float, default=1.); ap.add_argument("--g", type=int, default=-1); ap.add_argument("--to"); ap.add_argument("--old"); ap.add_argument("--years"); a = ap.parse_args(); M.Set = Set3
    if a.cmd == "train": Set3.plain = Set3.grid = True; B2.ref(a, "cuda"); Set3.plain = Set3.grid = False; M.score = B2.score2; torch.cuda.empty_cache()
    Set3.plain = a.plain; M.Head = B2.Head2 if a.plain else Head3; dict(train=M.train, gate=gate, write=write)[a.cmd](a)
