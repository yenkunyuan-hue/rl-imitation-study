"""Middle levels of the uncertainty test: the level is the AGE OF THE MAPS, 6 h or 12 h older than in b = 1 (24 and 48 h were measured first: they know nothing beyond the own site); the own site stays hourly up to now. Same head as w3 (rl1/path72c.py) with one more input, the extra age; trained anew on extra ages 0, 6, 12 h and no maps. Levels b = 1 and b = 0 of the project stay on w3.
The module's run of hour t - age - D is read at the right lead: hourly where its 24 hourly values reach, after that its day means (hours 25 and later were never forecast hour by hour).
usage: python -m rl1.path72d errors [--ages 0,24,48] | train --name wa --g G | gate --name wa --levels 1,6,12,0 | write --name wa --b 6 --to p15wh3_m06 --old p15w2_b100 --years ..."""
import torch
import torch.nn as nn
from . import path72 as M
from . import path72b as B2
from . import path72c as C3
from .path72c import AGES

OLDEST = 12          # level on the command line: 1 = no extra age, 6 or 12 = extra age in hours, 0 = no maps


class SetD(C3.Set3):
    train_ = False

    def __init__(self, D, S):
        super().__init__(D, S); self.raw = self.M          # self.M marks the hours that may be used, self.raw is read
        if self.train_: t = torch.arange(D.N, device=D.dev); n = lambda k: torch.isnan(self.raw[(t - k).clamp(min=0)]).any(2).any(1); self.M = torch.where((n(6) | n(OLDEST))[:, None, None], torch.full_like(self.M, float("nan")), self.M)

    def older(self, t, D):
        """D [N] extra age in hours -> the 31 numbers as seen from hour t"""
        a = t % AGES + D; r = self.raw[t - D, 0]; d = r[:, 24:]; i = a[:, None] + torch.arange(24, device=t.device); far = d.gather(1, (i // 24).clamp(max=6)); h = torch.where(i < 24, r.gather(1, i.clamp(max=23)), far); k, u = a // 24, (a % 24)[:, None].float(); j = torch.arange(7, device=t.device)[None] + k[:, None]; p, q = d.gather(1, j.clamp(max=6)), d.gather(1, (j + 1).clamp(max=6)); return torch.cat([h, ((24 - u) * p + u * q) / 24], 1)

    def split(self, b): D = torch.where(b > 1.5, b, torch.zeros_like(b)).round().long(); return D, (b > 0).float()

    def module(self, t): return self.older(t, self.D_)

    def inp(self, t, b):
        if self.plain: self.D_ = torch.zeros_like(t); return super().inp(t, b)
        if self.train_: b = torch.where((b > 0) & (b < 1), torch.where(b < .5, 6., 12.), b)          # rl1/path72.py train draws b in 0..1, two fifths of it 0 or 1
        self.D_, on = self.split(b); m, on, p, cal = super().inp(t, on); return m, on, p, torch.cat([cal, (self.D_.float() / OLDEST * on)[:, None]], 1)


class HeadD(C3.Head3):
    def __init__(self, C=96, drop=0.1): super().__init__(C, drop); e = 32 + AGES; self.cond[0] = nn.Linear(48 + e, C); self.rs[0] = nn.Linear(48 + e, 64)


@torch.no_grad()
def errors(a):
    """what an older map still knows, before any training: left-out years 1981-2004; error of the raw numbers and of the best mix with the own-site forecast"""
    D = M.Data(); T = SetD(D, M.Cells(D)); dv = D.dev; t = torch.cat([M.pool(D, g, True) for g in range(3)]); ok = lambda t: t[~(torch.isnan(T.M[t]).any(2).any(1) | torch.isnan(T.M[t - 48]).any(2).any(1))]; t = ok(t[t > 800])[::7]; y = T.truth(t)[0]; own = T.M[t, 1]; W = ((0, 1), (0, 3), (0, 6), (0, 12), (0, 24), (12, 24)); f = lambda m, h: m[:, h[0]:h[1]].mean(1); print(f"{len(t)} starts, 1981-2004, wind share of full power; own-site forecast and module by age of its maps; mix = least squares own + k (module - own)")
    days = ((24, 48), (48, 72))
    for h in W + days:
        tr = y[:, h[0]:h[1]].mean(1); g = (lambda m: f(m, h)) if h in W else (lambda m: m[:, 24 + h[0] // 24]); o = g(own); s = f"   hours {h[0] + 1}-{h[1]}: sd {tr.std():.3f} | own {(o - tr).pow(2).mean().sqrt():.4f}"
        for q in [int(v) for v in a.ages.split(',')]: T.D_ = torch.full_like(t, q); x = g(T.module(t)); k = ((x - o) * (tr - o)).sum() / (x - o).pow(2).sum(); s += f" | {q} h: raw {(x - tr).pow(2).mean().sqrt():.4f}, mix {(o + k * (x - o) - tr).pow(2).mean().sqrt():.4f} (k {k:.2f})"
        print(s, flush=True)


@torch.no_grad()
def write(a):
    """as rl1/path72c.py write; days 4-7 by the heads of the b = 1 files on this level's own outlook (used by N4 only, J and S1-min read 72 h)"""
    from . import p15day as D7
    D = M.Data(); T = SetD(D, M.Cells(D)); dv = D.dev; H = M.heads(a.name, dv); z = M.fixed(dv); R = M.P.ROOT / "out"; new, old = R / a.to, R / a.old; new.mkdir(exist_ok=True); f8 = lambda v: (v * 255).round().byte().cpu(); G = []; z7 = D7.noise(dv); sv = lambda q, f: (torch.save(q, f.with_suffix(".tmp")), f.with_suffix(".tmp").rename(f)); ys = [int(v) for v in a.years.split(",")] if a.years else C3.OLD + C3.NEW
    for g in range(3): n = D7.Head().to(dv).eval(); n.load_state_dict(torch.load(old / f"day47_g{g}.pt", map_location=dv)); G.append(n)
    for y in C3.OLD + C3.NEW:
        o = torch.load(old / f"wind_{y}.pt"); f = new / f"wind_{y}.pt"
        if y not in ys: None if f.exists() else sv(dict(cf=o["cf"]), f); continue
        if f.exists() and "hour" in torch.load(f): continue
        T_ = torch.arange(8760, device=dv); t = (C3.start(y) + T_).clamp(min=747, max=D.N - 1); g = (y - 1981) % 3 if y < 2005 else None; h, d = [], []
        for i in T_.split(256): x = M.draw(H, T, t[i], a.b, z, g); m = T.inp(t[i], torch.full((len(i),), float(a.b), device=dv))[0].clamp(.005, .995); ph = i * (2 * C3.math.pi / 8766); d3 = x.view(len(i), C3.NC, 3, 24).mean(3); d.append(f8(torch.cat([d3, D7.draw(G, y, m, torch.stack([ph.sin(), ph.cos()], 1).float(), d3, z7)], 2))); h.append(f8(x))
        assert not torch.isnan(x).any(); sv(dict(hour=torch.cat(h), day=torch.cat(d), cf=o["cf"]), f); print("written", f, flush=True)


if __name__ == "__main__":
    ap = M.argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--name", default="wa"); ap.add_argument("--plain", action="store_true"); ap.add_argument("--steps", type=int, default=4000); ap.add_argument("--step", type=int, default=6); ap.add_argument("--levels", default="1,6,12,0"); ap.add_argument("--b", type=float, default=6.); ap.add_argument("--g", type=int, default=-1); ap.add_argument("--to"); ap.add_argument("--old", default="p15w2_b100"); ap.add_argument("--years"); ap.add_argument("--ages", default="0,6,12,24,48"); a = ap.parse_args(); M.Set = SetD
    if a.cmd == "train": SetD.train_ = True; SetD.plain = SetD.grid = True; B2.ref(a, "cuda"); SetD.plain = SetD.grid = False; M.score = B2.score2; torch.cuda.empty_cache()
    M.Head = HeadD; dict(train=M.train, gate=C3.gate, write=write, errors=errors)[a.cmd](a)
