"""Hours 1-72 of the wind courses with a LEARNED width: in new2, GMcf and GMLf the drawn courses are moved to the mean and stretched by a factor afterwards. Here the noise goes through the network, the output is the wind speed, then the power curve; nothing is changed after drawing.
Input at the hour of issue: mean of the outlook own + b (module - own) for hours 1-24 and days 1-7 (raw module output Raw15.pt, raw own-site ridge b000_Mean15.pt, no factor on either; for 1981-2004 from modules that did not see the year), b, the last 6 h of wind, hour, season. One head for all levels b in 0..1.
Cross-fitted as p15gen: head g learns 1981-2004 without (year - 1981) % 3 == g and is used for that third; 2005-2020: courses 0-85, 86-170, 171-255 from heads 0, 1, 2. Fixed number of steps, no choice of a saved point.
usage: python -m rl1.path72 train --name w1 [--steps 6000] | gate --name w1 (1981-2004, left-out years only) | final --name w1 (2005-2020, once) | write --name w1 --b 0.66 --to p15w_b066"""
import argparse, math, time
import torch
import torch.nn as nn
from . import params as P
from .outlook import OUT as OO, Data, curve
from .outlook2 import Cells
from .outlook3 import calmlen, es, future
from .p15gen import HC, NC, ND, NEW, OLD, STEP, meanof, pool, start

inv = lambda m: ((m.clamp(0, 1) * (12 ** 3 - 1.5 ** 3) + 1.5 ** 3).clamp(min=1.5 ** 3)) ** (1 / 3); gelu = nn.functional.gelu; ZG, ZL = 16, 4; LEVELS = (1.0, 0.66, 0.33, 0.0)


class Head(nn.Module):
    def __init__(self, C=96, drop=0.1):
        super().__init__(); nc = 31 + 1 + 12 + 4; self.cond = nn.Sequential(nn.Linear(nc, C), nn.GELU(), nn.Dropout(drop), nn.Linear(C, C)); self.zin = nn.Linear(ZG, C); self.x0 = nn.Conv1d(8 + 2 * ZL, C, 1); self.con = nn.ModuleList([nn.Conv1d(C, C, 5, padding=2 * d, dilation=d) for d in (1, 2, 4, 8)]); self.mod = nn.ModuleList([nn.Linear(2 * C, 2 * C) for _ in range(4)]); self.res = nn.ModuleList([nn.Conv1d(C, C, 1) for _ in range(4)]); self.out = nn.Conv1d(C, 1 + 2, 1); nn.init.normal_(self.out.weight, std=.02); nn.init.zeros_(self.out.bias)
        h = torch.arange(1, HC + 1).float(); self.register_buffer("h", h); self.register_buffer("grow", 3 * (1 - torch.exp(-h / 8)).sqrt()); self.w = nn.Parameter(torch.zeros(HC) - 2.5)

    def forward(self, m, b, p, cal, z):
        """m [N,31] mean of the outlook (cf), b [N], p [N,6,2] last 6 h: speed / 6 - 1 and cf * 2 - 1 (newest last), cal [N,4], z = (global [N,n,ZG], per hour [N,n,ZL,72], per 6 h [N,n,ZL,13]) -> speed [N,n,72]"""
        N, n = z[0].shape[:2]; vm = inv(m); c = self.cond(torch.cat([vm / 6 - 1, b[:, None] * 2 - 1, p.flatten(1), cal], 1)); D3 = torch.cat([vm[:, 24:29]], 1); j = (self.h - .5) / 24 - .5; a = j.floor().long().clamp(0, 3); u = (j - a).clamp(0, 1); far = D3[:, a] * (1 - u) + D3[:, a + 1] * u; ref = torch.cat([vm[:, :24], far[:, 24:]], 1)          # speed of the mean: hours 1-24, then between the day means
        last = (p[:, -1:, 0] + 1) * 6; s, k = torch.atan2(cal[:, 2], cal[:, 3])[:, None] + self.h * 2 * math.pi / 24, self.h.log() / 2 - 1; X = torch.stack([ref / 6 - 1, (ref - last) / 4, (last / 6 - 1).expand(-1, HC), s.sin(), s.cos(), k.expand(N, -1), torch.exp(-self.h / 4).expand(N, -1), (b[:, None] * 2 - 1).expand(-1, HC)], 1)
        ex = lambda v: v[:, None].expand((N, n) + v.shape[1:]).flatten(0, 1); f = lambda v: v.flatten(0, 1); slow = nn.functional.interpolate(f(z[2]), size=HC + 6, mode="linear", align_corners=True)[..., 3:-3] * 1.2; x = self.x0(torch.cat([ex(X), f(z[1]), slow], 1)); g = torch.cat([ex(c), gelu(self.zin(f(z[0])))], 1)
        for q, o, r in zip(self.con, self.mod, self.res): a_, b_ = o(gelu(g)).chunk(2, 1); x = x + r(gelu(q(gelu(x)) * (1 + a_[..., None]) + b_[..., None]))
        o = self.out(x).float(); e = f(z[1])[:, 0]; w = torch.exp(self.w + o[:, 1].clamp(-4, 3)); return (ex(ref) + self.grow * (o[:, 0] + w * e + torch.exp(o[:, 2].clamp(-6, 2) - 1.5) * slow[:, 0])).clamp(0, 40).view(N, n, HC)


def noise(N, n, dv, gen=None): r = lambda *s: torch.randn(s, device=dv, generator=gen); return r(N, n, ZG), r(N, n, ZL, HC), r(N, n, ZL, 13)


class Set:
    def __init__(self, D, S):
        self.D, self.S = D, S; self.v = D.own[:, 1:3].mul(6).pow(2).sum(1).sqrt(); f = lambda n: {y: x.to(D.dev).float() for y, x in torch.load(OO / n).items()}; A, B = f("Raw15.pt"), f("b000_Mean15.pt")          # raw module output (scripts/rawmean.py) and the raw ridge forecast from the own past: no factor, no regression afterwards
        self.M = torch.full((D.N, 2, 31), float("nan"), device=D.dev); [self.M.__setitem__(slice(start(y), start(y) + len(x)), torch.stack([x, B[y]], 1)) for y, x in A.items()]

    def inp(self, t, b): m = self.M[t]; i = t[:, None] + torch.arange(-5, 1, device=t.device); return (m[:, 1] + b[:, None] * (m[:, 0] - m[:, 1])).clamp(0, 1), b, torch.stack([self.v[i] / 6 - 1, self.D.cf[i].float() * 2 - 1], 2), self.D.cal[t]

    def truth(self, t): return future(self.S, t, torch.zeros_like(t), HC), self.v[t[:, None] + 1 + torch.arange(HC, device=t.device)]


def crps(x, y): n = x.shape[1]; i = 2 * torch.arange(1, n + 1, device=x.device) - n - 1; return (x - y[:, None]).abs().mean() - (x.sort(1).values * i).sum(1).mean() / (n * (n - 1))


def score(v, y, u):
    """v speeds [N,n,72], y true cf, u true speed"""
    x = curve(v); m = lambda a, k: a.unflatten(-1, (HC // k, k)).mean(-1); one = sum(crps(x[..., h], y[:, h]) / q for h, q in ((0, .030), (1, .050), (2, .065))); sums = sum(crps(x[..., :h].mean(-1), y[:, :h].mean(1)) / q for h, q in ((3, .045), (12, .08), (24, .09), (48, .11))); path = es(x[..., :24], y[:, :24]) / .14 + es(x, y) / .18 + es(m(x, 6), m(y, 6)) / .16 + es(m(x, 24), m(y, 24)) / .12
    spd = es(v[..., :24], u[:, :24]) / 2.2 + es(v[..., :3], u[:, :3]) / .8 + es(v[..., 1:25] - v[..., :24], u[:, 1:25] - u[:, :24]) / 1.; return one + sums + path + spd, torch.stack([one, sums, path, spd]).detach()


def train(a):
    D = Data(); S = Cells(D); T = Set(D, S); dv = D.dev; q = torch.arange(20000, 40000, device=dv); print("curve of the hourly speed against the series' cf: error", ((curve(T.v[q]) - D.cf[q]) ** 2).mean().sqrt().item())
    for g in ([a.g] if a.g >= 0 else range(3)):
        torch.manual_seed(g); net = Head().to(dv); ema = Head().to(dv).eval().requires_grad_(False); ema.load_state_dict(net.state_dict()); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=.05); pl, tc = pool(D, g, False), pool(D, g, True); ok = lambda t: t[~torch.isnan(T.M[t]).any(2).any(1)]; pl, tc = ok(pl), ok(tc)[::11]; tic = time.time(); run = 0; B = 160
        for s in range(a.steps + 1):
            if s % 1000 == 0 or s == 100:
                with torch.no_grad(): r = [torch.stack([score(ema(*T.inp(t, torch.full((len(t),), b, device=dv)), noise(len(t), 32, dv)), *T.truth(t))[1] for t in tc.split(512)]).mean(0).tolist() for b in (1., 0.)]; torch.cuda.empty_cache()
                print(f"head {g}: {s} updates, train {run:.3f} | left-out years, hours 1-3 / sums / path / speed: b = 1 " + " ".join(f"{v:.3f}" for v in r[0]) + f" = {sum(r[0]):.3f}, b = 0 " + " ".join(f"{v:.3f}" for v in r[1]) + f" = {sum(r[1]):.3f} | {time.time() - tic:.0f} s", flush=True)
            if s == a.steps: break
            for o in opt.param_groups: o["lr"] = 2e-3 * min(1, s / 200) * (.02 + .98 * .5 * (1 + math.cos(math.pi * s / a.steps)))
            t = pl[torch.randint(len(pl), (B,), device=dv)]; b = torch.rand(B, device=dv); b = torch.where(torch.rand(B, device=dv) < .4, torch.randint(2, (B,), device=dv).float(), b)
            with torch.autocast("cuda", dtype=torch.bfloat16): v = net(*T.inp(t, b), noise(B, 16, dv))
            l, _ = score(v.float(), *T.truth(t)); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); run = .99 * run + .01 * l.item() if s else l.item()
            with torch.no_grad(): [p.lerp_(q_, 1 - min(.998, s / (s + 10))) for p, q_ in zip(ema.parameters(), net.parameters())]
        torch.save({k: v.cpu() for k, v in ema.state_dict().items()}, OO / f"{a.name}_g{g}.pt")


def heads(name, dv):
    H = []
    for g in range(3): n = Head().to(dv).eval(); n.load_state_dict(torch.load(OO / f"{name}_g{g}.pt", map_location=dv)); H.append(n.requires_grad_(False))
    return H


def fixed(dv): gen = torch.Generator(device=dv).manual_seed(72); return [noise(1, NC, dv, gen) for _ in range(3)]          # the same all the year


@torch.no_grad()
def draw(H, T, t, b, z, g=None):
    """g: the head for these hours (1981-2004); None: 2005-2020, three parts -> cf [N,256,72]"""
    q = T.inp(t, torch.full((len(t),), float(b), device=t.device)); f = lambda h, i: curve(H[h](*q, [v[:, i].expand((len(t),) + v[:, i].shape[1:]) for v in z[h]])); return f(g, slice(None)) if g is not None else torch.cat([f(h, i) for h, i in enumerate((slice(0, 86), slice(86, 171), slice(171, 256)))], 1)


def table(x, y, cw, need, pick17):
    """wind only. x [N,256,72], y [N,72]"""
    k, wt = pick17(x[..., :24] * cw, need); s = x.gather(1, k[..., None].expand(-1, -1, HC)); L = []; f = lambda v, p: " ".join(f"{u:{p}}" for u in v); H = (1, 2, 3, 12, 24)
    for n, a, w in (("256", x, torch.full((NC,), 1 / NC, device=x.device)), ("17", s, wt)):
        r = [[], [], [], [], []]
        for h in H: c, t = a[..., :h].mean(2), y[:, :h].mean(1); m = (c * w).sum(1); r[0].append((t < c.amin(1)).float().mean().item() * 100); r[1].append((t > c.amax(1)).float().mean().item() * 100); r[2].append((((c - m[:, None]) ** 2 * w).sum(1).mean() / ((m - t) ** 2).mean()).sqrt().item()); r[3].append(((c < t[:, None]) * w).sum(1).add(((c == t[:, None]) * w).sum(1) * torch.rand(len(t), device=x.device))); r[4].append((m - t).pow(2).mean().sqrt().item())
        L.append(f"   {n:3s} below all, %: {f(r[0], '4.1f')} | above all, %: {f(r[1], '4.1f')} | spread / error: {f(r[2], '4.2f')} | dead calm h 1: {((a[..., 0] < .02) * w).sum(1).mean() * 100:.1f} (truth {(y[:, 0] < .02).float().mean() * 100:.1f}) | error {f(r[4], '.3f')}")
        if n == "256": L += [f"       rank of the truth, tenths, % (10 each), h {h}: " + f((torch.histc(r[3][i], 10, 0, 1) / len(y) * 100).tolist(), '4.1f') for i, h in enumerate(H) if h in (1, 3, 24)]
    c1, c2 = calmlen(x), calmlen(y); u = (c1 < c2[:, None]).float().mean(1) + (c1 == c2[:, None]).float().mean(1) * torch.rand(len(y), device=x.device); L.append(f"       longest calm in 72 h (cf < .1): mean {c1.mean():.1f} h, truth {c2.mean():.1f}; over 24 h {(c1 > 24).float().mean() * 100:.1f} %, truth {(c2 > 24).float().mean() * 100:.1f}; over 48 h {(c1 > 48).float().mean() * 100:.1f} %, truth {(c2 > 48).float().mean() * 100:.1f}; rank tenths " + f((torch.histc(u, 10, 0, 1) / len(y) * 100).tolist(), '4.1f'))
    L.append(f"       CRPS x 1000, h 1 2 3 and sums 3 12 24: " + f([crps(x[..., h], y[:, h]).item() * 1000 for h in (0, 1, 2)] + [crps(x[..., :h].mean(-1), y[:, :h].mean(1)).item() * 1000 for h in (3, 12, 24)], '.2f') + f" | mean error x 1000, h 1 3 12 24: " + f([(x[..., h].mean() - y[:, h].mean()).item() * 1000 for h in (0, 2, 11, 23)], '+.1f') + f"\n       error of the mean of the 256, single hours 1 2 3 6 12 24: " + f([(x[..., h].mean(1) - y[:, h]).pow(2).mean().sqrt().item() for h in (0, 1, 2, 5, 11, 23)], '.3f')
        + f" | hour-to-hour change, sd {(x[..., 1:] - x[..., :-1]).std():.3f}, truth {(y[:, 1:] - y[:, :-1]).std():.3f}")
    return "\n".join(L)


@torch.no_grad()
def gate(a):
    from .common import Plants_caps
    from .p15 import NMIN
    from .s1 import pick17
    from .store import Store
    D = Data(); S = Cells(D); T = Set(D, S); dv = D.dev; H = heads(a.name, dv); z = fixed(dv); cw = float(Plants_caps(Store("cuda"))[0, 0]); torch.manual_seed(3); lev = [float(v) for v in a.levels.split(",")]
    if a.cmd == "gate": ok = lambda t: t[~torch.isnan(T.M[t]).any(2).any(1)]; Q = [(g, ok(pool(D, g, True))[::a.step]) for g in range(3)]
    else: Q = [(None, torch.cat([start(y) + torch.arange(0, 8760 - 170, 3 * a.step, device=dv) for y in NEW]))]
    for b in lev: print(f"\n{a.name}, b = {b}, " + ("1981-2004, every year by the head that did not see it" if a.cmd == "gate" else "2005-2020"), flush=True); X, Y = [], []; [(X.append(draw(H, T, t, b, z, g)), Y.append(T.truth(t)[0])) for g, q in Q for t in q.split(256)]; print(table(torch.cat(X), torch.cat(Y), cw, NMIN, pick17), flush=True); del X; torch.cuda.empty_cache()


@torch.no_grad()
def write(a):
    """same files as p15gen issue; days 4-7 are taken from the old files of that level until rl1/p15day.py has run on these hours"""
    D = Data(); S = Cells(D); T = Set(D, S); dv = D.dev; H = heads(a.name, dv); z = fixed(dv); new = P.ROOT / "out" / a.to; new.mkdir(exist_ok=True); old = P.ROOT / "out" / a.old; f8 = lambda v: (v * 255).round().byte().cpu()
    for y in OLD + NEW: t = (start(y) + torch.arange(0, 8760, STEP, device=dv)).clamp(min=747, max=D.N - 1); g = (y - 1981) % 3 if y < 2005 else None; x = torch.cat([draw(H, T, q, a.b, z, g) for q in t.split(256)]); o = torch.load(old / f"wind_{y}.pt"); o["hour"] = f8(x); o["day"] = torch.cat([f8(x.view(len(x), NC, 3, 24).mean(3)), o["day"][:, :, 3:]], 2); torch.save(o, new / f"wind_{y}.pt")
    A, B = [torch.load(OO / n) for n in ("Raw15.pt", "b000_Mean15.pt")]; torch.save({y: (B[y].float() + a.b * (A[y].float() - B[y].float())) for y in A}, OO / f"{new.name}_Mean15.pt"); print("written", new, flush=True)          # the mean rl1/p15day.py and the checks read with P15M={new.name}_


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--name", default="w1"); ap.add_argument("--steps", type=int, default=4000); ap.add_argument("--step", type=int, default=6); ap.add_argument("--levels", default="1,0.66,0.33,0"); ap.add_argument("--b", type=float, default=1.); ap.add_argument("--g", type=int, default=-1); ap.add_argument("--to"); ap.add_argument("--old", default="p15"); a = ap.parse_args(); dict(train=train, gate=gate, final=gate, write=write)[a.cmd](a)
