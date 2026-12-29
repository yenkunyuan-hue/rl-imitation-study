"""Second version of rl1/path72.py: in w1 the change from hour to hour is too rough (sd .066, truth .056) and long calms are too rare. Two changes, the rest is the same file:
1. the noise per hour is a learned process along the path: e_h = rho_h e_{h-1} + sqrt(1 - rho_h^2) n_h, rho_h from the state at issue, the hour, the course's own global and slow noise, and e_{h-1} itself (so a calm can hold on to itself);
2. the score also has the variogram score of the path (power .5, lags 1, 3, 6, 12, 24 h) and the CRPS of the longest calm (cf < .1, soft edge) and of the lowest 24-h and 48-h mean in the 72 h; each divided by the value w1 has on the same left-out years, so that they weigh the same.
usage as path72: python -m rl1.path72b train --name w2 | gate --name w2 | write --name w2 --b 1 --to DIR --old p15"""
import torch
import torch.nn as nn
from . import path72 as M
from .outlook import curve
from .p15gen import HC

ZG, ZL = M.ZG, M.ZL; LAG = (1, 3, 6, 12, 24)


class Head2(M.Head):
    def __init__(self, C=96, drop=0.1):
        super().__init__(C, drop); self.rs = nn.Sequential(nn.Linear(31 + 1 + 12 + 4, 64), nn.GELU(), nn.Dropout(drop), nn.Linear(64, 13 * ZL)); self.rg = nn.Linear(ZG, ZL); self.rz = nn.Linear(ZL, ZL); self.re = nn.Parameter(torch.zeros(3, ZL, ZL)); [nn.init.normal_(q.weight, std=.02) for q in (self.rs[3], self.rg, self.rz)]; [nn.init.zeros_(q.bias) for q in (self.rs[3], self.rg, self.rz)]

    def forward(self, m, b, p, cal, z):
        with torch.autocast("cuda", enabled=False):
            N, n = z[0].shape[:2]; up = lambda v: nn.functional.interpolate(v.flatten(0, 1).float(), size=HC + 6, mode="linear", align_corners=True)[..., 3:-3].unflatten(0, v.shape[:2]); a = up(self.rs(torch.cat([M.inv(m) / 6 - 1, b[:, None] * 2 - 1, p.flatten(1), cal], 1).float()).view(N, 1, ZL, 13)); a = a + self.rg(z[0].float())[..., None] + self.rz(up(z[2]).movedim(2, 3)).movedim(3, 2)          # [N,n,ZL,72]
            e = z[1][..., 0].float(); E = [e]; na = z[1].float().unbind(-1); al = a.unbind(-1)
            for h in range(1, HC): r = torch.sigmoid(al[h] + e @ self.re[0] + e.abs() @ self.re[1] + e.clamp(max=0) @ self.re[2]) * .995; e = r * e + (1 - r * r).sqrt() * na[h]; E.append(e)
        return super().forward(m, b, p, cal, (z[0], torch.stack(E, -1), z[2]))


def longest(c):
    q = torch.sigmoid((.1 - c) / .01).unbind(-1); L = q[0]; O = [L]
    for v in q[1:]: L = v * (L + 1); O.append(L)
    return torch.stack(O, -1).amax(-1)


def low(c, k): s = nn.functional.pad(c.cumsum(-1), (1, 0)); return ((s[..., k:] - s[..., :-k]) / k).amin(-1)


def extra(x, y):
    n = x.shape[1]; vs = []
    for l in LAG: f = lambda c: ((c[..., l:] - c[..., :-l]).abs() + .003).sqrt(); a, b = f(x), f(y); vs.append(((a.mean(1) - b) ** 2 - a.var(1) / n).mean())          # the last term: error of the mean of only n courses
    return torch.stack(vs + [M.crps(longest(x), longest(y)), M.crps(low(x, 24), low(y, 24)), M.crps(low(x, 48), low(y, 48))])


REF = None; WT = torch.tensor([.4] * 5 + [1.] * 3); old = M.score


def score2(v, y, u): l, c = old(v, y, u); e = extra(curve(v), y) / REF * WT.to(v.device); return l + e.sum(), torch.cat([c, e[:5].sum()[None], e[5:]]).detach()


@torch.no_grad()
def ref(a, dv):
    global REF; D = M.Data(); T = M.Set(D, M.Cells(D)); R = []
    for g in ([a.g] if a.g >= 0 else range(3)):
        net = M.Head().to(dv).eval(); net.load_state_dict(torch.load(M.OO / f"w1_g{g}.pt", map_location=dv)); t = M.pool(D, g, True); t = t[~torch.isnan(T.M[t]).any(2).any(1)][::11]
        for b in (1., 0.):
            for q in t.split(512): v = net(*T.inp(q, torch.full((len(q),), b, device=dv)), M.noise(len(q), 32, dv)); y, u = T.truth(q); R.append(torch.cat([old(v, y, u)[1], extra(curve(v), y)]))
            print(f"w1 head {g} b {b}: " + " ".join(f"{x:.4f}" for x in torch.stack(R[-len(t.split(512)):]).mean(0).tolist()), flush=True)
    REF = torch.stack(R).mean(0)[4:]


if __name__ == "__main__":
    ap = M.argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--name", default="w2"); ap.add_argument("--steps", type=int, default=4000); ap.add_argument("--step", type=int, default=6); ap.add_argument("--levels", default="1,0.66,0.33,0"); ap.add_argument("--b", type=float, default=1.); ap.add_argument("--g", type=int, default=-1); ap.add_argument("--to"); ap.add_argument("--old", default="p15"); a = ap.parse_args()
    if a.cmd == "train": ref(a, "cuda"); M.score = score2
    M.Head = Head2; dict(train=M.train, gate=M.gate, final=M.gate, write=M.write)[a.cmd](a)
