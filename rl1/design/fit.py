"""Batch 24: smooth surface of the mean settled operating cost over the five sizes and the plant with the lowest total cost.
Gaussian process on log(cost - 85) with one length per size (modules too, only whole numbers are asked for), noise fitted; left-one-out error in USD/t. Years: the 17 selection years, 1981 dropped for all methods.
python -m rl1.design.fit F [--rows]"""
import argparse, glob, math
import torch
from . import plants as Q
from .years import HALF, SEL
D = Q.O; Y17 = [y for y in SEL if y != 1981]; dt = torch.float64; BASE = 85.
LO, HI = torch.tensor(Q.LO, dtype=dt), torch.tensor(Q.HI, dtype=dt)


def rows(arm):
    """{(plant, year): dict of scores}"""
    R = {}
    for f in sorted(glob.glob(str(D / f"{arm}_[24]_*.pt"))):
        if "smoke" in f: continue
        o = torch.load(f, map_location="cpu"); n = len(o["years"])
        for i, p in enumerate(o["plants"]):
            for j, y in enumerate(o["years"]):
                if y in Y17: R[p, y] = {k: float(v[i * n + j]) for k, v in o["res"].items()}
    return R


def z_(x): u = (x - LO) / (HI - LO); u = u.clone(); u[:, 4] = (x[:, 4] / HI[4]).sqrt(); u[:, 3] = (x[:, 3] / HI[3]).sqrt(); return u


class GP:
    def __init__(self, x, y, steps=400):
        self.x, self.yr = z_(x), y; self.t = torch.log(y - BASE); self.m = self.t.mean(); L = torch.zeros(5, dtype=dt).sub(.5).requires_grad_(); a = torch.tensor(.5, dtype=dt, requires_grad=True); s = torch.tensor(-3., dtype=dt, requires_grad=True); w = torch.tensor(0., dtype=dt, requires_grad=True); self.p = (L, a, s, w); op = torch.optim.Adam(self.p, lr=.05); X = torch.cat([torch.ones(len(x), 1, dtype=dt), self.x], 1)
        for _ in range(steps):
            K = self.k(self.x, self.x) + torch.eye(len(x), dtype=dt) * torch.exp(2 * s); C = torch.linalg.cholesky(K); r = (self.t - self.m)[:, None]; l = .5 * (r * torch.cholesky_solve(r, C)).sum() + C.diag().log().sum() + .02 * ((L + .5) ** 2).sum() + .02 * a ** 2; op.zero_grad(); l.backward(); op.step()
        with torch.no_grad(): K = self.k(self.x, self.x) + torch.eye(len(x), dtype=dt) * torch.exp(2 * s); self.Ki = torch.linalg.inv(K); self.al = self.Ki @ (self.t - self.m); lo = self.t - self.al / self.Ki.diag(); self.loo = torch.exp(lo) + BASE; self.len = L.exp().tolist(); self.noise = s.exp().item()

    def k(self, a, b): L, am, s, w = self.p; e = L.exp(); return torch.exp(2 * am) * torch.exp(-.5 * torch.cdist(a / e, b / e) ** 2) + torch.exp(2 * w) * (a - .5) @ (b - .5).T

    @torch.no_grad()
    def __call__(self, x): return torch.cat([torch.exp(self.k(z_(q), self.x) @ self.al + self.m) + BASE for q in x.split(20000)])


def best(f, n=400000, seed=1, rounds=6):
    """lowest total cost: random points in the box, then closer and closer around the best; modules whole"""
    g = torch.Generator().manual_seed(seed); x = LO + torch.rand(n, 5, generator=g, dtype=dt) * (HI - LO); x[:, 2] = x[:, 2].round(); c = f(x) + Q.fixed(x); X, C = x, c
    for r in range(rounds):
        i = c.topk(400, largest=False).indices; w = .15 / 2 ** r; x = x[i].repeat(100, 1) + (torch.rand(40000, 5, generator=g, dtype=dt) - .5) * 2 * w * (HI - LO); x[:, 2] = x[:, 2].round(); x = torch.minimum(torch.maximum(x, LO), HI); c = f(x) + Q.fixed(x); X, C = torch.cat([X, x]), torch.cat([C, c])
    j = C.argmin(); near = X[C < C[j] + 1]; return X[j], C[j].item(), near.amin(0), near.amax(0)


def show(x): return f"wind {x[0]:.1f} MW, PV {x[1]:.1f} MW, modules {x[2]:.0f}, battery {x[3]:.2f} MWh, tank {x[4] / 1000:.2f} t"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("arm"); ap.add_argument("--rows", action="store_true"); ap.add_argument("--redraw", type=int, default=0); a = ap.parse_args(); R = rows(a.arm); T = Q.table(); ps = sorted({p for p, _ in R}); assert all((p, y) in R for p in ps for y in Y17), "rows missing"; M = torch.tensor([[R[p, y]["settled"] for y in Y17] for p in ps], dtype=dt); x = T[ps].double()
    if a.rows:
        L = ["plant,year,ew_fold,settled_operating_USD_per_t,unserved_USD_per_t,shortage_USD_per_t,cold_start_USD_per_t,running_USD_per_t,methanol_t,tank_change_kg"] + [f"{p},{y},{2 if y in HALF[2] else 4}," + ",".join(f"{R[p, y][k]:.4f}" for k in ("settled", "uns", "short", "coldc", "run", "made")) + f",{R[p, y].get('dH', float('nan')):.2f}" for p in ps for y in Y17]; f = Q.O.parent / "share" / "design" / f"d24_rows_{a.arm}.csv"; f.write_text("\n".join(L) + "\n"); print(f, len(L) - 1, "rows")
    m = M.mean(1); tot = m + Q.fixed(x); g = GP(x, m); e = g.loo - m; o = tot.argsort(); near = tot < tot.min() + 60; print(f"{a.arm}: {len(ps)} plants x {len(Y17)} years; operating cost {m.min():.1f} .. {m.max():.1f}; surface left-one-out error: all {e.abs().mean():.1f}, in the {int(near.sum())} plants within 60 USD/t of the best {e[near].abs().mean():.1f}; lengths {[round(v, 2) for v in g.len]} noise {g.noise:.3f}"); print("ten best computed plants:"); [print(f"   plant {ps[i]}: total {tot[i]:.1f} (fixed {Q.fixed(x[i:i + 1]).item():.1f}, operating {m[i]:.1f}, surface left-one-out {g.loo[i]:.1f}) {show(x[i])}") for i in o[:10].tolist()]
    if 128 in ps: i = ps.index(128); print(f"   plant 0 of the original MILP: total {tot[i]:.1f}, operating {m[i]:.1f}")
    b, c, lo, hi = best(g); print(f"LOWEST TOTAL COST by the surface: {c:.1f} USD/t at {show(b)}, tank {b[4] / 48.94 / 24:.1f} days of minimum load | operating {c - Q.fixed(b[None]).item():.1f}\n   plants within 1 USD/t: wind {lo[0]:.1f}-{hi[0]:.1f}, PV {lo[1]:.1f}-{hi[1]:.1f}, modules {lo[2]:.0f}-{hi[2]:.0f}, battery {lo[3]:.2f}-{hi[3]:.2f}, tank {lo[4] / 1000:.1f}-{hi[4] / 1000:.1f} t")
    for n in range(int(max(6, b[2] - 2)), int(min(13, b[2] + 2)) + 1): h = lambda q: g(q) + torch.where(q[:, 2] == n, 0., 1e6); u, v, _, _ = best(h, 300000); print(f"   with {n} modules: {v:.1f} at {show(u)}")
    if a.redraw:
        G = torch.Generator().manual_seed(5); B = []
        for _ in range(a.redraw): i = torch.randint(len(Y17), (len(Y17),), generator=G); q = GP(x, M[:, i].mean(1), 150); B.append(torch.cat([(r := best(q, 60000, rounds=4))[0], torch.tensor([r[1]], dtype=dt)]))
        B = torch.stack(B); q = B.quantile(torch.tensor([.05, .5, .95], dtype=dt), 0); print(f"{a.redraw} redraws of the years, 5 / 50 / 95 %: " + "; ".join(f"{n} {q[0, j] / s:.1f} / {q[1, j] / s:.1f} / {q[2, j] / s:.1f}" for j, (n, s) in enumerate((("wind", 1), ("PV", 1), ("modules", 1), ("battery", 1), ("tank t", 1000), ("total", 1)))))


if __name__ == "__main__": main()
