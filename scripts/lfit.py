"""arm L from the paired plays: weight m towards N4 in realised difference = (1 - m) d_roll + m d_N4. python scripts/lfit.py FOLDS   errors: 8 groups of source years left out in turn"""
import os, sys, torch
from rl1 import params as P
torch.set_num_threads(2); LV = (("b1", "p15"), (".66", "p15_b066"), (".33", "p15_b033"), ("b0", "p15_b000")); W_ = os.environ.get("FAM") == "p15w"; LV = tuple((n, "p15w_" + b) for n, b in (("b1", "b100"), (".66", "b066"), (".33", "b033"), ("b0", "b000"))) if W_ else LV; from rl1.p15 import HELD15, OLD, train_years; X = []; HD = []
for k in [int(v) for v in sys.argv[1].split(",")]:
    yrs = list(OLD) + train_years(k)
    for i, (n, l) in enumerate(LV):
        f = P.ROOT / "out" / l / f"lpairs_{k}_0.pt"
        if f.exists(): x = torch.load(f).double(); src = torch.tensor([yrs[int(v)] for v in x[0]]).double(); X.append(torch.cat([x, torch.full((1, x.shape[1]), float(i)).double(), src[None], torch.full((1, x.shape[1]), float(k)).double()]))
X = torch.cat(X, 1); X = X[:, torch.isfinite(X).all(0)]; vt, tank, D, z, d1, d2, Y, lev, src = X[3], X[4], X[5], X[6], X[7], X[8], X[11], X[12], X[13]; dd = X[2]; ys = torch.unique(src); g = torch.randperm(len(ys), generator=torch.Generator().manual_seed(0)) % 8; G = g[torch.searchsorted(ys, src)]; print(X.shape[1], "pairs,", len(ys), "source years, levels", {n: int((lev == i).sum()) for i, (n, _) in enumerate(LV)})
c = 300.0
def ls(k, w=None):
    a, b = (d2 - d1)[k], (Y - d1)[k]; m = torch.tensor(0.4).double()
    for _ in range(30): r = (b - m * a).abs().clamp(min=1e-6); u = (c / r).clamp(max=1); m = (u * a * b).sum() / (u * a * a).sum()
    return m.item()
rat = lambda k: ((Y - d1)[k].mean() / (d2 - d1)[k].mean()).item()
def jk(f, k): v = torch.tensor([f(k & (G != q)) for q in range(8)]); return ((7 / 8) * ((v - v.mean()) ** 2).sum()).sqrt().item()
def row(nm, k):
    if k.sum() < 100: return print(f"   {nm:26s} n {int(k.sum())}")
    print(f"   {nm:26s} n {int(k.sum()):6d} | as the roll-out sees it {d1[k].mean():+6.1f}, N4 {d2[k].mean():+6.1f}, realised {Y[k].mean():+6.1f} +- {torch.stack([Y[k & (G == q)].mean() for q in range(8)]).std() / 8 ** .5:4.1f} | weight by means {rat(k):+.2f} +- {jk(rat, k):.2f}, robust least squares {ls(k):+.2f} +- {jk(ls, k):.2f}", flush=True)
al = torch.ones_like(lev, dtype=torch.bool); row("all", al); [row(f"level {n}", lev == i) for i, (n, _) in enumerate(LV)]; row("tank below 40 %", tank < .4); row("tank above 40 %", tank >= .4); sl = torch.isin(dd, torch.tensor([0., 3., 24.]).double()); s2 = torch.isin(dd, torch.tensor([9., 15.]).double()); row("plants 0 3 24", sl); row("plants 9 15", s2); row("other 20 plants", ~sl & ~s2); q = torch.quantile(D[torch.randperm(len(D), generator=torch.Generator().manual_seed(1))[:100000]], torch.tensor([1 / 3, 2 / 3]).double()); row(f"D below {q[0]:.2f}", D < q[0]); row(f"D {q[0]:.2f} to {q[1]:.2f}", (D >= q[0]) & (D < q[1])); row(f"D above {q[1]:.2f}", D >= q[1]); row("tonne price below 1500", vt < 1500); row("tonne price above 1500", vt >= 1500); row("later than the roll-out", d1 > 20); row("N4 wants more by > 50", d2 < -50)
# four numbers against one: left-out groups
F = torch.stack([torch.ones_like(D), torch.log((D + 1e-3) / D.median()).clamp(-4, 3), ((z - z.mean()) / z.std()).clamp(-3, 3), tank * 2 - 1], 1)
hub = lambda r: torch.where(r.abs() < c, r * r / 2, c * r.abs() - c * c / 2) / 1e4
FORMS = {"constant": [0], "D": [0, 1], "D + tank": [0, 1, 3], "all four": [0, 1, 2, 3]}
def fit(k, use, F=F):
    th = torch.zeros(len(use), dtype=torch.float64); th[0] = -0.5; th.requires_grad_(True); o = torch.optim.LBFGS([th], max_iter=100, line_search_fn="strong_wolfe")
    def cl(): o.zero_grad(); m = torch.sigmoid(F[k][:, use] @ th); l = hub(Y[k] - (1 - m) * d1[k] - m * d2[k]).mean() + 1e-4 * (th[1:] ** 2).sum(); l.backward(); return l
    o.step(cl); return th.detach()
print("weight by D and tank (robust least squares +- jackknife, number of pairs)"); tb = [(0, .1), (.1, .2), (.2, .4), (.4, 1.01)]; db = [(0, .42), (.42, 1.1), (1.1, 1.78), (1.78, 3), (3, 1e9)]; print("   D USD/kg \\ tank " + "".join(f"{p:>8.1f}-{min(e, 1):.1f}        " for p, e in tb))
for p, e in db: print(f"   {p:.2f}-{min(e, 99):<6.2f}      " + "".join((lambda k: f"{ls(k):+.2f} +- {jk(ls, k):.2f} ({int(k.sum()):4d}) " if k.sum() >= 60 else f"{'-':>10s}       ({int(k.sum()):4d}) ")((D >= p) & (D < e) & (tank >= u) & (tank < v)) for u, v in tb))
EE = {}
for nm, use in FORMS.items():
    m = torch.zeros_like(Y)
    for h in range(8): m[G == h] = torch.sigmoid(F[G == h][:, use] @ fit(G != h, use))
    ch = ((1 - m) * d1 + m * d2) < 0; e = EE[nm] = hub(Y - (1 - m) * d1 - m * d2); real = torch.where(ch, Y, torch.zeros_like(Y)); th = fit(al, use); mm = torch.sigmoid(F[:, use] @ th); f = lambda v: torch.stack([v[G == h].mean() for h in range(8)]).std() / 8 ** .5
    print(f"{nm:9s}: theta {[round(v, 2) for v in th.tolist()]}, weight mean {mm.mean():.2f}, 10-90 % {mm.quantile(.1):.2f}-{mm.quantile(.9):.2f}, by level {[round(mm[lev == i].mean().item(), 2) for i in range(4) if (lev == i).any()]} | left-out loss {e.mean():.4f}, minus all others' constant {(e - EE['constant']).mean():+.4f} +- {f(e - EE['constant']):.4f} (always roll-out {hub(Y - d1).mean():.4f}, always N4 {hub(Y - d2).mean():.4f}) | N4's choice in {100 * ch.double().mean():.0f} %, realised against always the roll-out {real.mean():+.2f} +- {f(real):.2f} USD per disagreement; always N4 {Y.mean():+.2f} +- {f(Y):.2f}", flush=True)
if len(sys.argv) > 2:          # per fold: fitted without the fold's withheld years, all levels at hand -> out/p15/larm_{k}.pt
    for k in [int(v) for v in sys.argv[1].split(",")]:
        use = (X[14] == k) & ~torch.isin(src, torch.tensor(HELD15[k]).double()); n = FORMS[sys.argv[2]]; F = torch.stack([torch.ones_like(D), torch.log((D + 1e-3) / D[use].median()).clamp(-4, 3), ((z - z[use].mean()) / z[use].std()).clamp(-3, 3), tank * 2 - 1], 1); th = fit(use, n, F); torch.save(dict(th=th.float(), use=n, D=D[use].median().float(), zm=z[use].mean().float(), zs=z[use].std().float(), levels=[int((lev[use] == i).sum()) for i in range(4)]), P.ROOT / "out" / ("p15w_b100" if W_ else "p15") / f"larm_{k}.pt"); m = torch.sigmoid(F[:, n] @ th); print(f"fold {k}, {int(use.sum())} pairs, theta {[round(v, 2) for v in th.tolist()]}, mean weight by level {[round(m[use & (lev == i)].mean().item(), 2) for i in range(4)]}")
