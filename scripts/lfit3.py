"""arm L with three partners from the pairs of fuse lplay3: realised cost difference of N4's (E's) action against S1-min's = sum_i m_i d_i, m = softmax over S1-min, N4, E from ln(D / median) and s.
python scripts/lfit3.py FOLDS DIR,DIR [FORM]   compares the forms on left-out groups of source years (never the withheld years); with FORM writes out/p15w_b100/larm3_{k}.pt per fold"""
import sys, torch
from rl1 import params as P
from rl1.p15 import HELD15, OLD, train_years
torch.set_num_threads(2); KS = [int(v) for v in sys.argv[1].split(",")]; DIRS = sys.argv[2].split(","); X, C = [], 300.0
for k in KS:
    yrs = torch.tensor(list(OLD) + train_years(k)).double()
    for i, l in enumerate(DIRS):
        f = P.ROOT / "out" / l / f"lpairs3_{k}_0.pt"
        if f.exists(): x = torch.load(f).double(); n = x.shape[1]; X.append(torch.cat([x, torch.stack([torch.full((n,), float(i)).double(), yrs[x[0].long()], torch.full((n,), float(k)).double()])]))
X = torch.cat(X, 1); src, fo, lev = X[19], X[20], X[18]; X = X[:, ~torch.tensor([int(a) in HELD15[int(b)] for a, b in zip(src, fo)])]; lev, src, fo = X[18], X[19], X[20]; D, s = X[5], X[6]; ys = torch.unique(src); G = (torch.randperm(len(ys), generator=torch.Generator().manual_seed(0)) % 8)[torch.searchsorted(ys, src)]
h2, h3 = X[14] > 0, X[15] > 0; d2, d3 = X[8:11].T, X[11:14].T; Y2, Y3 = X[16], X[17]; hub = lambda r: torch.where(r.abs() < C, r * r / 2, C * r.abs() - C * C / 2) / 1e4; se = lambda v: (torch.stack([v[G == q].mean() for q in range(8)]).std() / 8 ** .5).item()
print(f"{X.shape[1]} states, {len(ys)} source years, by level {[int((lev == i).sum()) for i in range(len(DIRS))]}, N4's action {int(h2.sum())}, E's action {int(h3.sum())}")
for i, l in enumerate(DIRS):
    for nm, h, d, Y in (("N4", h2, d2, Y2), ("E", h3, d3, Y3)): q = h & (lev == i); print(f"   {l} {nm:2s}'s action, n {int(q.sum()):6d}: seen by S1-min {d[q, 0].mean():+6.1f}, N4 {d[q, 1].mean():+6.1f}, E {d[q, 2].mean():+6.1f} | realised {Y[q].mean():+6.1f} +- {se(torch.where(q, Y.nan_to_num(), torch.zeros_like(Y))) / q.double().mean().item():.1f}")
#        name: partners N4, E in use; inputs constant, ln D, s
FORMS = {"S1-min": ([], []), "two const": ([0], [0]), "two D": ([0], [0, 1]), "two D s": ([0], [0, 1, 2]), "S+E D s": ([1], [0, 1, 2]), "three const": ([0, 1], [0]), "three D": ([0, 1], [0, 1]), "three D s": ([0, 1], [0, 1, 2])}
def feat(k): md, sm, ss = D[k].median(), s[k].mean(), s[k].std(); return torch.stack([torch.ones_like(D), torch.log((D + 1e-3) / md).clamp(-4, 3), ((s - sm) / ss).clamp(-3, 3)], 1), dict(D=md.float(), sm=sm.float(), ss=ss.float())
def full(th, pa, inp): t = torch.zeros(2, 3, dtype=torch.float64); t[:, 0] = -50; [t.__setitem__((p, j), th[a * len(inp) + b]) for a, p in enumerate(pa) for b, j in enumerate(inp)]; return t
def weights(F, t): z = F @ t.T; return torch.cat([torch.zeros_like(z[:, :1]), z], 1).softmax(1)
def loss(m): return torch.where(h2, hub((Y2 - (m * d2).sum(1)).nan_to_num()), torch.zeros_like(D)) + torch.where(h3, hub((Y3 - (m * d3).sum(1)).nan_to_num()), torch.zeros_like(D))
def fit(k, pa, inp):
    F, sc = feat(k)
    if not pa: return full([], [], []), F, sc
    th = torch.zeros(len(pa) * len(inp), dtype=torch.float64); th[::len(inp)] = -1.; th.requires_grad_(True); o = torch.optim.LBFGS([th], max_iter=100, line_search_fn="strong_wolfe"); reg = [i for i in range(len(th)) if i % len(inp)]
    def cl(): o.zero_grad(); l = loss(weights(F, full(th, pa, inp)))[k].mean() + 1e-4 * ((th[reg] ** 2).sum() + .1 * (th ** 2).sum()); l.backward(); return l
    o.step(cl); return full(th.detach(), pa, inp), F, sc
Z = {}
for nm, (pa, inp) in FORMS.items():
    m = torch.zeros(len(D), 3).double()
    for q in range(8): t, F, _ = fit(G != q, pa, inp); m[G == q] = weights(F, t)[G == q]
    e = Z[nm] = loss(m); pr = torch.stack([torch.zeros_like(D), torch.where(h2, (m * d2).sum(1), torch.full_like(D, 1e9)), torch.where(h3, (m * d3).sum(1), torch.full_like(D, 1e9))], 1); re = torch.stack([torch.zeros_like(D), Y2.nan_to_num(), Y3.nan_to_num()], 1).gather(1, pr.argmin(1, keepdim=True))[:, 0]; t, _, _ = fit(torch.ones_like(D, dtype=torch.bool), pa, inp); L = lambda v: " ".join(f"{v[lev == i].mean():+.2f}+-{se(torch.where(lev == i, v, torch.zeros_like(v))) / (lev == i).double().mean().item():.2f}" for i in range(len(DIRS)))
    print(f"{nm:11s} theta N4 {[round(v, 2) for v in t[0].tolist()]} E {[round(v, 2) for v in t[1].tolist()]} | mean weights by level " + " ".join("/".join(f"{v:.2f}" for v in m[lev == i].mean(0).tolist()) for i in range(len(DIRS))) + f" | left-out loss {e.mean():.4f}, minus S1-min's {(e - Z['S1-min']).mean():+.4f} +- {se(e - Z['S1-min']):.4f}" + (f", minus two D's {(e - Z['two D']).mean():+.4f} +- {se(e - Z['two D']):.4f}" if "two D" in Z else "") + f" | realised USD per state against S1-min's action, by level {L(re)}", flush=True)
al = torch.stack([torch.zeros_like(D), Y2.nan_to_num(), Y3.nan_to_num()], 1); print("always N4's action", " ".join(f"{al[lev == i, 1].mean():+.2f}" for i in range(len(DIRS))), "| always E's where it differs from both", " ".join(f"{al[lev == i, 2].mean():+.2f}" for i in range(len(DIRS))))
if len(sys.argv) > 3:
    for k in KS: t, F, sc = fit(fo == k, *FORMS[sys.argv[3]]); torch.save(dict(th=t.float(), form=sys.argv[3], **sc), P.ROOT / "out" / DIRS[0] / f"larm3_{k}{'_' + sys.argv[4] if len(sys.argv) > 4 else ''}.pt"); m = weights(F, t); print(f"fold {k}: {int((fo == k).sum())} states, median D {sc['D']:.3f}, theta {[[round(v, 2) for v in r] for r in t.tolist()]}, weights by level " + " ".join("/".join(f"{v:.2f}" for v in m[(fo == k) & (lev == i)].mean(0).tolist()) for i in range(len(DIRS))))
