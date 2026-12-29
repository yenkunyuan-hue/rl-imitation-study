"""arm mix: g learned with the true energies of hours 27-72, averaged over the courses, on top of A2's small g of the same hours. Needs out/p15/fitavg72_{k}.pt (left-out predictions of scripts/fitavg72.py) for the weights. usage: python -m rl1.avg --fold k   -> out/p15/Cx_{k}_r1.pt"""
import argparse, math, torch
import torch.nn as nn
from .p15 import PO, World, SV, xy, calendar, grid1, pools
from .cfit import NetC, NetL, NetS, LAMS, ridge, after, load, cal_of
a = argparse.ArgumentParser(); a.add_argument("--fold", type=int); k = a.parse_args().fold
W = World(k, courses=True); W.nets(); dv = W.dv; cen = lambda v: v - v.mean(1, keepdim=True); H = lambda v: torch.where(v.abs() < 2, v * v / 2, 2 * v.abs() - 2)
y, t, d, vt, x, T, wi, o = [torch.cat(v).to(dv) for v in zip(*[torch.load(f) for f in sorted(PO.glob(f"cout_{k}_r1_*.pt"))])]; ho = torch.isin(y, pools(W)[1]); al = (y, t, d, vt, x, T, o); y, t, d, vt, x, T, o = [v[~ho] for v in al]; B, n = T.shape; un = lambda v: v.repeat_interleave(n, 0); pw, ps = W.past(y, t); c = W.cap[d]; ix = torch.arange(B, device=dv)
S = {q: v.to(dv) if torch.is_tensor(v) else v for q, v in torch.load(PO / f"fitavg72_{k}.pt").items()}; assert torch.equal(S["y"], y) and torch.equal(S["t"], t); sc = cen(T).double().abs().median(); T = cen(T).double() / sc; assert (T - S["T"]).abs().max() < 1e-6
L = NetL(W, "out"); fa, fb = L.feats(pw, ps, c, vt, o); fa = fa[:, NetS.USE]; z = dict(arm="mix", ma=fa.mean(0), sa=fa.std(0), mb=fb.mean((0, 2)), sb=fb.transpose(0, 1).flatten(1).std(1)); L.z = z
def small(y, t, d, vt, x, o, pw, ps, c):
    A, b = L.std(L.feats(pw, ps, c, vt, o)[0][:, NetS.USE], L.feats(pw, ps, c, vt, o)[1]); X = []
    for i in torch.arange(len(y), device=dv).split(128): V = W.cbar(y[i], t[i], d[i], vt[i]); X.append(torch.stack([cen(grid1(W, un(d[i]), x[i].flatten(0, 1), un(L.scaled(V, q[i]))).view(-1, n)) for q in [A[:, j] for j in range(A.shape[1])] + [b[:, 0]]], 2))
    return torch.cat(X).double() / sc
X = torch.cat([small(y, t, d, vt, x, o, pw, ps, c), S["avg"][..., None]], 2); ys = torch.unique(y); grp = torch.zeros(len(W.years), device=dv, dtype=torch.long); grp[ys] = torch.arange(len(ys), device=dv)[torch.randperm(len(ys), generator=torch.Generator().manual_seed(0)).to(dv)] % 8; G = grp[y]; best = None
for lam in LAMS:
    P = torch.zeros_like(T)
    for q in range(8): P[G == q] = X[G == q] @ ridge(X[G != q].flatten(0, 1), T[G != q].flatten(), lam)
    e = (H(T - P) - H(T)).mean().item(); best = (e, lam) if best is None or e < best[0] else best
th = ridge(X.flatten(0, 1), T.flatten(), best[1]); z["th"] = th; tr = torch.cat([after(W, y[i], t[i] - 26, d[i], "true") for i in ix.split(256)])[:, :2]; Z = []
for sd in (5, 6, 7):
    torch.manual_seed(sd); net = NetC(W.cap.mean(0), W.cap.std(0).clamp(min=1e-6), far=2).to(dv); opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=.1)
    for u in range(1, 3001):
        for h in opt.param_groups: h["lr"] = 5e-4 * min(1, u / 100) * (.02 + .98 * .5 * (1 + math.cos(math.pi * u / 3000)))
        i = torch.randint(B, (256,), device=dv); p = cen(SV * torch.einsum("bn,bjn->bj", net.coef(pw[i], ps[i], calendar(W, y[i], t[i]), c[i], tr[i]), net.b(xy(x[i, :, 0], x[i, :, 1], x[i, :, 2], (vt[i] / 5000)[:, None].expand(-1, n))))) / sc.float(); l = nn.functional.huber_loss(p, T[i].float(), delta=2.); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
    Z.append({q: v.cpu() for q, v in net.state_dict().items()})
torch.save({**{q: v.cpu() if torch.is_tensor(v) else v for q, v in z.items()}, "nets": Z}, PO / f"Cx_{k}_r1.pt")
print(f"fold {k}: left-out loss {best[0]:+.4f}, ridge {best[1]:.0f}, theta {[round(v, 3) for v in th.tolist()]}")
me = load(k, 1, dv, "Cx", W); y, t, d, vt, x, T, o = [v[ho] for v in al]; pw, ps = W.past(y, t); c = W.cap[d]; r = W.row[y]; P, Pn = [], []          # the withheld years, through the code of the play
with torch.no_grad():
    for i in torch.arange(len(y), device=dv).split(128): V = W.cbar(y[i], t[i], d[i], vt[i]); oo = after(W, y[i], t[i] - 26, d[i], "mix"); g = me.add(V, pw[i], ps[i], c[i], vt[i], oo, cal_of(W.st.hod[r[i], t[i]], W.st.doy[r[i], t[i]])); P.append(cen(grid1(W, un(d[i]), x[i].flatten(0, 1), un(g)).view(-1, n)))
P = torch.cat(P).double() / sc; T = cen(T).double() / sc; e = (H(T - P) - H(T)).mean(1); by = torch.stack([e[y == q].mean() for q in torch.unique(y)]); print(f"   withheld years, {len(y)} windows, as played: loss {e.mean():+.4f} +- {by.std() / len(by) ** .5:.4f}, slope {(P * T).sum() / (P * P).sum():.2f}, explained {100 * (1 - ((T - P) ** 2).sum() / (T ** 2).sum()):.1f} %, factor clipped {100 * me.clip[0] / me.clip[1]:.2f} %")
