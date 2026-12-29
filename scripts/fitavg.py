"""g learned with the TRUE energies of hours 27-168 and, where the future is unknown, averaged over the 256 courses; against A2's small g. Round 1 plays of plain S1-min, 8 groups of years left out, withheld and exam years never used"""
import math, sys, torch
import torch.nn as nn
from rl1.p15 import PO, World, SV, xy, calendar, grid1, pools
from rl1.cfit import NetC, NetL, FAR, LAMS, ridge, after
hb = nn.functional.huber_loss; cen = lambda v: v - v.mean(1, keepdim=True); H = lambda v: torch.where(v.abs() < 2, v * v / 2, 2 * v.abs() - 2)
for k in [int(v) for v in sys.argv[1].split(",")]:
    W = World(k, courses=True); W.nets(); dv = W.dv; F_ = sorted(PO.glob(f"cout_{k}_r1_*.pt")); y, t, d, vt, x, T, wi, o = [torch.cat(v).to(dv) for v in zip(*[torch.load(f) for f in F_])]; keep = ~torch.isin(y, pools(W)[1]); y, t, d, vt, x, T, o = [v[keep] for v in (y, t, d, vt, x, T, o)]; B, n = T.shape; un = lambda v: v.repeat_interleave(n, 0); pw, ps = W.past(y, t); c = W.cap[d]; ix = torch.arange(B, device=dv)
    tr_ = torch.cat([after(W, y[i], t[i] - 26, d[i], "true") for i in ix.split(256)]); av = torch.cat([after(W, y[i], t[i] - 26, d[i], "avg").half() for i in ix.split(256)]).float()
    g_ = torch.Generator(device=dv).manual_seed(7); us = torch.unique(y); y2 = us[(torch.searchsorted(us, y) + torch.randint(1, len(us), (B,), generator=g_, device=dv)) % len(us)]; t2 = t + 24 * torch.randint(-10, 11, (B,), generator=g_, device=dv); t2 = torch.where((t2 < 200) | (t2 > 8500), t, t2)          # null: the courses of another year, same hour, within 10 days
    nu = torch.cat([after(W, y2[i], t2[i] - 26, d[i], "avg").half() for i in ix.split(256)]).float()
    print(f"fold {k}: {B} windows; check: mean over the courses against the stored outlook {(av.view(B, -1, 3).mean(1) - o[:, :3]).abs().max():.4f}; correlation of the outlook mean with the truth {[round(torch.corrcoef(torch.stack([o[:, j], tr_[:, j]]))[0, 1].item(), 2) for j in range(3)]}", flush=True)
    T = cen(T).double(); sc = T.abs().median(); T = T / sc; ys = torch.unique(y); grp = torch.zeros(len(W.years), device=dv, dtype=torch.long); grp[ys] = torch.arange(len(ys), device=dv)[torch.randperm(len(ys), generator=torch.Generator().manual_seed(0)).to(dv)] % 8; G = grp[y]; E0 = None
    def rep(nm, P):
        global E0
        e = (H(T - P) - H(T)).mean(1); se = lambda e: torch.stack([e[y == q].sum() for q in ys]).std() * len(ys) ** .5 / B; E0 = e if E0 is None else E0
        print(f"   {nm:56s} {e.mean():+.4f} +- {se(e):.4f} | against A2 {(e - E0).mean():+.4f} +- {se(e - E0):.4f} | slope {(P * T).sum() / (P * P).sum():.2f} | explained {100 * (1 - ((T - P) ** 2).sum() / (T ** 2).sum()):.1f} %", flush=True)
    def shrunk(nm, P):
        S = [ridge(P[G != q].reshape(-1, 1), T[G != q].flatten(), 0.).item() for q in range(8)]; rep(f"{nm}, x one factor ({min(S):.2f}-{max(S):.2f})", P * torch.tensor(S, device=dv, dtype=torch.float64)[G][:, None])
    def lin(X, Xt=None):
        best = None; Xt = X if Xt is None else Xt
        for lam in LAMS:
            P = torch.zeros_like(T); Q = torch.zeros_like(T)
            for q in range(8): th = ridge(X[G != q].flatten(0, 1), T[G != q].flatten(), lam); P[G == q] = X[G == q] @ th; Q[G == q] = Xt[G == q] @ th
            e = (H(T - P) - H(T)).mean().item(); best = (e, lam, P, Q) if best is None or e < best[0] else best
        return best
    def small(arm, oo, z=None):
        L = NetL(W, arm); fa, fb = L.feats(pw, ps, c, vt, oo); L.z = z or dict(ma=fa.mean(0), sa=fa.std(0), mb=fb.mean((0, 2)), sb=fb.transpose(0, 1).flatten(1).std(1)); X = []
        for i in ix.split(128): X.append(torch.stack([cen(grid1(W, un(d[i]), x[i].flatten(0, 1), un(q)).view(-1, n)) for q in L.terms(W.cbar(y[i], t[i], d[i], vt[i]), pw[i], ps[i], c[i], vt[i], oo[i])], 2))
        return torch.cat(X).double() / sc, L
    X2, L2 = small("out", o); r = lin(X2); rep(f"A2, small g (ridge {r[1]:.0f})", r[2]); shrunk("A2", r[2])
    for nm, kn in (("6 hats", (0., .05, .15, .35, .65, 1.)),):          # V = E + sum theta f x hat(fill) x tank size, not through E
        kn = torch.tensor(kn, device=dv); f = x[:, :, 0].float().clamp(0, 1); j = torch.bucketize(f.contiguous(), kn[1:-1]); u = (f - kn[j]) / (kn[j + 1] - kn[j]); h = torch.zeros(B, n, len(kn), device=dv).scatter_(2, j[..., None], (1 - u)[..., None]).scatter_(2, j[..., None] + 1, u[..., None]); a = L2.std(*L2.feats(pw, ps, c, vt, o))[0]; A = (h[:, :, None] * a[:, None, :, None]).flatten(2) * (c[:, 4] / c[:, 4].mean())[:, None, None]; A = cen(A).double(); A = A / A.flatten(0, 1).std(0) 
        r = lin(A); rep(f"additive, {nm} ({A.shape[2]} numbers, ridge {r[1]:.0f})", r[2]); shrunk("   the same", r[2])
    Xt, Lt = small("true", tr_); Xa, _ = small("true", av.view(B, -1, 3).mean(1), Lt.z); r = lin(Xt, Xa); rep("ceiling: small g with the true energies", r[2]); rep("   its coefficients, fed the mean of the courses", r[3]); shrunk("   the same", r[3])
    P, Q, M, N = [torch.zeros_like(T) for _ in range(4)]
    for q, sd in [(q, sd) for q in range(8) for sd in (5, 6, 7)]:          # mean of 3 fits
        torch.manual_seed(sd); tr = torch.nonzero(G != q).flatten(); te = torch.nonzero(G == q).flatten(); net = NetC(W.cap.mean(0), W.cap.std(0).clamp(min=1e-6), far=3).to(dv); opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=.1); ups = 3000
        run = lambda i, oo: cen(SV * torch.einsum("bn,bjn->bj", net.coef(pw[i], ps[i], calendar(W, y[i], t[i]), c[i], oo[i]), net.b(xy(x[i, :, 0], x[i, :, 1], x[i, :, 2], (vt[i] / 5000)[:, None].expand(-1, n))))) / sc.float()
        for u in range(1, ups + 1):
            for h in opt.param_groups: h["lr"] = 5e-4 * min(1, u / 100) * (.02 + .98 * .5 * (1 + math.cos(math.pi * u / ups)))
            i = tr[torch.randint(len(tr), (256,), device=dv)]; l = hb(run(i, tr_), T[i].float(), delta=2.); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
        net.eval()
        with torch.no_grad():
            for i in te.split(256): P[i] += run(i, tr_).double() / 3; Q[i] += run(i, av).double() / 3; M[i] += run(i, av.view(B, -1, 3).mean(1)).double() / 3; N[i] += run(i, nu).double() / 3
    rep("ceiling: network with the true energies", P); rep("AVERAGED: that network, mean over the 256 courses", Q); shrunk("   the same", Q); rep("that network, fed the mean of the courses", M); shrunk("   the same", M)
    rep("NULL: courses of another year, same season", N); shrunk("   the same", N); rep("   averaged minus null (the part that comes from the issue)", Q - N); shrunk("   the same", Q - N)
    r = lin(torch.cat([X2, Q[..., None] * 1], 2)); rep("A2's numbers + the averaged g as one more", r[2]); torch.save(dict(y=y, t=t, d=d, T=T, A2=lin(X2)[2], avg=Q, true=P, null=N), PO / f"fitavg_{k}.pt")
