"""First-hours fix of the two-level module (27 Dec 17:30): its hours 1-6 forget the present wind (error at hour 1 larger than "wind stays"). Hours 1-6 = ridge regression per hour on the module's own hours 1-8, the last 6 hours of the capacity factor,
wind speed, u and v of the last 3 hours (Kasso's own past), fitted on 2001-2004 only; 2005-2020 only reported.
fit     : -> First_fix.pt (weights, width factors), First_table.pt (as Two_table.pt with hours 1-6 and the ranges of hours 3 and 6 replaced), error table
courses : --fold k -> courses_GMcf_k.pt: GM moved to the new mean, deviation of hours 1-6 times one factor per hour and fifth of the new mean (10-90 % holds 80 % on 2001-2004), hours 7-24 with the factors of GMcw, days 2 and 3 as in GMc
usage: python -m rl1.first fit | courses --fold k | file"""
import argparse

import numpy as np
import torch

from . import outlook3 as O3
from .outlook import CHECK, OUT as OO, T0, Data
from .outlook2 import Cells
from .outlook3 import NT, QI
from .s1 import NC, STEP, inside, moved, sun, widened

H = 6


def feats(D, t, m):
    j = t[:, None] - torch.arange(6, device=t.device)[None]; c = D.cf[j].float(); u, v = [D.own[j[:, :3], k] for k in (1, 2)]; s = (u * u + v * v).sqrt(); return torch.cat([torch.ones(len(t), 1, device=t.device), m[:, :8], c, s, s[:, :1] ** 2, u[:, :2], v[:, :2], c[:, :1] * m[:, :3], c[:, :1] ** 2], 1).double()


def fixed(D, t, m, o): return torch.cat([(feats(D, t, m) @ o["w"].to(t.device)).float().clamp(0, 1), m[:, H:]], 1)


def narrow(w, m, o, f=None):
    """w [N,NC,h] courses already at the new mean m: deviation of hours 1-6 times a factor per hour and fifth of m"""
    f = o["f"].to(m.device) if f is None else f; e = o["edge"].to(m.device); x = w.clone()
    for h in range(H): c = torch.bucketize(m[:, h].contiguous(), e[h].contiguous()); mu = w[:, :, h].mean(1, keepdim=True); x[:, :, h] = mu + (w[:, :, h] - mu) * f[h][c][:, None]
    return x.clamp(0, 1)


def years(D):
    for y in range(2005, 2021):
        if y not in (2014, 2015): h = int((np.datetime64(f"{y}-01-01T00") - T0) / np.timedelta64(1, "h")); yield y, h


@torch.no_grad()
def fit(a):
    D = Data(); S = Cells(D); dv = D.dev; M = O3.TwoModule(D, S); t = torch.arange(*CHECK, device=dv); m = torch.cat([M(x)[0] for x in t.split(2048)]); y = O3.future(S, t, torch.zeros_like(t), H).double(); X = feats(D, t, m); yr = D.year[t]; G = lambda k: X[k].T @ X[k] + 1e-3 * len(X[k]) * torch.diag(X.var(0)); w = torch.linalg.solve(G(yr > 0), X.T @ y)
    cv = torch.cat([((X[yr == q] @ torch.linalg.solve(G(yr != q), X[yr != q].T @ y[yr != q])).clamp(0, 1) - y[yr == q]) ** 2 for q in torch.unique(yr)]); r = lambda v: " ".join(f"{x:.3f}" for x in v.tolist()); print("2001-2004, hours 1-6, root mean square error: module", r(((m[:, :H] - y) ** 2).mean(0).sqrt()), "| fixed, each year left out in turn", r(cv.mean(0).sqrt()), "| wind stays", r(((D.cf[t].double()[:, None] - y) ** 2).mean(0).sqrt()))
    o = dict(w=w.cpu()); m2 = fixed(D, t, m, o).clamp(0.005, 0.995); o["edge"] = torch.quantile(m2[:, :H], torch.tensor([.2, .4, .6, .8], device=dv), dim=0).T.cpu(); N = []; torch.manual_seed(1)
    for s in (0, 1, 2): n = O3.Gen(D).to(dv).eval(); n.load_state_dict(torch.load(OO / f"GM_s{s}.pt", map_location=dv)["net"]); N.append(n)
    i = torch.arange(0, len(t), 5, device=dv); w_ = torch.cat([moved(O3.sample(D, S, N, t[j], 255), m2[j])[:, :, :H] for j in i.split(512)]); yy, mm = y[i].float(), m2[i]; f = torch.ones(H, 5, device=dv)
    for h in range(H):
        c = torch.bucketize(mm[:, h].contiguous(), o["edge"][h].to(dv).contiguous())
        for k in range(5):
            x, z = w_[c == k][:, :, h:h + 1], yy[c == k][:, h:h + 1]; mu = x.mean(1, keepdim=True); lo, hi = 0.05, 4.0
            for _ in range(14): g = (lo + hi) / 2; v = inside((mu + (x - mu) * g).clamp(0, 1), z).mean().item(); lo, hi = (g, hi) if v < 0.8 else (lo, g)
            f[h, k] = g
    o["f"] = f.cpu(); torch.save(o, OO / "First_fix.pt"); print("factors for the width of the courses, hours 1-6 (rows), fifths of the new mean, calm to windy:\n" + "\n".join("   " + " ".join(f"{v:.2f}" for v in q) for q in f.tolist())); print("2001-2004 inside 10-90 %, hours 1-6: before", r(inside(w_, yy).mean(0)), "after", r(inside(narrow(w_, mm, o), yy).mean(0)))
    Z = torch.load(OO / "Two_table.pt"); E = []; new = {}; sd = {}
    for q, k in enumerate(QI): sd[k] = q
    for v, h in years(D):
        z = Z[v].to(dv).float(); t = h + torch.arange(len(z), device=dv); ok = ~torch.isnan(z).any(1) & (t < D.N); b = z.clone(); b[ok] = torch.cat([fixed(D, t[ok], z[ok][:, :NT], o), z[ok][:, NT:]], 1); y = O3.future(S, t[ok].clamp(max=D.N - 25), torch.zeros_like(t[ok]), H); k = t[ok] < D.N - 25; y, p, q = y[k], b[ok][k], z[ok][k]; E.append(torch.stack([((x - y) ** 2).mean(0) for x in (q[:, :H], p[:, :H], D.cf[t[ok][k]].float()[:, None])]))
        for g in (3, 6): j = sd[g - 1]; b[:, NT + 2 * j:NT + 2 * j + 2] += (b[:, g - 1] - z[:, g - 1])[:, None]; b[:, NT + 2 * j:NT + 2 * j + 2].clamp_(0, 1)
        new[v] = b.cpu()
    torch.save(new, OO / "First_table.pt"); E = torch.stack(E).mean(0).sqrt(); print("2005-2020, hours 1-6: module", r(E[0]), "| fixed", r(E[1]), "| wind stays", r(E[2]))


@torch.no_grad()
def courses(a):
    from .common import FOLD, series
    from .store import Store
    st = Store("cuda"); dv = st.dev; k = a.fold; o, ow = torch.load(OO / "First_fix.pt"), torch.load(OO / "GMcw_factors.pt"); ow["f"][:, 0] = 1; Z, M = torch.load(OO / f"courses_GM_{k}.pt"), torch.load(OO / "First_table.pt"); tr = torch.cat([series(st, y)[:1] for f, v in FOLD.items() if f != k for y in v]); u = torch.randint(12, (NC, 3), generator=torch.Generator().manual_seed(5)).to(dv); T = torch.arange(0, 8760, STEP, device=dv); res = {}
    for y in FOLD[k]:
        r = series(st, y)[0]; m = M[y].to(dv).float()[:, :NT]; m = m[T.clamp(max=len(m) - 1)]; m = torch.where(torch.isnan(m).any(1, keepdim=True), m.nanmean(0, keepdim=True), m).clamp(0.005, 0.995); W, X = [], []
        for i in torch.arange(len(T), device=dv).split(64): w = narrow(widened(moved(Z[y][0][i.cpu()].to(dv).float() / 255, m[i]), m[i], ow), m[i], o); W.append((w * 255).round().byte().cpu()); X.append((sun(st, r, tr, w, T[i], u) * 255).round().clamp(0, 255).byte().cpu())
        res[y] = (torch.cat(W), torch.cat(X)); f = st.cf_wind[r][(T[:, None] + 1 + torch.arange(24, device=dv)[None]) % 8760].float().cpu(); w = res[y][0].float()[:, :, :24] / 255; q = torch.quantile(w, torch.tensor([.1, .9]), dim=1); e = lambda v: " ".join(f"{x:.2f}" for x in v.tolist()); hs = [0, 1, 2, 5, 11, 23]; print(f"{y}: inside 10-90 %, hours 1 2 3 6 12 24: {e(((f >= q[0]) & (f <= q[1])).float().mean(0)[hs])}; error of the mean {' '.join(f'{x:.3f}' for x in ((w.mean(1) - f) ** 2).mean(0).sqrt()[hs].tolist())}", flush=True)
    torch.save(res, OO / f"courses_GMcf_{k}.pt")


@torch.no_grad()
def files(a):
    """the mean file for the rolling LP, version 2: wind hours 1-6 fixed, everything else unchanged"""
    f = dict(np.load(OO / "outlook_24h_hourly_14years.npz")); M = torch.load(OO / "First_table.pt"); w = f["wind_mean"].copy()
    for i, y in enumerate(f["years"]): v = M[int(y)][:, :H].numpy(); v = np.where(np.isnan(v), 255, np.round(np.nan_to_num(v).clip(0, 1) * 250)).astype(np.uint8); w[i, :len(v), :H] = v
    f["wind_mean"] = w; np.savez_compressed(OO / "outlook_24h_hourly_14years_v2.npz", **f); print("written")


@torch.no_grad()
def n5check(a):
    """error of the wind numbers of hours 1-6 as N5 gets them (left-out real years of each fold)"""
    from .common import ALL, FOLD, series, train_years
    from .n5 import Outlook
    from .store import Store
    st = Store("cuda"); E = []
    for k in FOLD:
        X = Outlook(st, st.wid[torch.cat([series(st, y) for y in ALL])], k, train_years(k), seed=1)
        for y in FOLD[k]:
            i = int(torch.nonzero(X.S.real & (X.S.sy == y))[0]); t = torch.arange(0, 8580, device=st.dev); p = torch.full_like(t, i); h = torch.full((len(t),), 0.5, device=st.dev); no = torch.zeros_like(t, dtype=torch.bool); f = lambda *q: torch.cat([X.wind(*[v[j] for v in q])[0][:, :H] for j in t.split(4096)]); tr = torch.cat([X.L.truth(p[j], t[j])[:, :H] for j in t.split(4096)]); L = torch.cat([X.L(p[j], t[j])[0][:, :H] for j in t.split(4096)]); now = st.cf_wind[X.S.r[i], t].float()[:, None]; E.append(torch.stack([((v - tr) ** 2).mean(0) for v in (f(p, t, h, p * 0, ~no), f(p, t, h, p * 0, no), L, now)]))
        print("fold", k, "weight of the module, hours 1-6", [round(v, 2) for v in X.b[:H].tolist()], flush=True)
    E = torch.stack(E).mean(0).sqrt(); print("\n".join(f"{n}: " + " ".join(f"{v:.3f}" for v in e.tolist()) for n, e in zip(("N5 input on real years", "N5 input drawn", "local network", "wind stays"), E)))


@torch.no_grad()
def local(a):
    """the same fix for the own-site-only generator GML (control): regression of hours 1-6 on the mean of ITS courses, width factors of hours 1-6 and of 7-12 / 13-24, all on 2001-2004; -> GMLf_fix.pt, courses_GMLf_{k}.pt"""
    from .common import FOLD, series
    from .s1 import BL, move
    from .store import Store
    O3.NOMAP = True; D = Data(); S = Cells(D); dv = D.dev; N = []; torch.manual_seed(1); r = lambda v: " ".join(f"{x:.3f}" for x in v.tolist())
    for s in (0, 1, 2): n = O3.Gen(D).to(dv).eval(); n.load_state_dict(torch.load(OO / f"GML_s{s}.pt", map_location=dv)["net"]); N.append(n)
    t = torch.arange(*CHECK, 5, device=dv); w = torch.cat([O3.sample(D, S, N, x, 255)[:, :, :24] for x in t.split(512)]); y = O3.future(S, t, torch.zeros_like(t), 24); mean = lambda w: torch.cat([w[:, :, :24].mean(1), w[:, :, :24].mean((1, 2))[:, None]], 1).clamp(0.005, 0.995); m = mean(w); X = feats(D, t, m); yr = D.year[t]; Y = y[:, :H].double()
    G = lambda k: X[k].T @ X[k] + 1e-3 * len(X[k]) * torch.diag(X.var(0)); wt = torch.linalg.solve(G(yr > 0), X.T @ Y); cv = torch.cat([((X[yr == q] @ torch.linalg.solve(G(yr != q), X[yr != q].T @ Y[yr != q])).clamp(0, 1) - Y[yr == q]) ** 2 for q in torch.unique(yr)]); print("own site, 2001-2004, hours 1-6, error: before", r(((m[:, :H] - Y) ** 2).mean(0).sqrt()), "| fixed, each year left out in turn", r(cv.mean(0).sqrt()), "| wind stays", r(((D.cf[t].double()[:, None] - Y) ** 2).mean(0).sqrt()))
    o = dict(w=wt.cpu()); full = lambda t, m: (lambda z: torch.cat([z[:, :24], z[:, :24].mean(1, keepdim=True)], 1))(fixed(D, t, m, o)).clamp(0.005, 0.995); m2 = full(t, m); o["edge"] = torch.quantile(m2[:, :H], torch.tensor([.2, .4, .6, .8], device=dv), dim=0).T.cpu(); shift = lambda w, m: torch.cat([move(w[:, :, h:h + 1], m[:, h]) for h in range(H)] + [w[:, :, H:]], 2); w = shift(w, m2); f = torch.ones(H, 5, device=dv)
    def width(x, z, lo, hi):
        mu = x.mean(1, keepdim=True)
        for _ in range(14): g = (lo + hi) / 2; v = inside((mu + (x - mu) * g).clamp(0, 1), z).mean().item(); lo, hi = (g, hi) if v < 0.8 else (lo, g)
        return g
    for h in range(H):
        c = torch.bucketize(m2[:, h].contiguous(), o["edge"][h].to(dv).contiguous())
        for k in range(5): f[h, k] = width(w[c == k][:, :, h:h + 1], y[c == k][:, h:h + 1], 0.05, 4.0)
    o["f"] = f.cpu(); e = torch.quantile(m2[:, 24], torch.arange(1, 10, device=dv) / 10); c = torch.bucketize(m2[:, 24].contiguous(), e); fw = torch.ones(10, 3, device=dv)
    for k in range(10):
        for b, (p, q) in enumerate(BL): fw[k, b] = 1.0 if b == 0 else width(w[c == k][:, :, p:q], y[c == k][:, p:q], 0.3, 6.0)
    ow = dict(edge=e.cpu(), f=fw.cpu()); torch.save(dict(first=o, wide=ow), OO / "GMLf_fix.pt"); x = narrow(widened(w, m2, ow), m2, o); print("inside 10-90 %, hours 1-6 / 7-12 / 13-24: before", [round(inside(w[:, :, p:q], y[:, p:q]).mean().item(), 2) for p, q in BL], "after", [round(inside(x[:, :, p:q], y[:, p:q]).mean().item(), 2) for p, q in BL], flush=True)
    st = Store("cuda"); k = a.fold; Z = torch.load(OO / f"courses_GML_{k}.pt"); tr = torch.cat([series(st, v)[:1] for g, q in FOLD.items() if g != k for v in q]); u = torch.randint(12, (NC, 3), generator=torch.Generator().manual_seed(5)).to(dv); T = torch.arange(0, 8760, STEP, device=dv); start = dict(years(D)); res = {}
    for v in FOLD[k]:
        rr = series(st, v)[0]; W, Q = [], []
        for i in torch.arange(len(T), device=dv).split(64): z = Z[v][0][i.cpu()].to(dv).float() / 255; tt = (start[v] + T[i]).clamp(max=D.N - 1); mm = full(tt, mean(z)); z = narrow(widened(shift(z, mm), mm, ow), mm, o); W.append((z * 255).round().byte().cpu()); Q.append((sun(st, rr, tr, z, T[i], u) * 255).round().clamp(0, 255).byte().cpu())
        res[v] = (torch.cat(W), torch.cat(Q)); tru = st.cf_wind[rr][(T[:, None] + 1 + torch.arange(24, device=dv)[None]) % 8760].float().cpu(); hs = [0, 1, 2, 5, 11, 23]; er = lambda c: r(((c.float()[:, :, :24].mean(1) / 255 - tru) ** 2).mean(0).sqrt()[hs]); z = res[v][0].float()[:, :, :24] / 255; q = torch.quantile(z, torch.tensor([.1, .9]), dim=1); print(f"{v}: error of the mean, hours 1 2 3 6 12 24: before {er(Z[v][0])} after {er(res[v][0])}; inside 10-90 % {r(((tru >= q[0]) & (tru <= q[1])).float().mean(0)[hs])}", flush=True)
    torch.save(res, OO / f"courses_GMLf_{k}.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--fold", type=int, default=1); a = ap.parse_args(); dict(fit=fit, local=local, courses=courses, file=files, n5check=n5check)[a.cmd](a)
