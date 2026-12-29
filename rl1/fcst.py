"""Forecasts for the F24 cells (DESIGN4 addition).
build : raw GEFS control values (data/gefs/*.jsonl) -> hourly forecast tables of the real years, wind curve, error library; cache/fcst.pt
Fc    : at run time, for (rows, t): eight 3-hour block means of the forecast of hours t+1..t+24 and the age of the forecast.
        real  = archived forecasts (real years only; used for val 2021-2023),
        art   = truth + a whole transplanted error course of the library (x 1.15), any run.
        Both: issue of day d usable from 05 UTC, before that the issue of the day before; nudged with the current measurement,
        + (cf now - forecast now) x exp(-lead / 5 h).
Years 2024-2025 are never read. The library and the wind curve come from 2005-2019 without 2014 / 2015 (those two real years are kept
for reporting only).
usage: python -m rl1.fcst build
"""
import json
import sys

import torch

from . import params as P

V0, V1 = 1.5, 12.0
K_PV = 0.00072
SCALE = 1.15
NL = 54                 # lead hours 0..53 of one issue
USE_FROM = 5            # UTC hour from which the issue of the day is usable
TAU = 5.0
GEFS = P.ROOT / "data" / "gefs"
FC = P.ROOT / "cache" / "fcst.pt"


def cf2v(cf):
    return (cf.clamp(0, 1) * (V1 ** 3 - V0 ** 3) + V0 ** 3) ** (1.0 / 3.0)


def v2cf(v):
    return (v.clamp(V0, V1) ** 3 - V0 ** 3) / (V1 ** 3 - V0 ** 3)


def interp(x, xs, ys):
    """piecewise linear, xs increasing 1-D, constant outside"""
    i = torch.searchsorted(xs, x.contiguous()).clamp(1, len(xs) - 1)
    x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
    return y0 + (y1 - y0) * ((x - x0) / (x1 - x0)).clamp(0, 1)


def read(part):
    out = {}
    f = GEFS / f"{part}.jsonl"
    if f.exists():
        for l in open(f):
            r = json.loads(l)
            if "missing" not in r and "failed" not in r:
                out[r["date"]] = r
    return out


def issue(r):
    """one record -> wind speed at lead hour L + 0.5 [54] (m/s), PV W/m2 by lead hour [54]; None if incomplete"""
    hs = list(range(3, 55, 3))
    try:
        sp = torch.tensor([(r[f"u{h}"] ** 2 + r[f"v{h}"] ** 2) ** 0.5 for h in hs], dtype=torch.float64)
        s3 = []
        for h in hs:
            if f"s{h - 3}-{h}" in r:
                s3.append(r[f"s{h - 3}-{h}"])
            else:                                   # second half of a 6-h mean
                s3.append(2 * r[f"s{h - 6}-{h}"] - s3[-1])
    except KeyError:
        return None
    L = torch.arange(NL, dtype=torch.float64) + 0.5
    w = interp(L, torch.tensor(hs, dtype=torch.float64), sp)
    pv = torch.tensor(s3, dtype=torch.float64).clamp(min=0)[torch.arange(NL) // 3]
    return w, pv


def cmd_build():
    import datetime as dt
    from .data import load
    pk = load()
    recs = {}
    for part in ("retroA", "retroB", "ops"):
        recs.update(read(part))
    years = sorted({int(d[:4]) for d in recs})
    assert not any(y >= 2024 for y in years)
    print(f"issues read: {len(recs)}; years {years[0]}-{years[-1]}")
    real = pk["is_real"]
    truth = {}
    for y in years:
        i = torch.nonzero(real & (pk["source_year"] == y)).flatten()
        if len(i):
            n = int(pk["n_hours"][i[0]])
            truth[y] = (pk["cf_wind"][i[0], :n].double(), pk["cf_pv"][i[0], :n].double(), bool(pk["is_val"][i[0]]) if "is_val" in pk else y >= 2021)
    print("real years with data-set weather in the pack:", sorted(truth), "(2014 / 2015 are not in the pack: reporting only)")
    # PV climatology by month and UTC hour, from the real train years
    clim_s, clim_n = torch.zeros(12, 24, dtype=torch.float64), torch.zeros(12, 24, dtype=torch.float64)
    for y, (w, p, isval) in truth.items():
        if isval:
            continue
        d0 = dt.datetime(y, 1, 1)
        mo = torch.tensor([(d0 + dt.timedelta(hours=h)).month - 1 for h in range(len(p))])
        hod = torch.arange(len(p)) % 24
        clim_s.index_put_((mo, hod), p, accumulate=True); clim_n.index_put_((mo, hod), torch.ones_like(p), accumulate=True)
    clim = clim_s / clim_n.clamp(min=1)
    # tables per year
    tab = {}
    for y in years:
        nd = (dt.date(y, 12, 31) - dt.date(y, 1, 1)).days + 1
        W, S, ok = torch.zeros(nd, NL, dtype=torch.float64), torch.zeros(nd, NL, dtype=torch.float64), torch.zeros(nd, dtype=torch.bool)
        for i in range(nd):
            r = recs.get((dt.date(y, 1, 1) + dt.timedelta(i)).strftime("%Y%m%d"))
            x = issue(r) if r else None
            if x is not None:
                W[i], S[i], ok[i] = x[0], x[1], True
        tab[y] = (W, S, ok)
    # wind curve: 40 quantile bins of the forecast speed (leads 3..26 h) against cf_wind, train years
    X, Y = [], []
    for y, (w, p, isval) in truth.items():
        if isval or y > 2019:
            continue
        Wy, _, ok = tab[y]
        for i in torch.nonzero(ok).flatten().tolist():
            h = 24 * i + torch.arange(3, 27)
            m = h < len(w)
            X.append(Wy[i, 3:27][m]); Y.append(w[h[m]])
    X, Y = torch.cat(X), torch.cat(Y)
    q = torch.quantile(X, torch.linspace(0, 1, 41, dtype=torch.float64))
    b = torch.bucketize(X, q[1:-1])
    xs = torch.stack([X[b == k].mean() for k in range(40)]); ys = torch.stack([Y[b == k].mean() for k in range(40)])
    ys = torch.cummax(ys, 0)[0]
    xs = torch.cat([torch.zeros(1, dtype=torch.float64), xs, xs[-1:] + 5]); ys = torch.cat([torch.zeros(1, dtype=torch.float64), ys, ys[-1:]])
    print(f"wind curve from {len(X)} pairs (train years to 2019): speed -> cf at m/s " + ", ".join(f"{v:g}: {interp(torch.tensor([float(v)], dtype=torch.float64), xs, ys).item():.2f}" for v in (3, 5, 7, 9, 11, 13, 16)))
    # hourly capacity-factor forecasts by issue and lead
    fc = {}
    for y in years:
        W, S, ok = tab[y]
        nd = len(W)
        d0 = dt.date(y, 1, 1)
        mo = torch.tensor([(d0 + dt.timedelta(i)).month - 1 for i in range(nd)])
        hod = torch.arange(NL) % 24
        cl = clim[mo[:, None].expand(-1, NL), hod[None].expand(nd, -1)]                      # [nd,54] climatology at the lead hour
        blk = cl.reshape(nd, NL // 3, 3).mean(-1, keepdim=True).expand(-1, -1, 3).reshape(nd, NL)
        shape = torch.where(blk > 1e-4, cl / blk.clamp(min=1e-4), torch.ones_like(cl))
        fc[y] = (interp(W, xs, ys).clamp(0, 1), (K_PV * S * shape).clamp(0, 1), ok)
    # error library: issues of the train years to 2019; 16 three-hour blocks over 48 h
    E_v, E_p, F = [], [], []
    for y, (w, p, isval) in truth.items():
        if isval or y > 2019:
            continue
        fw, fp, ok = fc[y]
        d0 = dt.date(y, 1, 1)
        for i in torch.nonzero(ok).flatten().tolist():
            h = 24 * i + torch.arange(48)
            if h[-1] >= len(w):
                continue
            mth = (d0 + dt.timedelta(i)).month - 1
            ev = (cf2v(fw[i, :48]) - cf2v(w[h])).reshape(16, 3).mean(-1)
            cb = clim[mth][torch.arange(48) % 24].reshape(16, 3).mean(-1)
            ep = (fp[i, :48] - p[h]).reshape(16, 3).mean(-1)
            ep = torch.where(cb > 0.01, ep / cb.clamp(min=0.01), torch.zeros_like(ep))
            v = cf2v(w[h])
            F.append(torch.tensor([mth, v[:24].mean().item(), v[24:].mean().item(), (p[h[:24]].mean() / clim[mth].mean().clamp(min=1e-3)).item()], dtype=torch.float64))
            E_v.append(ev); E_p.append(ep)
    E_v, E_p, F = torch.stack(E_v), torch.stack(E_p), torch.stack(F)
    sd = F[:, 1:].std(0)
    print(f"error library: {len(F)} issues; rmse of the wind error by block (m/s equivalent): " + " ".join(f"{x:.2f}" for x in E_v.pow(2).mean(0).sqrt().tolist()))
    print("   spread of the PV error relative to the climatology by block: " + " ".join(f"{x:.2f}" for x in E_p.pow(2).mean(0).sqrt().tolist()))
    FC.parent.mkdir(exist_ok=True)
    torch.save(dict(xs=xs, ys=ys, clim=clim, fc={y: tuple(t.float() if t.dtype != torch.bool else t for t in v) for y, v in fc.items()},
                    lib_v=E_v.float(), lib_p=E_p.float(), lib_f=F.float(), lib_sd=sd.float()), FC)
    # check: rmse on val by lead, with the schedule and the nudge
    for name, ys_ in (("val 2021-2023", [y for y in truth if truth[y][2]]), ("train years", [y for y in truth if not truth[y][2] and y <= 2019])):
        se = torch.zeros(2, 25, dtype=torch.float64); n = torch.zeros(25, dtype=torch.float64); miss = 0
        for y in ys_:
            w, p, _ = truth[y]; fw, fp, ok = fc[y]
            T = len(w) - 25
            t = torch.arange(24, T)
            d = (t - USE_FROM) // 24
            good = ok[d]
            miss += int((~good).sum())
            t, d = t[good], d[good]
            L = (t - 24 * d)[:, None] + torch.arange(25)[None]                               # lead of hours t..t+24
            a = torch.arange(25, dtype=torch.float64)
            for c, (f_, tr_) in enumerate(((fw, w), (fp, p))):
                x = f_[d[:, None], L]
                x = (x + (tr_[t] - x[:, 0])[:, None] * torch.exp(-a / TAU)[None]).clamp(0, 1)
                se[c] += (x - tr_[t[:, None] + torch.arange(25)[None]]).pow(2).sum(0)
            n += len(t)
        r = (se / n.clamp(min=1)).sqrt()
        print(f"{name}: rmse of cf_wind at lead 1 / 3 / 6 / 12 / 18 / 23 h: " + " / ".join(f"{r[0, k]:.3f}" for k in (1, 3, 6, 12, 18, 23)) + f"; cf_pv mean over leads 1-24: {r[1, 1:].mean():.3f}; hours without a usable issue: {miss}")


class Fc:
    """forecast of the next 24 h as eight 3-hour block means [B,8,2] (wind, PV) and the age of the forecast in hours [B]"""

    def __init__(self, st, mode="art", seed=0, scale=SCALE):
        from .data import load
        d = torch.load(FC, map_location=st.dev)
        self.st, self.mode, self.scale, self.d = st, mode, scale, d
        self.year, self.is_real = st.source_year, st.is_real
        self.clim = d["clim"].float()
        self.gen = torch.Generator(device=st.dev).manual_seed(seed)
        self.nb = None
        if mode == "real":
            ys = sorted(d["fc"])
            self.ymap = torch.full((int(max(ys)) + 1,), -1, dtype=torch.long, device=st.dev)
            nd = max(len(d["fc"][y][0]) for y in ys)
            self.TW = torch.zeros(len(ys), nd, NL, device=st.dev); self.TP = torch.zeros_like(self.TW); self.OK = torch.zeros(len(ys), nd, dtype=torch.bool, device=st.dev)
            for i, y in enumerate(ys):
                w, p, ok = d["fc"][y]
                self.ymap[y] = i; self.TW[i, :len(w)], self.TP[i, :len(w)], self.OK[i, :len(w)] = w, p, ok

    # ---- artificial forecasts: neighbours of every (run, day) in the library, then a random pick ----
    def feats(self, w, p, month):
        """w, p [n,48] hourly truth from the issue hour, month [n] -> [n,4]"""
        v = cf2v(w)
        return torch.stack([month.float(), v[:, :24].mean(1), v[:, 24:].mean(1), p[:, :24].mean(1) / self.clim[month].mean(1).clamp(min=1e-3)], 1)

    def nearest(self, f, k=12):
        L, sd = self.d["lib_f"], self.d["lib_sd"]
        out = []
        for i in range(0, len(f), 20000):
            x = f[i:i + 20000]
            dm = (x[:, None, 0] - L[None, :, 0]).abs(); dm = torch.minimum(dm, 12 - dm) / 1.5        # months, circular; 1.5 months = one unit
            dist = dm ** 2 + (((x[:, None, 1:] - L[None, :, 1:]) / sd) ** 2).sum(-1)
            out.append(dist.topk(k, largest=False).indices)
        return torch.cat(out)

    def prepare(self, rows):
        """neighbour table for the runs `rows` (once); call draw() for a new random pick"""
        st = self.st
        R = len(rows); nd = int(st.n[rows].max().item()) // 24 + 1
        self.rmap = torch.full((int(st.n.shape[0]),), -1, dtype=torch.long, device=st.dev); self.rmap[rows] = torch.arange(R, device=st.dev)
        day = torch.arange(nd, device=st.dev)
        nb = []
        for i in range(0, R, 64):
            r = rows[i:i + 64]
            t = (24 * day)[None].expand(len(r), -1).reshape(-1); rr = r[:, None].expand(-1, nd).reshape(-1)
            w, p = st.wx(rr, t, torch.arange(48, device=st.dev))
            mo = st.month[rr, t.clamp(max=st.n[rr] - 1)]
            nb.append(self.nearest(self.feats(w.float(), p.float(), mo)).reshape(len(r), nd, -1).to(torch.int16))
        self.nb = torch.cat(nb); self.draw()

    def draw(self):
        i = torch.randint(0, self.nb.shape[-1], self.nb.shape[:2], device=self.st.dev, generator=self.gen)
        self.pick = self.nb.gather(2, i[..., None])[..., 0].long()

    def errors(self, rows, d):
        k = self.pick[self.rmap[rows], d.clamp(min=0, max=self.pick.shape[1] - 1)]
        return self.d["lib_v"][k], self.d["lib_p"][k]

    def apply(self, w, p, lead0, ev, ep, month, hod):
        """truth of hours t..t+24 [B,25], lead of hour t [B], error courses [B,16] -> nudged hourly forecast [B,25] each"""
        L = lead0[:, None] + torch.arange(25, device=w.device)[None]
        k = (L // 3).clamp(0, 15)
        cl = self.clim[month[:, None].expand(-1, 25), ((hod[:, None] + torch.arange(25, device=w.device)[None]) % 24).long()]
        fw = v2cf(cf2v(w) + self.scale * ev.gather(1, k))
        fp = (p + self.scale * ep.gather(1, k) * cl).clamp(0, 1)
        return self.nudge(fw, w[:, 0]), self.nudge(fp, p[:, 0])

    @staticmethod
    def nudge(f, now):
        a = torch.exp(-torch.arange(f.shape[1], device=f.device, dtype=f.dtype) / TAU)
        return (f + (now - f[:, 0])[:, None] * a[None]).clamp(0, 1)

    def hourly(self, rows, t):
        st = self.st
        w, p = st.wx(rows, t, torch.arange(25, device=st.dev)); w, p = w.float(), p.float()
        hod = st.hod[rows, t].long()
        d = (t - USE_FROM) // 24
        d = torch.where(d < 0, torch.zeros_like(d), d)                                       # first hours of a run: the issue of day 0
        lead0 = (t - 24 * d).clamp(min=0)
        if self.mode == "real":
            y = self.ymap[self.year[rows]]
            assert bool((y >= 0).all()) and bool(self.is_real[rows].all()), "real forecasts exist only for real years"
            L = (lead0[:, None] + torch.arange(25, device=st.dev)[None]).clamp(max=NL - 1)
            ok = self.OK[y, d]
            fw, fp = self.TW[y[:, None], d[:, None], L], self.TP[y[:, None], d[:, None], L]
            fw, fp = self.nudge(fw, w[:, 0]), self.nudge(fp, p[:, 0])
            if not bool(ok.all()):                                                           # no issue: persistence of the measurement, decaying to the day's truth is not allowed -> plain persistence
                fw = torch.where(ok[:, None], fw, w[:, :1].expand(-1, 25)); fp = torch.where(ok[:, None], fp, p[:, :1].expand(-1, 25))
            return fw, fp, lead0
        ev, ep = self.errors(rows, d)
        fw, fp = self.apply(w, p, lead0, ev, ep, st.month[rows, t], hod)
        return fw, fp, lead0

    def blocks(self, rows, t):
        fw, fp, lead0 = self.hourly(rows, t)
        x = torch.stack([fw[:, 1:], fp[:, 1:]], -1)                                           # hours t+1..t+24
        return x.reshape(len(rows), 8, 3, 2).mean(2), lead0.float()


class ContFc:
    """forecasts inside the critic's 14-day continuations: weather arrays [M,T] (index 48 = the start hour), one transplanted error
    course per continuation and issue day, matched on the continuation's own weather"""

    def __init__(self, st, lib, Aw, Ap, gen=None):
        self.lib, self.Aw, self.Ap, self.gen = lib, Aw.float(), Ap.float(), gen
        self.ev = self.ep = None

    def step(self, c, hod, month):
        """c: index of the current hour in the arrays; hod, month [M] -> eight block means [M,8,2], age [M]"""
        lib, M, T = self.lib, self.Aw.shape[0], self.Aw.shape[1]
        lead0 = (hod - USE_FROM) % 24 + USE_FROM
        new = (hod == USE_FROM) if self.ev is not None else torch.ones_like(hod, dtype=torch.bool)
        if bool(new.any()):
            i = torch.nonzero(new).flatten()
            idx = ((c - lead0[i])[:, None] + torch.arange(48, device=hod.device)[None]).clamp(0, T - 1)
            f = lib.feats(self.Aw[i[:, None], idx], self.Ap[i[:, None], idx], month[i])
            nb = lib.nearest(f)
            k = nb.gather(1, torch.randint(0, nb.shape[1], (len(i), 1), device=hod.device, generator=self.gen))[:, 0]
            if self.ev is None:
                self.ev, self.ep = lib.d["lib_v"][k].clone(), lib.d["lib_p"][k].clone()
            else:
                self.ev[i], self.ep[i] = lib.d["lib_v"][k], lib.d["lib_p"][k]
        w, p = self.Aw[:, c:c + 25], self.Ap[:, c:c + 25]
        fw, fp = lib.apply(w, p, lead0, self.ev, self.ep, month, hod)
        return torch.stack([fw[:, 1:], fp[:, 1:]], -1).reshape(M, 8, 3, 2).mean(2), lead0.float()


def hier(b8):
    """eight 3-hour means [B,8,2] -> the 15 hierarchical blocks of the policy (24, 12, 6, 3 h) [B,15,2]"""
    B = b8.shape[0]
    return torch.cat([b8.reshape(B, 8 // n, n, 2).mean(2) for n in (8, 4, 2, 1)], 1)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        cmd_build()
