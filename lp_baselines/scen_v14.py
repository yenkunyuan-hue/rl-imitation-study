"""Scenario LP: S courses of 24 h with weights, the first hour decided jointly, everything after it free per course. Otherwise as roll3.py (table end value, whole-module plant).
Courses: the cluster files courses17_GMcf_<year>.npz, new every 3 h (issue_hour), lead 1 = the hour after; between two issues the later leads are read.
End value "E" (5th field): the cluster's learned cost still to come per course (value_E_GMcf_<year>.npz): convex in the tank, linear per warm module, at today's price of a tonne; the window is then the present hour + 24.
"ER" = the same plus the first 10% of the tank worth at least 90 / 40 USD/kg. "V" / "VR" = value of hydrogen with the real future known (sweep.py), "VR" with that same 10% reserve: upper bounds, not usable. 6th field, optional: fixed price of a tonne in USD, or "pi" x factor (pi1.5) = the full-year LP's own; diagnostics. "net" = tonnes owed counted with the hydrogen gained in the tank since 1 January, against the usual table; "net2" = the same against a table that is net too (MADE from roll3.py with NETP=1).
End value "T<tol>" (5th field, e.g. T.1) = tree: in the 6 hours after the present one, courses share all decisions as long as their plant power has not differed by more than tol x (wind + PV capacity) in any hour so far;
a shared node sees the weighted mean power of its courses. From hour 7 every course is free. "U<tol>" = the same groups, but only the load and the warm modules are shared and every course keeps its own power (no averaging: T hides the worst course of a node and raises unserved energy). T0 = the plain scenario LP. End value itself = table.
OWN = file:set (e.g. tonne_tables_ours.npz:S1_and_E) in the environment: tonne price from the cluster's table of the year's fold, by their rule: price at hour t = 5000 x share of the runs of other source years whose production from day t // 24 on is below the tonnes owed.
HAND=1 (environment): the first hour is carried out with the networks' fixed battery rule (charge from any power left over after the load and the electrolyser power the tank needs, discharge only when that is missing) and 0, 3 or all modules kept warm, whichever is nearest to the LP's wish;
the LP still plans with a free battery. HAND=2: the same, but the LP plans without any battery. COVER=truth: the real next hours replace the course nearest to them (hourly power, leads 1-24) and take its weight; COVER=nolower: courses with less energy than the real one in leads 1-24 get weight 0 (if all have less, the richest stays). Both know the future: diagnostics.
End value "C<A>x<B>" (5th field) = calm-reserve rule of roll3.py: the reserve share is clip(A (1 - s / B), reserve, 1), s = predicted mean plant power of hours 24-72 (9-window outlook M; with CALMSRC=courses the weighted mean of the courses' own hours 25-72, held until the next issue) / 2.45 MW.
STATES=<folder> (environment): also writes states_<year>_<plant>.npz with the hourly plant state.
SCENPAT=new: 7-day courses courses17_new_<year>.npz (weights differ by update and plant). LONG (environment): 24 (default) | 48 or 72 = hourly to 24 h, then 3-h blocks to 48 or 72 h | 168 = the same, then days 4-7 as four daily blocks.
SCENPAT = name of the course files.
CONFIG = scen:reserve:haircut:early[:E|ER]    usage: scen.py OUT.csv CONFIG PLANTS YEARS|all [MADE.npz]   (TAB as in roll3.py)"""
import os, sys, time
from multiprocessing import Pool
import highspy, numpy as np, pandas as pd
from scipy.sparse import coo_matrix
import plant, sweep
from rolling_lp import DES, FC, FOLDS, YEARS, SHORT, CM, LOSS, RAMP, K, ix, MW, O, SL, IC, GA, UNS, START, MLO, MUP
FC = os.environ.get("FCDIR", FC)
from roll6 import tables, FLOOR, EXTRA
SC = os.environ.get("SCEN", "work/courses/"); PAT = os.environ.get("SCENPAT", "GMcf"); VAL = "data/lp/value_E_GMcf_%d.npz"


def convex(v, w):
    """slopes v [n] on pieces of width w made non-increasing (pool neighbours) = convex hull of the cost"""
    B = []
    for a, b in zip(v, w):
        B.append([a, b, 1])
        while len(B) > 1 and B[-2][0] < B[-1][0]: y = B.pop(); x = B.pop(); B.append([(x[0] * x[1] + y[0] * y[1]) / (x[1] + y[1]), x[1] + y[1], x[2] + y[2]])
    return np.repeat([b[0] for b in B], [b[2] for b in B])


NT = 6


def tree(G, w, tol, mean=True):
    """courses G [S, L-1] MW, tol MW -> order of the courses, sharing J [NT, S-1] between neighbours in that order, G with node means in shared hours. Nested groups, complete linkage on the largest hourly difference so far."""
    S = len(G); lab = np.zeros((NT + 1, S), int); D = np.zeros((S, S))
    for h in range(NT):
        D = np.maximum(D, abs(G[:, None, h] - G[None, :, h])); n = 0
        for a in range(lab[h].max() + 1):
            C = [[k] for k in np.where(lab[h] == a)[0]]
            while len(C) > 1:
                d, i, j = min((D[np.ix_(x, y)].max(), i, j) for i, x in enumerate(C) for j, y in enumerate(C) if i < j)
                if d > tol: break
                C[i] = C[i] + C.pop(j)
            for x in sorted(C, key=min): lab[h + 1, x] = n; n += 1
    o = np.lexsort(np.vstack([np.arange(S), lab[:0:-1]])); q = lab[1:, o]; J = q[:, 1:] == q[:, :-1]; G = G[o].copy(); w = w[o]
    for h in range(NT * mean): m = np.bincount(q[h], w * G[:, h]) / np.bincount(q[h], w); G[:, h] = m[q[h]]
    return o, J, G


class Learned:
    def __init__(s, y, i, w):
        z = np.load(VAL % y); s.p = list(z["plants"]).index(i); s.c = z["coef"][:, s.p] * z["scale"]; s.m, s.C = z["mean"] + z["start_per_kg"] * z["tank_kg"][s.p], z["comp"]; s.kg = z["tank_kg"][s.p] * z["tank_share"].astype(float); s.w = np.diff(s.kg); assert list(z["lead_end"]) == [24, 25, 26]

    def __call__(s, u, e, price):
        """[17, 10] USD per kg in each piece of the tank, [17] USD for all modules warm instead of cold (mean over tank levels)"""
        q = min(max(price / 1000, 0), 5); j = min(int(q), 4); v = s.m + np.tensordot(s.c[u, :, e], s.C, 1); v = v[..., j] * (1 - q + j) + v[..., j + 1] * (q - j)
        return np.array([convex(a, s.w) for a in -np.diff(v[:, :, 2], axis=1) / s.w]), (v[:, :, 0] - v[:, :, 2]).mean(1).clip(0)


class Scen:
    def __init__(s, d, S, L, res, early, sh=None, tree="", dt=None):
        s.S, s.L, s.Ct = S, L, d.C_H2_kg; dt = np.ones(L) if dt is None else np.asarray(dt, float); s.dt = np.r_[dt[0], np.tile(dt[1:], S)];  Cb, N, INF = d.C_BESS_MWh, d.N_PEM, np.inf; B = 1 + S * (L - 1); Q = 5 if sh is None else len(sh); n = K * B + Q * S; s.B, s.Q, s.N = B, Q, N
        lo, up, c = np.zeros(n), np.full(n, INF), np.zeros(n); rr, cc, vv, rl, ru = [], [], [], [], []

        def row(e, l, u):
            rl.append(l); ru.append(u)
            for a, b in e: rr.append(len(rl) - 1); cc.append(a); vv.append(b)
            return len(rl) - 1
        s.power = np.zeros(B, "i4"); s.hour = np.r_[0, np.tile(np.arange(1, L), S)]; s.of = np.r_[-1, np.repeat(np.arange(S), L - 1)]
        for b in range(B):
            q = lambda v, k=b: K * k + ix[v]; t = s.hour[b]; p = None if t == 0 else 0 if t == 1 else b - 1
            up[q("ch")] = up[q("dis")] = O["c_rate"] * Cb; lo[q("E")], up[q("E")] = O["soc_min"] * Cb, O["soc_max"] * Cb; up[q("H")] = s.Ct; lo[q("mm")], up[q("mm")] = MLO, MUP
            h_ = dt[t]; c[q("uns")] = UNS * h_; c[q("h2")] = O["c_water_H2"] * h_; c[q("pem")] = O["c_tiebreak_PEM"] * h_; c[q("up")] = START; c[q("curt")] = early * (1 - t / L) * h_
            s.power[b] = row([(q("curt"), -1), (q("uns"), 1), (q("dis"), 1), (q("ch"), -1), (q("pem"), -1), (q("sb"), -O["f_sb_PEM"] * MW), (q("hin"), -O["SP_comp"] / 1000), (q("mm"), -O["SP_MeOH"] / 1000)], 0, 0)
            e = [(q("E"), 1), (q("ch"), -O["eta_ch"] * h_), (q("dis"), h_ / O["eta_dis"])]; h = [(q("H"), 1), (q("hin"), -h_), (q("hout"), h_)]; u = [(q("up"), 1), (q("on"), -1)]; m = [(q("mm"), 1)]
            if p is not None: e.append((q("E", p), -LOSS ** h_)); h.append((q("H", p), -1)); u += [(q("on", p), 1), (q("sb", p), 1)]; m.append((q("mm", p), -1))
            r = row(e, 0, 0), row(h, 0, 0), row(u, 0, INF), row(m, -RAMP * h_, RAMP * h_)
            if t == 0: s.first = r
            row([(q("on"), 1), (q("sb"), 1)], -INF, N); row([(q("pem"), 1), (q("on"), -O["f_min_PEM"] * MW)], 0, INF); row([(q("pem"), 1), (q("on"), -MW)], -INF, 0)
            for k in range(4): row([(q("h2"), 1), (q("pem"), -SL[k]), (q("on"), -IC[k] * MW)], -INF, 0)
            row([(q("h2"), 1), (q("hout"), 1), (q("mm"), -GA), (q("hin"), -1)], 0, 0)
        r1 = 1 - res; sh = np.array([res / 3, res * 2 / 3, r1 * .25, r1 * .35, r1 * .4]) * s.Ct if sh is None else sh; s.z = K * B + np.arange(Q * S); s.last = K * (np.arange(1, S + 1) * (L - 1))
        for k in range(S):
            z = K * B + Q * k + np.arange(Q); up[z] = sh; b = 1 + k * (L - 1) + L - 2; row([(int(a), 1) for a in z] + [(K * b + ix["H"], -1)], 0, 0); c[K * b + ix["E"]] = -60
        if tree:                                          # x of course k = x of course k + 1; switched on and off by the row bounds
            b = lambda k, t: K * (k * (L - 1) + t); s.eq = np.array([[[row([(b(k, t) + ix[v], 1), (b(k + 1, t) + ix[v], -1)], -INF, INF) for v in (("mm", "pem", "on", "sb", "ch", "dis", "H") if tree == "T" else ("mm", "on", "sb"))] for k in range(S - 1)] for t in range(1, NT + 1)], "i4")
        s.c = c; s.v0 = np.array([90., 40, 15, 11, 5]); A = coo_matrix((vv, (rr, cc)), shape=(len(rl), n)).tocsc(); lp = highspy.HighsLp()
        lp.num_col_, lp.num_row_, lp.col_cost_, lp.col_lower_, lp.col_upper_, lp.row_lower_, lp.row_upper_ = n, len(rl), c, lo, up, np.array(rl, float), np.array(ru, float)
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise; lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = A.indptr, A.indices, A.data
        s.h = highspy.Highs(); s.h.setOptionValue("output_flag", False); s.h.setOptionValue("threads", 1); s.h.passModel(lp); s.all = np.arange(n, dtype="i4"); s.ic = K * np.arange(B, dtype="i4") + ix["curt"]; s.im = K * np.arange(B) + ix["mm"]

    def share(s, J):
        """J [NT, S-1] True = the two neighbours share this hour"""
        q = np.repeat(np.where(J, 0., np.inf).ravel(), s.eq.shape[2]); s.h.changeRowsBounds(s.eq.size, s.eq.ravel(), -q, q)

    def solve(s, g0, G, w, st, price, V=None):
        """G [S, L-1] MW, w [S]"""
        h = s.h; c = s.c.copy(); c[s.im] = (CM - price / 1000) * s.dt; v = s.v0.copy(); v[2:] *= max(price / SHORT, .1); wb = np.r_[1., np.repeat(w, s.L - 1)]
        c[:K * s.B] *= np.repeat(wb, K); c[s.z] = -(w[:, None] * (v if V is None else V[0])).ravel()
        if V is not None: c[s.last + ix["on"]] -= w * V[1] / s.N; c[s.last + ix["sb"]] -= w * V[1] / s.N
        h.changeColsCost(len(c), s.all, c)
        g = np.r_[g0, G.ravel()]; h.changeRowsBounds(s.B, s.power, -g, -g); h.changeColsBounds(s.B, s.ic, np.zeros(s.B), g)
        E, H, m, on, sb = st; a, b, d, f = s.first
        h.changeRowBounds(a, LOSS * E, LOSS * E); h.changeRowBounds(b, H, H); h.changeRowBounds(d, -(on + sb), np.inf); h.changeRowBounds(f, m - RAMP, m + RAMP); h.run()
        ok = highspy.HighsModelStatus.kOptimal
        for sv in ("simplex", "ipm"):
            if h.getModelStatus() == ok: break
            h.clearSolver(); h.setOptionValue("solver", sv); h.run(); h.setOptionValue("solver", "choose")
        if h.getModelStatus() != ok: raise RuntimeError(str(h.getModelStatus()))
        x = h.getSolution(); return x.col_value[:K], -x.row_dual[b]


def own(y, i):
    """[runs, 8760]: production still to come from the start of the day, the cluster's table"""
    fn, name = os.environ["OWN"].split(":"); z = np.load(fn); k = 1 + next(j for j, f in enumerate(FOLDS) if y in f); F = z[f"{name}_{k}"][list(z["plants"]).index(i)].astype(float); return F[z[f"years_{k}"] != y][:, np.arange(8760) // 24]


def calm_load(m, m0, H, g, N):
    """batch 19 B1: the battery may only serve the lowest allowed load, so take the highest load up to m that needs no battery, else the ramp floor"""
    lo = max(m0 - plant.RAMP, plant.M_MIN); left = lambda x: g - plant.SP_M * x - (plant.minP_g_ge(GA * x - H, N) if GA * x > H else 0.)
    if left(m) >= 0 or m <= lo: return m
    return next((x for x in np.arange(m, lo, -10.) if left(x) >= 0), lo)


def hand(st, l, g, N, Cb, Ch, p, warm):
    """networks' battery rule and keep-warm choice around the LP's load m and electrolyser wish p -> the action of plant.step"""
    E, H, m0, on, sb = st; m = min(max(l[ix["mm"]], m0 - plant.RAMP, plant.M_MIN), m0 + plant.RAMP, plant.M_MAX); m = calm_load(m, m0, H, g, N) if os.environ.get("HAND") in ("3", "4") else m; gm = GA * m; need = gm - H; q = plant.minP_g_ge(need, N) if need > 0 else 0.; ava = g - plant.SP_M * m; left = ava - q; Ek = (1 - plant.LOSS) * E; bm = plant.CR * Cb
    b = min(max(left, 0), max(min(bm, (plant.SOC1 * Cb - Ek) / plant.ETA_CH), 0)) if left > 0 else -min(-left, max(min(bm, plant.ETA_DIS * (Ek - plant.SOC0 * Cb)), 0)); spare = max(left - max(b, 0), 0); wish = max(warm - plant.nof(p, N), 0); J = min((0., 3., N), key=lambda x: abs(x - wish)); k = min(J, N, np.floor(spare / .05 + 1e-6))
    p = max(min(p, plant.maxP_phi_le(max(ava - b, 0) - .05 * k, MW * N, gm, N)), q); return p / (MW * N), m, b / bm, k / N


def run(a):
    y, i, cfg, tab = a; _, res, cut, early, end, fix = (cfg.split(":") + ["", ""])[:6]; d = DES.loc[i]; tab = own(y, i) if os.environ.get("OWN") else tab; f = np.load(FC + f"f{y}.npz"); z = np.load(f"{SC}courses17_{PAT}_{y}_{d.course}.npz" if "course" in d else f"{SC}courses17_{PAT}_{y}.npz"); LONG = int(os.environ.get("LONG", 24)); BL = [1] * 24 + [3] * (8 if LONG == 48 else 16 * (LONG >= 72)) + [24] * 4 * (LONG == 168); g = f["w"] * d.C_wind_MW + f["p"] * d.C_PV_MW
    k = 0 if "course" in d else list(z["plants"]).index(i); W, P, q, ih = z["wind"][:, k] / 250., z["sun"][:, k] / 250., z["weight"], z["issue_hour"]; tol = float(end[1:]) * (d.C_wind_MW + d.C_PV_MW) if end[:1] in ("T", "U") else None; kind = end[:1] if tol is not None else ""; calm = [float(x) for x in end[1:].split("x")] if end[:1] == "C" else None; end = "" if tol is not None or calm else end; S, L = W.shape[1], 25 if end[:1] == "E" else len(BL); D47 = (z["wind_day4_7"][:, k] / 250. * d.C_wind_MW + z["sun_day4_7"][:, k] / 250. * d.C_PV_MW).astype(float) * float(cut) if LONG == 168 else None; pos = np.searchsorted(ih, np.arange(8760), "right") - 1; LV = Learned(y, i, q) if end[:1] == "E" else None; dp = d.copy(); dp["C_BESS_MWh"] = 0. if os.environ.get("HAND") in ("2", "4") else d.C_BESS_MWh; w = Scen(dp, S, L, float(res), float(early), None if not end else LV.w if LV else np.diff(sweep.EDGE) * d.C_H2_kg, kind, None if end[:1] == "E" else BL); SV = np.load(f"sv/{y}_{i}.npy") if end[:1] == "V" else None
    GP = (W * d.C_wind_MW + P * d.C_PV_MW).astype(float) * float(cut); QW = np.array(q[:, k] if q.ndim == 3 else np.repeat(q[None], len(ih), 0), float); COVER, HAND = os.environ.get("COVER"), os.environ.get("HAND")
    if COVER:
        n_ = GP.shape[2]; tr = g[(ih[:, None] + np.arange(1, n_ + 1)) % 8760]
        if COVER == "truth": j_ = ((GP[:, :, :24] - tr[:, None, :24]) ** 2).mean(2).argmin(1); GP[np.arange(len(ih)), j_] = tr
        else:
            e_ = GP[:, :, :24].sum(2); low = e_ < tr[:, :24].sum(1)[:, None]; low[np.arange(len(ih)), e_.argmax(1)] &= ~low.all(1); QW[low] = 0
    if calm: s48 = (f["M"][:, 24:30].clip(0, 1) * d.C_wind_MW + f["sunM"][:, 24:30].clip(0, 1) * d.C_PV_MW) @ np.array([6, 6, 6, 6, 12, 12.]) / 48; s48 = ((GP[:, :, 24:72] * QW[:, :, None]).sum(1) / QW.sum(1)[:, None]).mean(1)[np.maximum(pos, 0)] if os.environ.get("CALMSRC") == "courses" else s48; rs = np.clip(calm[0] * (1 - s48 / 2.45 / calm[1]), float(res), 1)
    net = fix in ("net", "net2"); fix = None if not fix or net else min(float(fix[2:]) * float(np.load(f"dual/{y}_{i}.npz")["pi"]), SHORT) if fix[:2] == "pi" else float(fix)
    N, Cb, Ch = float(d.N_PEM), d.C_BESS_MWh, d.C_H2_kg; st = (.5 * Cb, .75 * Ch, 1000., 0., N); H0 = st[1]; made = 0.; X = np.zeros((8760, 6)); Z = np.zeros((8761, 6)); Z[0] = (*st, 0.); shared = np.zeros(NT); t0 = time.time(); T = int(os.environ.get("HOURS", 8760))
    for t in range(T):
        u = max(pos[t], 0); v = slice(t - ih[u], t - ih[u] + L - 1); owed = 8760 + EXTRA - made - (st[1] - H0) / plant.GA / 1000 * net; price = 0. if owed <= 0 else SHORT if tab is None else SHORT * float((tab[:, t] < owed).mean())
        if fix is not None and price > 0: price = fix
        V = LV(u, t - ih[u], price) if LV else None
        if SV is not None:
            j = min(max(int(np.searchsorted(sweep.PR, price, "right")) - 1, 0), 4); a = (price - sweep.PR[j]) / (sweep.PR[j + 1] - sweep.PR[j]); n = min(t + L, 8760); a = SV[j, n] * (1 - a) + SV[j + 1, n] * a
            V = np.repeat((np.maximum(a, FLOOR) if end == "VR" else a)[None].astype(float), S, 0), np.zeros(S)
        if end == "ER": lo = np.interp((LV.kg[:-1] + LV.kg[1:]) / 2 / Ch, [0, .0333, .0334, .1, .1001], [90, 90, 40, 40, 0]); V = np.array([convex(np.maximum(a, lo), LV.w) for a in V[0]]), V[1]
        if LONG == 24: Gt = GP[u][:, v]
        else:                                             # leads after hour 72 (at most one hour of the last block) are left out of the block's mean
            o = t - ih[u]; h = GP[u]; Gt = np.c_[h[:, o:o + 23], np.stack([h[:, o + 23 + 3 * b:o + 26 + 3 * b].mean(1) for b in range(8 if LONG == 48 else 16)], 1)]
            if LONG == 168: Gt = np.c_[Gt, D47[u]]
        wt = QW[u] / QW[u].sum()
        if calm: r_ = rs[t]; q_ = 1 - r_; w.h.changeColsBounds(len(w.z), w.z.astype("i4"), np.zeros(len(w.z)), np.tile(np.array([r_ / 3, r_ * 2 / 3, q_ * .25, q_ * .35, q_ * .4]) * Ch, S))
        if tol is not None: o_, J, Gt = tree(Gt, wt, tol, kind == "T"); wt = wt[o_]; w.share(J); shared += np.r_[J.sum(1)]
        l, lam = w.solve(g[t], Gt, wt, st if HAND not in ("2", "4") else (0., *st[1:]), price, V); A = st[3] + st[4]; pem = l[ix["pem"]]; n = plant.nof(pem, N)
        warm = np.ceil(max(l[ix["on"]] + l[ix["sb"]], 0) - .05); c2 = (l[ix["ch"]] - l[ix["dis"]]) / (.3 * Cb); best = None
        if HAND and l[ix["curt"]] < 1e-6: pem = MW * N; n = N          # the LP uses every MW: so does the plant after the battery rule
        for p in ([pem] if n <= A else [pem, .25 * (A + 1) - 1e-3]):
            o = plant.step(*st, *(hand(st, l, g[t], N, Cb, Ch, p, warm) if HAND else (p / (MW * N), l[ix["mm"]], c2, max(warm - plant.nof(p, N), 0) / N)), g[t], N, Cb, Ch); c = o[11] + 2000 * o[8] + 128.75 * o[10] - lam * o[1] - price / 1000 * o[2]
            if best is None or c < best[0]: best = c, o
        o = best[1]; st = o[:5]; made += o[2] / 1000; Z[t + 1] = (*st, made); X[t] = o[11], o[8], o[10], o[2], o[1], o[6]
    if os.environ.get("STATES"): np.savez_compressed(f"{os.environ['STATES']}/states_{y}_{i}.npz", battery_MWh=Z[:, 0], tank_kg=Z[:, 1], load_kg_h=Z[:, 2], modules_on=Z[:, 3], modules_standby=Z[:, 4], made_t=Z[:, 5], cost_usd=X[:, 0] + 2000 * X[:, 1] + 128.75 * X[:, 2], unserved_MWh=X[:, 1], cold_starts=X[:, 2], plant_power_MW=g)
    s = X.sum(0); r = dict(zip(("running", "shortage", "unserved", "coldstart"), plant.settle(s[0], s[1], s[2], made, st[1] - H0)))
    r = dict(cfg=cfg, table=tab is not None, y=y, plant=i, cost=sum(r.values()), **r, short_t=r["shortage"] * 8760 / SHORT, uns_MWh=s[1], cold_starts=s[2], made=made, empty_h=int((X[:, 4] < .01 * Ch).sum()), end_tank=st[1] / Ch, groups=" ".join(f"{S - x / T:.1f}" for x in shared), ms_per_decision=(time.time() - t0) / T * 1000)
    return r, (X[:, 3] / 1000).astype("f4")


if __name__ == "__main__":
    out, cfg, plants = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")]; years = YEARS if sys.argv[4] == "all" else [int(x) for x in sys.argv[4].split(",")]
    M = np.load(sys.argv[5]) if len(sys.argv) > 5 else None; J = [(y, i, cfg, None if M is None else tables(M, cfg, y, i)) for y in years for i in plants]; Z = []
    old = pd.read_csv(out) if os.path.exists(out) else pd.DataFrame(); done = set() if old.empty else set(zip(old.y, old.plant)); J = [j for j in J if (j[0], j[1]) not in done]; part = out[:-4] + "_made/"; os.makedirs(part, exist_ok=True)      # a stopped run goes on where it was
    with Pool(int(os.environ.get("RL_CPU", 4))) as p:
        for r, m in p.imap_unordered(run, J, chunksize=1):
            Z.append(r); pd.concat([old, pd.DataFrame(Z)]).to_csv(out + ".tmp", index=False); os.replace(out + ".tmp", out); np.save(f"{part}{r['y']}_{r['plant']}.npy", m); print(r["y"], r["plant"], round(r["cost"], 1), round(r["ms_per_decision"], 1), flush=True)
    D = pd.read_csv(out); open(out[:-4] + ".done", "w").write(str(len(D))); print(D[["cost", "running", "shortage", "unserved", "coldstart"]].mean().round(1).to_dict())
