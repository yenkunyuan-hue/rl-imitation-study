"""Rolling LP scored in the cluster's plant (plant.py). Equations of solve_offgrid on a moving window, solved every hour, first hour executed.
CONFIG = forecast:horizon_h:reserve:haircut:early   reserve = share of the tank whose hydrogen at the end of the window is worth more than methanol now;
the rest is worth 15 / 11 / 5 USD/kg x (tonne price / 5000); every forecast hour is multiplied by haircut.
early = small cost of curtailment in USD/MWh, falling linearly to 0 at the end of the window: breaks ties in favour of making hydrogen now, not later.
END (6th field, optional): table (default) | V = real-future value of hydrogen at the window's end by tank level (sweep.py, at the current tonne price) | VA = usable: mean of V over the years of the other folds, same season (+-10 days) and hour | VR, VAR = V, VA with the 10% reserve of the table kept | dual = the full-year LP's shadow price
of that hour, one number for the whole tank | dualp = the same, with the LP's own tonne price too. V, dual, dualp are upper-bound diagnostics, not usable methods.
CxB (e.g. C.5x6) = table with the reserve set every hour to clip(C (1 - s / B), reserve, 1), s = predicted mean plant power of hours 24-72 / 2.45 MW.
forecast W = the 9 window means are true; N = only those up to 24 h, R = only those after 24 h.
forecast T3, T6, T12 = truth for the first hours, then M (haircut on the M part only).
TAB = CONFIG whose first pass gives the tonne price (default: the same CONFIG).
NETP=1 in the environment: the saved tonnes include the change of hydrogen in the tank (for the net tonnes owed in scen.py).
usage: roll4.py OUT.csv CONFIG[,CONFIG...] PLANTS YEARS|all [MADE.npz of a first pass]"""
import os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd
import plant, sweep, rolling_lp as R
from rolling_lp import Window, STEPS, DES, FC, FOLDS, YEARS, VALUE, SHORT, CM, LOSS, RAMP, K, ix, MW
FC = os.environ.get("FCDIR", FC)               # folder of the forecast files (clean_mean.py writes one per course family)
STEPS = {**STEPS, 48: [1] * 48, 72: [1] * 72, 168: [1] * 72 + [6] * 16}   # hourly to 72 h, then 6-h blocks


EXTRA = float(os.environ.get("EXTRA", 0))        # year-end rule: aim at 8760 + EXTRA tonnes in the price of a tonne
ENDV = np.array([float(x) for x in os.environ.get("ENDV", "90,40,15,11,5").split(",")])          # value of hydrogen at the end of the window, USD/kg, five tank classes (batch 34: refitted on 1982-2004)
FLOOR = np.r_[90., 65, 40, np.zeros(7)]          # VR: the same 10% reserve as in the table, on top of V


class Win(Window):
    def __init__(s, d, steps, res, early):
        super().__init__(d, steps, 1.); q = 1 - res; sh = np.array([res / 3, res * 2 / 3, q * .25, q * .35, q * .4]) * s.Ct; s.h.changeColsBounds(5, s.z.astype('i4'), np.zeros(5), sh)
        s.pw = np.array(s.power, 'i4'); s.zero = np.zeros(len(steps)); s.v0 = ENDV.copy(); s.h.changeColsCost(s.L, s.ic, early * (1 - np.arange(s.L) / s.L) * s.dt)

    def curve(s, d):                                                     # ten tank segments whose values are set every hour
        n = s.h.getNumCol(); s.h.changeColsBounds(5, s.z.astype('i4'), np.zeros(5), np.zeros(5)); r = s.h.getNumRow() - 1
        for a, b in zip(sweep.EDGE[:-1], sweep.EDGE[1:]): s.h.addCol(0., 0., (b - a) * s.Ct, 1, np.array([r], 'i4'), np.array([1.]))
        s.z10 = np.arange(n, n + 10).astype('i4')

    def solve(s, g, st, price):
        h = s.h
        if price != s.price:
            v = s.v0.copy(); v[2:] *= max(price / SHORT, .1); s.price = price
            h.changeColsCost(s.L, s.im, (CM - price / 1000) * s.dt); h.changeColsCost(5, s.z.astype("i4"), -v)
        if s.end is not None: h.changeColsCost(10, s.z10, -s.end.astype(float))
        h.changeRowsBounds(s.L, s.pw, -g, -g); h.changeColsBounds(s.L, s.ic, s.zero, g)
        E, H, m, on, sb = st; a, b, d, f = s.first
        h.changeRowBounds(a, LOSS * E, LOSS * E); h.changeRowBounds(b, H, H); h.changeRowBounds(d, -(on + sb), np.inf); h.changeRowBounds(f, m - RAMP, m + RAMP); h.run()
        ok = R.highspy.HighsModelStatus.kOptimal
        for sv in ("simplex", "ipm"):
            if h.getModelStatus() == ok: break
            h.clearSolver(); h.setOptionValue("solver", sv); h.run(); h.setOptionValue("solver", "choose")
        if h.getModelStatus() != ok: raise RuntimeError(str(h.getModelStatus()))
        x = h.getSolution(); return x.col_value[:K], -x.row_dual[b]


def run(a):
    y, i, cfg, tab = a; name, H, res, cut, early, end = (cfg + ":table").split(":")[:6]; d = DES.loc[i]; f = np.load(FC + f"f{y}.npz"); w = Win(d, STEPS[int(H)], float(res), float(early)); L = w.L
    sun = f[{"true": "sun_true", "M": "sunM", "H": "sunH", "J": "sunJ", "I": "sunI", "W": "sunW", "N": "sunN", "R": "sunR"}.get(name if name[0] != "T" else "M", "sun")]; fc = f[name if name[0] != "T" else "M"]; G = (fc[:, :L].clip(0, 1) * d.C_wind_MW + sun[:, :L].clip(0, 1) * d.C_PV_MW).astype(float) * (float(cut) if name[0] != "T" else 1.); g = f["w"] * d.C_wind_MW + f["p"] * d.C_PV_MW; G[:, 0] = g
    if name == "true" and int(H) > 24: q = np.r_[0, np.cumsum(g[np.arange(8760 + 200) % 8760])]; e = np.r_[0, np.cumsum(STEPS[int(H)])]; G = (q[np.arange(8760)[:, None] + e[1:]] - q[np.arange(8760)[:, None] + e[:-1]]) / np.diff(e); G[:, 0] = g
    if name[0] == "T": n = int(name[1:]) + 1; G[:, n:] *= float(cut); G[:, 1:n] = f["true"][:, 1:n] * d.C_wind_MW + f["sun_true"][:, 1:n] * d.C_PV_MW
    res_t = None
    if end[0] == "C": A, B = [float(x) for x in end[1:].split("x")]; b48 = (f[name][:, 24:30].clip(0, 1) * d.C_wind_MW + f["sun" + name if name in "WNR" else "sunM" if name in "MHJI" else "sun"][:, 24:30].clip(0, 1) * d.C_PV_MW) @ np.array([6, 6, 6, 6, 12, 12.]) / 48; res_t = np.clip(A * (1 - b48 / 2.45 / B), float(res), 1); end = "table"
    w.end = None; hz = min(int(H), sum(STEPS[int(H)]))
    if end != "table":
        w.curve(d)
        if end in ("V", "VR", "VA", "VAR"):
            c = f"work/roll/sv/{y}_{i}.npy"
            if not os.path.exists(c): np.save(c, sweep.slopes(g, float(d.N_PEM), d.C_H2_kg))
            SV = np.load(c)
            if end in ("VA", "VAR"):
                o = [np.load(f"work/roll/sv/{v}_{i}.npy")[:, :8760] for v in YEARS if v not in next(q for q in FOLDS if y in q)]; m = np.mean(o, 0).reshape(6, 365, 24, 10)
                m = np.mean([np.roll(m, k, 1) for k in range(-10, 11)], 0).reshape(6, 8760, 10); SV = np.concatenate([m, m[:, -1:]], 1)
        else: du = np.load(f"work/roll/dual/{y}_{i}.npz")
    N, Cb, Ch = float(d.N_PEM), d.C_BESS_MWh, d.C_H2_kg; st = (.5 * Cb, .75 * Ch, 1000., 0., N); H0 = st[1]; made = 0.; X = np.zeros((8760, 6)); Z = np.zeros((8761, 6)); Z[0] = (*st, 0.); t0 = time.time()
    for t in range(8760):
        owed = 8760 + EXTRA - made; price = 0. if owed <= 0 else SHORT if tab is None else SHORT * float((tab[:, t] < owed).mean())
        u = min(t + hz, 8760)
        if end in ("V", "VR", "VA", "VAR"): k = min(max(int(np.searchsorted(sweep.PR, price, "right")) - 1, 0), 4); q = (price - sweep.PR[k]) / (sweep.PR[k + 1] - sweep.PR[k]); w.end = SV[k, u] * (1 - q) + SV[k + 1, u] * q; w.end = np.maximum(w.end, FLOOR) if end[-1] == 'R' else w.end
        elif end.startswith("dual"): w.end = np.full(10, max(float(du["lam"][u - 1]), 0)); price = float(du["pi"]) if end == "dualp" else price
        if res_t is not None: r_ = res_t[t]; q_ = 1 - r_; w.h.changeColsBounds(5, w.z.astype('i4'), np.zeros(5), np.array([r_ / 3, r_ * 2 / 3, q_ * .25, q_ * .35, q_ * .4]) * w.Ct)
        l, lam = w.solve(G[t], st, price); A = st[3] + st[4]; pem = l[ix["pem"]]; n = plant.nof(pem, N)
        warm = np.ceil(max(l[ix["on"]] + l[ix["sb"]], 0) - .05); c2 = (l[ix["ch"]] - l[ix["dis"]]) / (.3 * Cb); best = None
        for p in ([pem] if n <= A else [pem, .25 * (A + 1) - 1e-3]):         # with / without cold starts, compared with the LP's own value of hydrogen
            o = plant.step(*st, p / (MW * N), l[ix["mm"]], c2, max(warm - plant.nof(p, N), 0) / N, g[t], N, Cb, Ch)
            c = o[11] + 2000 * o[8] + 128.75 * o[10] - lam * o[1] - price / 1000 * o[2]
            if best is None or c < best[0]: best = c, o
        o = best[1]; st = o[:5]; made += o[2] / 1000; Z[t + 1] = (*st, made); X[t] = o[11], o[8], o[10], o[2], o[1], o[6]
    if os.environ.get("STATES"): np.savez_compressed(f"{os.environ['STATES']}/states_{y}_{i}.npz", battery_MWh=Z[:, 0], tank_kg=Z[:, 1], load_kg_h=Z[:, 2], modules_on=Z[:, 3], modules_standby=Z[:, 4], made_t=Z[:, 5], cost_usd=X[:, 0] + 2000 * X[:, 1] + 128.75 * X[:, 2], unserved_MWh=X[:, 1], cold_starts=X[:, 2], plant_power_MW=g)
    s = X.sum(0); r = dict(zip(("running", "shortage", "unserved", "coldstart"), plant.settle(s[0], s[1], s[2], made, st[1] - H0)))
    r = dict(cfg=cfg, table=tab is not None, y=y, plant=i, cost=sum(r.values()), **r, short_t=r["shortage"] * 8760 / SHORT, uns_MWh=s[1], cold_starts=s[2], made=made, empty_h=int((X[:, 4] < .01 * Ch).sum()), end_tank=st[1] / Ch, ms_per_decision=(time.time() - t0) / 8.76)
    return r, (X[:, 3] / 1000 + (np.diff(np.r_[H0, X[:, 4]]) / plant.GA / 1000 if os.environ.get("NETP") else 0)).astype("f4")


def tables(M, c, y, i):
    m = np.array([M[f"{os.environ.get('TAB', c)}|{v}|{i}"] for v in ([int(q) for q in os.environ["TRAINY"].split(",") if not (os.environ.get("LEAVEOUT") and int(q) == y)] if os.environ.get("TRAINY") else [v for v in YEARS if v not in next(f for f in FOLDS if y in f)])], float); return m[:, ::-1].cumsum(1)[:, ::-1]


if __name__ == "__main__":
    out, cfgs, plants = sys.argv[1], sys.argv[2].split(","), [int(x) for x in sys.argv[3].split(",")]; years = YEARS if sys.argv[4] == "all" else [int(x) for x in sys.argv[4].split(",")]
    M = np.load(sys.argv[5]) if len(sys.argv) > 5 else None; J = [(y, i, c, None if M is None else tables(M, c, y, i)) for c in cfgs for y in years for i in plants]
    with Pool(int(os.environ.get("RL_CPU", 4))) as p: 
        Z = []
        for z in p.imap(run, J, chunksize=1):
            Z.append(z); n = len(years) * len(plants)
            if len(Z) % n == 0: print(z[0]["cfg"], round(np.mean([r["cost"] for r, _ in Z[-n:]]), 1), flush=True)
    D = pd.DataFrame([r for r, _ in Z]); D.to_csv(out, index=False); np.savez_compressed(out[:-4] + "_made.npz", **{f"{r['cfg']}|{r['y']}|{r['plant']}": m for r, m in Z})
    print(D.groupby("cfg")[["cost", "running", "shortage", "unserved", "coldstart", "short_t", "uns_MWh", "cold_starts", "empty_h", "ms_per_decision"]].mean().round(1).to_string())
