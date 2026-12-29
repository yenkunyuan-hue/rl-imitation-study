"""Rolling LP for the off-grid plant: the equations of offgrid_design_gamspy.solve_offgrid (capacities fixed,
module commitment relaxed) on a moving window, solved every hour with HiGHS. Only the first hour is executed,
in an hourly plant simulator with whole modules.

usage: rolling_lp.py OUT.csv CONFIG[,CONFIG...] PLANTS [YEARS] [PRICE_TABLE_RUNS]
CONFIG = forecast:horizon_h:scale_of_tank_value   e.g. own:24:1.5
"""
import json, os, sys, time
from multiprocessing import Pool
import highspy, numpy as np, pandas as pd
from scipy.sparse import coo_matrix

DATA = os.environ.get("RL_DATA", "work/milp/RL1_MILP_dataset/"); FC = os.environ.get("RL_FC", "work/rl2/")
P = json.load(open(DATA + "params.json")); O = P["operating"]; DES = pd.read_csv(os.environ.get("DESIGNS") or DATA + "designs.csv").set_index("design_id")
SL, IC = P["pem_curve_segments"]["slope_kg_per_MWh"], P["pem_curve_segments"]["intercept_kg_per_h_per_MW_on"]
MW, GA, UNS, SHORT = P["case"]["M_PEM_MW"], O["gamma_H2"], P["case"]["c_unserved"], O["c_short_MeOH"]
START = O["c_cold_start_PEM"] * MW; CM = O["c_CO2_feed"] * O["gamma_CO2"] / 1000; LOSS = 1 - O["loss_BESS"]
MLO, MUP, RAMP = 250.0, 1250.0, 625.0
SHARE, VALUE = np.array([.05, .10, .20, .30, .35]), np.array([61, 23, 15, 11, 5.])   # USD/kg H2 by tank fill class
FOLDS = [[2005, 2009, 2013, 2018], [2008, 2012, 2016, 2020], [2007, 2011, 2019], [2006, 2010, 2017]]
YEARS = sorted(sum(FOLDS, [])); STEPS = {24: [1] * 24, 72: [1] * 24 + [6] * 4 + [12] * 2, 168: [1] * 24 + [6] * 4 + [12] * 2 + [24] * 4}
V = "curt uns ch dis E pem hin hout H mm on sb up h2".split(); K = len(V); ix = {v: i for i, v in enumerate(V)}


class Window:
    def __init__(s, d, steps, scale):
        s.L, s.scale = len(steps), scale; s.Ct = d.C_H2_kg; Cb, N, INF = d.C_BESS_MWh, d.N_PEM, np.inf
        n = K * s.L + 5; lo, up, c = np.zeros(n), np.full(n, INF), np.zeros(n); q = lambda v, t: K * t + ix[v]
        rr, cc, vv, rl, ru = [], [], [], [], []

        def row(e, l, u):
            rl.append(l); ru.append(u)
            for a, b in e: rr.append(len(rl) - 1); cc.append(a); vv.append(b)
            return len(rl) - 1

        s.power = []
        for t, dt in enumerate(steps):
            up[q("ch", t)] = up[q("dis", t)] = O["c_rate"] * Cb; lo[q("E", t)], up[q("E", t)] = O["soc_min"] * Cb, O["soc_max"] * Cb
            up[q("H", t)] = s.Ct; lo[q("mm", t)], up[q("mm", t)] = MLO, MUP
            c[q("uns", t)] = UNS * dt; c[q("h2", t)] = O["c_water_H2"] * dt; c[q("mm", t)] = CM * dt; c[q("pem", t)] = O["c_tiebreak_PEM"] * dt; c[q("up", t)] = START
            s.power.append(row([(q("curt", t), -1), (q("uns", t), 1), (q("dis", t), 1), (q("ch", t), -1), (q("pem", t), -1), (q("sb", t), -O["f_sb_PEM"] * MW),
                                (q("hin", t), -O["SP_comp"] / 1000), (q("mm", t), -O["SP_MeOH"] / 1000)], 0, 0))
            e = [(q("E", t), 1), (q("ch", t), -O["eta_ch"] * dt), (q("dis", t), dt / O["eta_dis"])]; h = [(q("H", t), 1), (q("hin", t), -dt), (q("hout", t), dt)]
            u = [(q("up", t), 1), (q("on", t), -1)]; m = [(q("mm", t), 1)]
            if t:
                e.append((q("E", t - 1), -LOSS ** dt)); h.append((q("H", t - 1), -1)); u += [(q("on", t - 1), 1), (q("sb", t - 1), 1)]; m.append((q("mm", t - 1), -1))
            r = row(e, 0, 0), row(h, 0, 0), row(u, 0, INF), row(m, -RAMP * dt, RAMP * dt)
            if t == 0: s.first = r
            row([(q("on", t), 1), (q("sb", t), 1)], -INF, N); row([(q("pem", t), 1), (q("on", t), -O["f_min_PEM"] * MW)], 0, INF); row([(q("pem", t), 1), (q("on", t), -MW)], -INF, 0)
            for k in range(4): row([(q("h2", t), 1), (q("pem", t), -SL[k]), (q("on", t), -IC[k] * MW)], -INF, 0)
            row([(q("h2", t), 1), (q("hout", t), 1), (q("mm", t), -GA), (q("hin", t), -1)], 0, 0)
        s.z = np.arange(K * s.L, n); up[s.z] = SHARE * s.Ct; row([(int(a), 1) for a in s.z] + [(q("H", s.L - 1), -1)], 0, 0); c[q("E", s.L - 1)] = -60
        A = coo_matrix((vv, (rr, cc)), shape=(len(rl), n)).tocsc(); lp = highspy.HighsLp()
        lp.num_col_, lp.num_row_, lp.col_cost_, lp.col_lower_, lp.col_upper_, lp.row_lower_, lp.row_upper_ = n, len(rl), c, lo, up, np.array(rl, float), np.array(ru, float)
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise; lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = A.indptr, A.indices, A.data
        s.h = highspy.Highs(); s.h.setOptionValue("output_flag", False); s.h.setOptionValue("threads", 1); s.h.passModel(lp)
        s.dt = np.array(steps, float); s.im = np.array([q("mm", t) for t in range(s.L)], "i4"); s.ic = np.array([q("curt", t) for t in range(s.L)], "i4"); s.price = None

    def solve(s, g, st, price):
        h = s.h
        if price != s.price:
            v = VALUE * s.scale; v[2:] *= max(price / SHORT, .1); s.price = price
            h.changeColsCost(s.L, s.im, (CM - price / 1000) * s.dt); h.changeColsCost(5, s.z.astype("i4"), -v)
        for t in range(s.L): h.changeRowBounds(int(s.power[t]), -g[t], -g[t]); h.changeColBounds(int(s.ic[t]), 0, g[t])
        E, H, on, sb, mm = st; a, b, d, f = s.first
        h.changeRowBounds(a, LOSS * E, LOSS * E); h.changeRowBounds(b, H, H); h.changeRowBounds(d, -(on + sb), np.inf); h.changeRowBounds(f, mm - RAMP, mm + RAMP); h.run()
        ok = highspy.HighsModelStatus.kOptimal
        for sv in ("simplex", "ipm"):
            if h.getModelStatus() == ok: break
            h.clearSolver(); h.setOptionValue("solver", sv); h.run(); h.setOptionValue("solver", "choose")
        if h.getModelStatus() != ok: raise RuntimeError(str(h.getModelStatus()))
        return h.getSolution().col_value[:K]


def h2(p, n): return max(min(SL[k] * p + IC[k] * MW * n for k in range(4)), 0) if n else 0.


def step(l, g, st, d):
    """One hour of the real plant with whole modules. A tank that would run empty or over changes the plan, unserved energy is the last resort."""
    E, H, on0, sb0, m0 = st; N, Ct, Cb = int(d.N_PEM), d.C_H2_kg, d.C_BESS_MWh; want = l[ix["on"]]
    non = lambda p: int(min(max(np.ceil(want - .05), np.ceil(p / MW - 1e-6)), np.floor(p / (O["f_min_PEM"] * MW) + 1e-6), N))
    lo = max(MLO, m0 - RAMP); mm = min(max(l[ix["mm"]], lo), MUP, m0 + RAMP); p = min(l[ix["pem"]], N * MW); n = non(p); p = p if n else 0.; h = h2(p, n)
    if H + h - GA * mm < 0: mm = max(lo, (H + h) / GA)
    if H + h - GA * mm < -1e-9:
        a, b = p, N * MW
        for _ in range(30):
            c = (a + b) / 2; a, b = (a, c) if H + h2(c, non(c)) - GA * mm >= 0 else (c, b)
        p = b; n = non(p); h = h2(p, n)
    if H + h - GA * mm > Ct:
        a, b = 0., p
        for _ in range(30):
            c = (a + b) / 2; a, b = (a, c) if H + h2(c, non(c)) - GA * mm > Ct else (c, b)
        p = a; n = non(p); p = p if n else 0.; h = h2(p, n)
    H1 = min(max(H + h - GA * mm, 0), Ct); hin = max(H1 - H, 0); sb = min(N - n, int(np.ceil(max(l[ix["on"]] + l[ix["sb"]] - n, 0) - .05))); up = max(0, n - on0 - sb0)
    net = g - (p + O["f_sb_PEM"] * MW * sb + O["SP_comp"] / 1000 * hin + O["SP_MeOH"] / 1000 * mm); E *= LOSS; uns = 0.
    if net >= 0: E += O["eta_ch"] * min(net, O["c_rate"] * Cb, max(O["soc_max"] * Cb - E, 0) / O["eta_ch"])
    else: x = min(-net, O["c_rate"] * Cb, max(E - O["soc_min"] * Cb, 0) * O["eta_dis"]); E -= x / O["eta_dis"]; uns = -net - x
    return [E, H1, n, sb, mm], (h, mm, p, uns, up, H1)


def run(a):
    y, i, cfg, tab = a; name, H, scale = cfg.split(":"); d = DES.loc[i]; f = np.load(FC + f"f{y}.npz"); w = Window(d, STEPS[int(H)], float(scale)); L = w.L
    sun = f["sun_true"] if name == "true" else f["sun"]; G = (f[name][:, :L] * d.C_wind_MW + sun[:, :L] * d.C_PV_MW).astype(float); g = f["w"] * d.C_wind_MW + f["p"] * d.C_PV_MW; G = np.maximum(G, 0); G = np.maximum(G, 0); G[:, 0] = g
    st = [.5 * d.C_BESS_MWh, .75 * d.C_H2_kg, int(d.N_PEM), 0, 1000.]; H0 = st[1]; made = 0.; X = np.zeros((8760, 6)); t0 = time.time()
    for t in range(8760):
        owed = 8760 - made
        price = 0. if owed <= 0 else SHORT if tab is None else SHORT * float((tab[:, t] < owed).mean())
        st, X[t] = step(w.solve(G[t], st, price), g[t], st, d); made += st[4] / 1000
    s = X.sum(0); back = (H0 - st[1]) / GA / 1000; miss = max(8760 - made, 0); sh = max(8760 - made + back, 0)
    runc = (O["c_water_H2"] * s[0] + CM * s[1] + O["c_tiebreak_PEM"] * s[2]) / 8760; settle = 97 * (back - (sh - miss)) / 8760
    r = dict(cfg=cfg, table=tab is not None, y=y, plant=i, running=runc + settle, shortage=SHORT * sh / 8760, unserved=UNS * s[3] / 8760, coldstart=START * s[4] / 8760,
             short_t=sh, uns_MWh=s[3], cold_starts=s[4], empty_h=int((X[:, 5] < .01 * d.C_H2_kg).sum()), end_tank=st[1] / d.C_H2_kg, ms_per_decision=(time.time() - t0) / 8.76)
    r["cost"] = r["running"] + r["shortage"] + r["unserved"] + r["coldstart"]
    return r, X[:, 1].astype("f4") / 1000


if __name__ == "__main__":
    out, cfgs, plants = sys.argv[1], sys.argv[2].split(","), [int(x) for x in sys.argv[3].split(",")]
    years = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 and sys.argv[4] != "all" else YEARS; tables = np.load(sys.argv[5]) if len(sys.argv) > 5 else None
    J = []
    for c in cfgs:
        for y in years:
            for i in plants:
                tab = None
                if tables is not None:                      # production still to come, from the runs of the other folds
                    fold = next(f for f in FOLDS if y in f); m = np.array([tables[f"{c}|{v}|{i}"] for v in YEARS if v not in fold], float); tab = m[:, ::-1].cumsum(1)[:, ::-1]
                J.append((y, i, c, tab))
    with Pool(int(os.environ.get("RL_CPU", 4))) as p: R = list(p.imap(run, J, chunksize=1))
    D = pd.DataFrame([r for r, _ in R]); D.to_csv(out, index=False); np.savez_compressed(out[:-4] + "_made.npz", **{f"{r['cfg']}|{r['y']}|{r['plant']}": m for r, m in R})
    print(D.groupby("cfg")[["cost", "running", "shortage", "unserved", "coldstart", "short_t", "uns_MWh", "cold_starts", "empty_h", "ms_per_decision"]].mean().round(1).to_string())
