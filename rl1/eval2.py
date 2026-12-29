"""DESIGN2 section 7: one table per policy. val = real 2021-2023 x 31 plants, hard mode.
Main yardstick: ONE delivery per year, unserved at 2000 USD/MWh, month targets by the seasonal shares of the train labels.
Second: monthly settlement (out/eval/<name>.pt, r = 1.0). Extra column: annual cost with unserved at 10000 USD/MWh.
Worst month: month cost = (running + unserved + cold starts + 5000 x max(0, month target - month production)) / month target.

usage: python -m rl1.eval2 [--policies a,b,c] [--redo]
"""
import argparse
import time

import numpy as np
import torch

from . import params as P
from .store import Store
from .closed import Roll, make_actor
from .tables import EOUT, spearman

AOUT = P.ROOT / "out" / "eval_annual2"
BASE = ["F0_tb72_ctrl_s0", "D_w1_s0", "D2000_w1_s0", "Dequal_w1_s0", "D_w3_s0", "D_w5_s0", "A_truefuturemeans_ceiling_s0"]
YEAR = ["Dyear_s0", "F0year_s0", "Dyearfade_s0"]
DEF = (["F0_tb72_600", "F0_tb72_600_s1", "F0_tb72_600_s2"] + [b + suf for b in BASE for suf in ("", "_last", "_b10k")]
       + [b + suf for b in YEAR for suf in ["", "_last"] + [f"_u{u}" for u in range(50, 401, 50)]])
REQ = 8760.0 * P.D_MEOH / 1000.0


@torch.no_grad()
def run(st, actor, rows, share, rlo, rhi, mult=1.0, series=False, sbspare=False):
    """sbspare: standby switch put on top of the actor: idle modules stay on standby only as far as wind + PV power is left
    after methanol synthesis and electrolysis (same rule as in the tank rule, nothing tuned)."""
    B = len(rows); dev = st.dev
    roll = Roll(st, rows, torch.zeros_like(rows), st.n[rows], hard=True)
    n = st.n[rows].double(); req_y = n * P.D_MEOH / 1000.0
    midx = torch.full((B,), -1, dtype=torch.long, device=dev)
    tail = torch.flip(torch.cumsum(torch.flip(share, [0]), 0), [0])
    minload = torch.zeros(B, dtype=torch.bool, device=dev)
    rlog = torch.zeros(B, 12, device=dev, dtype=torch.float64)
    mcost = torch.zeros(B, 12, device=dev, dtype=torch.float64); mprod = torch.zeros_like(mcost)
    empty = torch.zeros(B, device=dev, dtype=torch.float64)
    Ch = st.caps64[rows, 4]
    z = torch.zeros(B, device=dev, dtype=torch.float64)
    bal = dict(e_pem=z.clone(), h2=z.clone(), curt=z.clone(), curt_ahead=z.clone(), curt_room=z.clone(), e_high=z.clone(), supply=z.clone(), uns_f0=z.clone(), uns_f1=z.clone(), uns_f5=z.clone(), vpow=z.clone(), vtank=z.clone(), m_min_h=z.clone(), m_max_h=z.clone())
    H0 = roll.s["H"].clone()
    clip = z.clone()
    ser = dict(fill=[], m=[], curt=[]) if series else None
    tic = time.time()
    for k in range(roll.T):
        t = roll.t(k)
        start = st.h_in_month[rows, t] == 0
        if start.any():
            midx = midx + start.long()
            mi = midx.clamp(0, 11)
            rem = req_y - roll.acc["m_MeOH"] / 1000.0
            raw = rem * share[mi] / tail[mi] / st.m_len[rows, t].double()
            if mult != 1.0:                         # month target x mult, never above what remains of the year
                raw = torch.minimum(mult * raw, rem / st.m_len[rows, t].double())
            r = raw.clamp(rlo, rhi)
            clip += (start & (raw > rhi)).double()
            roll.r = torch.where(start, r.to(roll.dt), roll.r)
            minload = torch.where(start, raw <= 0, minload)
            rlog[start, mi[start]] = r[start]
        actor.minload = minload
        a = actor(roll, k).clone()
        actor.minload = None
        a[:, 1] = torch.where(minload, torch.full_like(a[:, 1], P.M_MIN), a[:, 1])
        if sbspare:
            Cw, Cpv, Nn = st.caps64[rows, 0], st.caps64[rows, 1], st.caps64[rows, 2]
            pem = a[:, 0].double().clamp(0, 1) * P.M_PEM * Nn
            spare = (st.cf_wind[rows, t].double() * Cw + st.cf_pv[rows, t].double() * Cpv - P.SP_MEOH * a[:, 1].double() - pem).clamp(min=0)
            idle = (Nn - torch.ceil(pem / P.M_PEM - 1e-9)).clamp(min=0)
            a[:, 3] = torch.minimum(a[:, 3].double(), torch.minimum(idle, torch.floor(spare / (P.F_SB * P.M_PEM))) / Nn).to(a.dtype)
        i, _ = roll.step(k, a)
        mi = midx.clamp(0, 11)[:, None]
        mcost.scatter_add_(1, mi, (i["c_run"] + i["c_uns"] + i["c_cold"])[:, None]); mprod.scatter_add_(1, mi, i["m_MeOH"][:, None] / 1000.0)
        empty += (i["H_tank"] <= 1e-6 * Ch).double()
        if series:
            ser["fill"].append((i["H_tank"] / Ch).float().cpu()); ser["m"].append(i["m_MeOH"].float().cpu()); ser["curt"].append(i["P_curt"].float().cpu())
        ahead = roll.acc["m_MeOH"] / 1000.0 >= (k + 1) * P.D_MEOH / 1000.0
        bal["e_pem"] += i["P_PEM"]; bal["h2"] += i["m_H2"]; bal["curt"] += i["P_curt"]; bal["supply"] += i["supply"]
        bal["curt_ahead"] += i["P_curt"] * ahead; bal["curt_room"] += i["P_curt"] * (i["m_MeOH"] < P.M_MAX - 1.0)
        bal["e_high"] += i["P_PEM"] * (i["P_PEM"] > 0.8 * P.M_PEM * st.caps64[rows, 2])
        fl = i["H_tank"] / Ch                           # unserved MWh by the tank fill at the end of that hour: below 1 %, 1-5 %, above
        bal["uns_f0"] += i["P_uns"] * (fl < 0.01); bal["uns_f1"] += i["P_uns"] * ((fl >= 0.01) & (fl < 0.05)); bal["uns_f5"] += i["P_uns"] * (fl >= 0.05)
        bal["vpow"] += i["v_pow"]; bal["vtank"] += i["v_tank"]
        bal["m_min_h"] += (i["m_MeOH"] <= P.M_MIN + 0.5).double(); bal["m_max_h"] += (i["m_MeOH"] >= P.M_MAX - 0.5).double()      # corrections the simulator still had to make (0 = the actions were feasible)
    sec = time.time() - tic
    # time of one decision for one plant
    r1 = Roll(st, rows[:1], torch.zeros_like(rows[:1]), st.n[rows[:1]], hard=True)
    for _ in range(20): actor(r1, 0)
    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
    sync(); tic = time.time()
    for _ in range(200): actor(r1, 0)
    sync(); ms = (time.time() - tic) / 200 * 1000
    a = roll.acc
    sh = (req_y - a["m_MeOH"] / 1000.0).clamp(min=0)
    tgt = rlog * st.m_hours[rows].double()
    month = (mcost + P.C_SHORT * (tgt - mprod).clamp(min=0)) / tgt.clamp(min=1.0)
    extra = dict(series={q: torch.stack(v, 1) for q, v in ser.items()}) if series else {}
    return dict(**extra, clip_hi=(clip / 12.0).cpu(), rows=rows.cpu(), design=st.design[rows].cpu(), unseen=st.unseen[rows].cpu(), mode="season",
                run_usd_t=(a["c_run"] / req_y).cpu(), uns_usd_t=(a["c_uns"] / req_y).cpu(), cold_usd_t=(a["c_cold"] / req_y).cpu(),
                short_t=sh.cpu(), cost_usd_t=((a["c_run"] + a["c_uns"] + a["c_cold"] + P.C_SHORT * sh) / req_y).cpu(),
                meoh_t=(a["m_MeOH"] / 1000.0).cpu(), uns_mwh=a["P_uns"].cpu(), cold=a["n_up"].cpu(), curt_share=(a["P_curt"] / a["supply"]).cpu(),
                minfill=roll.minfill.cpu(), fixed_usd_t=(st.fixed[rows] / 8760.0).cpu(), r=rlog.float().cpu(), month_cost=month.cpu(), mprod=mprod.cpu(), dH=(roll.s["H"] - H0).cpu(), **{"bal_" + k: v.cpu() for k, v in bal.items()}, empty_h=empty.cpu(),
                sec_per_year=sec / B, ms_decision=ms)


def ann(o):
    if "mode" in o:
        return o["cost_usd_t"].double().numpy(), o["short_t"].double().numpy()
    sh = (REQ - o["meoh_t"].double()).clamp(min=0)
    return ((o["run_usd_t"] + o["uns_usd_t"] + o["cold_usd_t"]).double() + P.C_SHORT * sh / REQ).numpy(), sh.numpy()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--policies", default=",".join(DEF)); ap.add_argument("--redo", action="store_true"); ap.add_argument("--mult", type=float, default=1.0)
    ap.add_argument("--sb", action="store_true", help="standby switch on top of the policy (standby only with spare power)")
    ap.add_argument("--tune", default="", help="policy: tune the month-target multiplier on real train years")
    ap.add_argument("--before", action="store_true", help="tank and methanol load in the 48 h before long curtailment, against the LP label")
    a = ap.parse_args()
    dev = "cuda"; st = Store(dev)
    AOUT.mkdir(parents=True, exist_ok=True)
    va = torch.nonzero(st.is_val).flatten()
    prof = torch.load(P.ROOT / "out" / "eval_annual" / "_profile.pt")
    share, rlo, rhi = prof["share"].to(dev), prof["rlo"], prof["rhi"]
    if a.tune:
        return tune(st, a.tune, va, share, rlo, rhi, dev)
    lab = torch.load(EOUT / "label.pt", weights_only=False, map_location="cpu"); rule = torch.load(EOUT / "rule.pt", weights_only=False, map_location="cpu")
    labc, _ = ann(lab); rulec, _ = ann(rule)
    des, fx = lab["design"].numpy(), lab["fixed_usd_t"].numpy()
    bydes = lambda c: np.array([(c + fx)[des == d].mean() for d in np.unique(des)])
    ltot = bydes(labc); lrank = ltot.argsort().argsort() + 1; dlist = np.unique(des)
    print(f"reference, annual settlement: LP label {labc.mean():.1f} USD/t, simple rule {rulec.mean():.1f} USD/t (93 run-years)")
    # months by available energy: wind + PV energy of the month per hour, terciles over all val run-months; label production for comparison
    from .mtarget import month_prod
    lp = month_prod(st, va).double().cpu(); hrs = st.m_hours[va].double().cpu()
    sup = torch.zeros(len(va), 12, dtype=torch.float64)
    for k in range(12):
        L = int(st.m_hours[va, k].max()); ix = (st.m_start[va, k][:, None] + torch.arange(L, device=dev)[None]) % st.n[va][:, None]
        msk = torch.arange(L, device=dev)[None] < st.m_hours[va, k][:, None]
        sup[:, k] = ((st.cf_wind[va[:, None], ix] * st.caps[va, 0:1] + st.cf_pv[va[:, None], ix] * st.caps[va, 1:2]) * msk).sum(1).double().cpu()
    sup = sup / hrs
    q1, q2 = sup.quantile(1 / 3), sup.quantile(2 / 3)
    cls = (sup > q1).long() + (sup > q2).long()
    rate = lambda pr: [float((pr / hrs)[cls == c].mean()) for c in range(3)]
    print(f"production rate t/h in months poor / middle / rich in wind + PV energy (limits {q1:.1f}, {q2:.1f} MW mean supply): LP label {[round(x, 3) for x in rate(lp)]}")
    rich, bals, sers = {}, {}, {}
    hdr = ["policy", "annual", "seen", "unseen", "worst yr", "worst mo", "mean worst mo", "short t/y", "uns MWh", "empty h/y", "cold/y", "curt", "way", "rank corr", "pick", "true rank", "monthly", "at 10000", "ms/dec"]
    print(" | ".join(hdr))
    for what in a.policies.split(","):
        f = AOUT / (what + ("" if a.mult == 1.0 else f"__x{a.mult:g}") + ("__sb" if a.sb else "") + ".pt")
        if not (P.ROOT / "out" / "policy" / f"{what}.pt").exists():
            continue
        fs = AOUT / (f.stem + "__series.pt")
        if f.exists() and not a.redo and (fs.exists() or not a.before):
            o = torch.load(f, weights_only=False)
        else:
            actor, _ = make_actor(st, what, "none", dev)
            o = run(st, actor, va, share, rlo, rhi, a.mult, series=a.before, sbspare=a.sb)
            if a.before: torch.save(o.pop("series"), fs)
            torch.save(o, f)
        if a.before: sers[what] = torch.load(fs, weights_only=False)
        assert torch.equal(o["rows"], lab["rows"])
        c = o["cost_usd_t"].double().numpy(); un = o["unseen"].numpy(); tot = bydes(c); pick = int(tot.argmin())
        mo = EOUT / f"{what}.pt"
        monthly = torch.load(mo, weights_only=False, map_location="cpu")["cost_usd_t"].double().mean().item() if mo.exists() else float("nan")
        m = lambda k: o[k].double().mean().item()
        if "mprod" in o: rich[what] = rate(o["mprod"].double())
        if "bal_e_pem" in o: bals[what] = o
        print(f"{what:30s} | {c.mean():6.1f} | {c[~un].mean():6.1f} | {c[un].mean():6.1f} | {c.max():6.1f} | {o['month_cost'].max():7.1f} | {o['month_cost'].max(1).values.mean():7.1f} | {m('short_t'):6.1f} | {m('uns_mwh'):6.1f} | "
              f"{m('empty_h'):6.1f} | {m('cold'):6.1f} | {m('curt_share'):.3f} | {(rulec.mean() - c.mean()) / (rulec.mean() - labc.mean()):.3f} | {spearman(tot, ltot):.3f} | {int(dlist[pick]):2d} | {int(lrank[pick]):2d} | "
              f"{monthly:6.1f} | {c.mean() + 4.0 * m('uns_usd_t'):6.1f} | {o['ms_decision']:.2f} | update {torch.load(P.ROOT / 'out' / 'policy' / f'{what}.pt', map_location='cpu').get('step')}", flush=True)
    _tail(rich)
    missing(st, va, bals)
    if a.before: before(va, sers)


def tune(st, what, va, share, rlo, rhi, dev):
    """Month-target multiplier chosen on the REAL TRAIN years (the dataset's own plant of each real train run), annual score.
    Shown next to it, not used for the choice: 200 synthetic train runs (seed 0)."""
    from .data import load
    pk = load()
    real = torch.nonzero(pk["is_real"].to(dev) & ~st.is_val).flatten()
    syn = torch.nonzero(~pk["is_real"].to(dev) & ~st.is_val).flatten()
    syn = syn[torch.randperm(len(syn), generator=torch.Generator().manual_seed(0))[:200].to(dev)]
    rows = torch.cat([real, syn]); nr = len(real)
    actor, _ = make_actor(st, what, "none", dev)
    print(f"month-target multiplier for {what}: tuned on {nr} real train run-years (years {sorted(set(pk['source_year'][real.cpu()].tolist()))}); beside it {len(syn)} synthetic train run-years; trained range of the target {rlo:.3f}-{rhi:.3f} t/h")
    print("mult | real train: annual USD/t | shortage t | unserved MWh | empty h | cold | months clipped at the upper end || synthetic train: annual | shortage | unserved | empty h")
    res = {}
    for mult in (1.0, 1.1, 1.2, 1.3, 1.5, 2.0):
        o = run(st, actor, rows, share, rlo, rhi, mult)
        g = lambda k, sl: o[k].double()[sl].mean().item()
        R, S = slice(0, nr), slice(nr, None)
        res[mult] = g("cost_usd_t", R)
        print(f"{mult:4.1f} | {g('cost_usd_t', R):7.1f} | {g('short_t', R):6.1f} | {g('uns_mwh', R):6.1f} | {g('empty_h', R):6.1f} | {g('cold', R):6.1f} | {g('clip_hi', R):.2f} || "
              f"{g('cost_usd_t', S):7.1f} | {g('short_t', S):6.1f} | {g('uns_mwh', S):6.1f} | {g('empty_h', S):6.1f}", flush=True)
    best = min(res, key=res.get)
    print(f"chosen on real train years: {best}")
    for mult in sorted({best, 1.3}):
        f = AOUT / (f"{what}.pt" if mult == 1.0 else f"{what}__x{mult:g}.pt")
        o = torch.load(f, weights_only=False) if f.exists() else run(st, actor, va, share, rlo, rhi, mult)
        if not f.exists(): torch.save(o, f)
        m = lambda k: o[k].double().mean().item(); un = o["unseen"]
        print(f"VAL x{mult:g}{' (chosen)' if mult == best else ''}: annual {m('cost_usd_t'):.1f} USD/t (seen {o['cost_usd_t'][~un].mean():.1f} / unseen {o['cost_usd_t'][un].mean():.1f}) | shortage {m('short_t'):.1f} | unserved {m('uns_mwh'):.1f} | empty h {m('empty_h'):.1f} | cold {m('cold'):.1f}")


def before(va, sers, minlen=12, lead=48):
    """Long curtailment of the LP label = at least `minlen` consecutive hours in which the label curtails (> 0.01 MW).
    Tank fill and methanol load of label and policy in the `lead` hours before its start, at the same hours of the same run."""
    from .data import load
    pk = load(); r = va.cpu(); n = pk["n_hours"][r]
    Ch = pk["caps"][r, 4:5].float()
    lf = (pk["H_tank"][r].float() / Ch).numpy(); lm = pk["m_MeOH"][r].float().numpy(); lc = pk["P_curt"][r].float().numpy()
    ev = []
    for b in range(len(r)):
        c = lc[b, :int(n[b])] > 0.01
        d = np.diff(np.concatenate([[0], c.astype(np.int8), [0]])); st_, en = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
        ev += [(b, s0, e0) for s0, e0 in zip(st_, en) if e0 - s0 >= minlen and s0 >= lead]
    B = np.array([e[0] for e in ev]); S0 = np.array([e[1] for e in ev]); L = np.array([e[2] - e[1] for e in ev])
    offs = [-48, -36, -24, -12, -6, -1]
    win = S0[:, None] + np.arange(-lead, 0)[None]
    w24 = S0[:, None] + np.arange(0, 24)[None]; ok24 = w24 < n.numpy()[B][:, None]; w24 = np.minimum(w24, n.numpy()[B][:, None] - 1)
    print(f"\n48 h before long curtailment of the LP label (label curtails for >= {minlen} h in a row): {len(ev) / len(r):.1f} events per run-year, mean length {L.mean():.0f} h")
    print("who | tank fill at " + " / ".join(f"{o} h" for o in offs) + " | methanol load (share of maximum), mean of the 48 h before | hours at maximum load in the 48 h | curtailed in the 48 h before, MWh | curtailed in the first 24 h of the event, MWh | share of events with a fuller tank than the label at -24 h")
    def line(name, f, m, c):
        fl = [f[B, S0 + o].mean() for o in offs]
        print(f"{name:30s} | " + " / ".join(f"{x:.3f}" for x in fl) + f" | {m[B[:, None], win].mean() / P.M_MAX:.3f} | {(m[B[:, None], win] >= P.M_MAX - 1.0).sum(1).mean():.1f} | {c[B[:, None], win].sum(1).mean():.1f} | "
              f"{(c[B[:, None], w24] * ok24).sum(1).mean():.1f} | {(f[B, S0 - 24] > lf[B, S0 - 24] + 0.01).mean():.2f}")
    line("LP label", lf, lm, lc)
    for k, sr in sers.items():
        line(k, sr["fill"].numpy(), sr["m"].numpy(), sr["curt"].numpy())
    # second view: events of the POLICY with a full tank (it curtails for >= minlen h in a row with the tank at least 95 % full)
    print(f"\nlong curtailment of the POLICY with a full tank (>= {minlen} h in a row curtailing, tank >= 95 %): the 48 h before, policy and LP label at the same hours")
    print("policy | events per run-year | mean length h | curtailed in these events MWh/y (policy / label) | tank fill at -48 / -24 / -12 / -1 h: policy ; label | hours at maximum methanol load in the 48 h before: policy / label | hours of the 48 with methanol below maximum while the tank is above 50 %: policy")
    nn = n.numpy()
    for k, sr in sers.items():
        f, m, c = sr["fill"].numpy(), sr["m"].numpy(), sr["curt"].numpy()
        ev = []
        for b in range(len(r)):
            T = min(int(nn[b]), f.shape[1])
            cc = (c[b, :T] > 0.01) & (f[b, :T] >= 0.95)
            d = np.diff(np.concatenate([[0], cc.astype(np.int8), [0]])); s1, e1 = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
            ev += [(b, x, y) for x, y in zip(s1, e1) if y - x >= minlen and x >= lead]
        if not ev:
            print(f"{k:30s} | no events"); continue
        B = np.array([e[0] for e in ev]); S0 = np.array([e[1] for e in ev]); E0 = np.array([e[2] for e in ev])
        win = S0[:, None] + np.arange(-lead, 0)[None]
        cp = sum(c[b, x:y].sum() for b, x, y in ev) / len(r); cl = sum(lc[b, x:y].sum() for b, x, y in ev) / len(r)
        o4 = [-48, -24, -12, -1]
        print(f"{k:30s} | {len(ev) / len(r):.1f} | {(E0 - S0).mean():.0f} | {cp:.0f} / {cl:.0f} | " + " / ".join(f"{f[B, S0 + o].mean():.3f}" for o in o4) + " ; " + " / ".join(f"{lf[B, S0 + o].mean():.3f}" for o in o4)
              + f" | {(m[B[:, None], win] >= P.M_MAX - 1.0).sum(1).mean():.1f} / {(lm[B[:, None], win] >= P.M_MAX - 1.0).sum(1).mean():.1f} | {((m[B[:, None], win] < P.M_MAX - 1.0) & (f[B[:, None], win] > 0.5)).sum(1).mean():.1f}")


def missing(st, va, bals):
    """DESIGN3 1c: where are the tonnes the policy makes less than the LP label? Yearly sums per run, mean over the 93 val run-years."""
    from .data import load
    pk = load(); r = va.cpu(); n = pk["n_hours"][r]
    msk = (torch.arange(pk["P_PEM"].shape[1])[None] < n[:, None]).double()
    L = lambda k: (pk[k][r].double() * msk).sum(1)
    caps = pk["caps"][r]
    lab = dict(e=L("P_PEM"), h2=L("m_H2"), curt=L("P_curt"), uns=L("P_uns"), prod=L("m_MeOH") / 1000.0,
               dH=pk["H_tank"][r, n - 1].double() - pk["H_tank"][r, n - 1].double(),      # the label year is cyclic: the tank ends where it starts
               high=(pk["P_PEM"][r].double() * msk * (pk["P_PEM"][r].double() > 0.8 * P.M_PEM * caps[:, 2:3])).sum(1))
    g = 1000.0 * P.GAMMA
    print("\nwhere are the missing tonnes (LP label minus policy, t/y, mean of 93 val run-years)")
    print(f"LP label: production {lab['prod'].mean():.1f} t | electrolyser energy {lab['e'].mean():.0f} MWh | kg H2 per MWh {(lab['h2'] / lab['e']).mean():.3f} | curtailed {lab['curt'].mean():.0f} MWh | unserved bought {lab['uns'].mean():.1f} MWh | share of electrolyser energy above 80 % load {(lab['high'] / lab['e']).mean():.3f}")
    for k, o in bals.items():
        e, h2 = o["bal_e_pem"].double(), o["bal_h2"].double()
        eta_p, eta_l = h2 / e, lab["h2"] / lab["e"]
        tot = lab["prod"] - o["meoh_t"].double()
        eff = (eta_l - eta_p) * lab["e"] / g
        en = eta_p * (lab["e"] - e) / g
        curt = eta_p * (o["bal_curt"].double() - lab["curt"]) / g
        uns = eta_p * (lab["uns"] - o["uns_mwh"].double()) / g
        tank = o["dH"].double() / g
        print(f"{k:30s} missing {tot.mean():6.1f} t = efficiency {eff.mean():6.1f} + less energy into the electrolyser {en.mean():6.1f} (of it: more curtailment {curt.mean():6.1f}, less unserved power bought {uns.mean():6.1f}, "
              f"rest {(en - curt - uns).mean():6.1f}) + hydrogen left in the tank {tank.mean():6.1f} + rounding {(tot - eff - en - tank).mean():5.1f} | kg H2/MWh {eta_p.mean():.3f} | energy above 80 % load {(o['bal_e_high'].double() / e).mean():.3f} | "
              f"curtailed {o['bal_curt'].double().mean():.0f} MWh, of it while ahead of the yearly pro-rata line {(o['bal_curt_ahead'].double() / o['bal_curt'].double()).mean():.3f}, while methanol was below its maximum {(o['bal_curt_room'].double() / o['bal_curt'].double()).mean():.3f}")


def _tail(rich):
    print("\nproduction rate t/h in months poor / middle / rich in energy")
    for k, v in rich.items():
        print(f"{k:34s} {v[0]:.3f} / {v[1]:.3f} / {v[2]:.3f}")


if __name__ == "__main__":
    main()
