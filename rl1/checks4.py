"""DESIGN3 section 1a: a tank rule with two numbers, no network, no training.
  methanol load m = hydrogen above the reserve, used up in `tau` hours:  m = (H - rho * C_H2) / (tau * gamma), within 250..1250 kg/h and the ramp
  electrolyser = all power left after methanol synthesis; battery takes what is left / gives what is missing; idle modules on standby
  (as the simple rule of batch 1; tank-full curtailment and power shortage are handled by the hard mode).
Versions: "capped": while the year's production is at or ahead of the pro-rata line the load is at most 1000 kg/h;
          "free": no cap until the year's requirement is made (then minimum load).
rho in 0..30 %, tau in 6..48 h are tuned on the REAL TRAIN years only (each of the 31 plants on each real train year, annual score),
once for all plants and once per plant; val is then run once.
Annual score = (running + 2000 x unserved + cold starts + 5000 x max(0, requirement - production)) / requirement.

usage: python -m rl1.checks4
"""
import time
import torch

from . import params as P
from .data import load
from .sim import Sim
from .store import Store

RHO = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
TAU = [1.0, 2.0, 3.0, 4.0, 6.0, 9.0, 12.0, 18.0, 24.0, 48.0]
OUT = P.ROOT / "out" / "eval_annual2"


@torch.no_grad()
def rule_run(st, wrows, caps, rho, tau, capped, s0, powlim=False, sbsmart=False, diag=False):
    """powlim: methanol load limited in each hour to what wind + PV + battery discharge can power (never below the minimum load / the ramp).
    sbsmart: idle modules are kept on standby only as far as power is left after methanol synthesis and electrolysis."""
    dev = st.dev
    B = len(wrows)
    sim = Sim(caps, hard=True)
    Cw, Cpv, N, Cb, Ch = caps.unbind(1)
    n = st.n[wrows]; T = int(n.max())
    req = n.double() * P.D_MEOH / 1000.0
    s = {k: v.clone() for k, v in s0.items()}
    z = torch.zeros(B, device=dev, dtype=torch.float64)
    acc = {q: z.clone() for q in ("c_run", "c_uns", "c_cold", "P_uns", "n_up", "P_curt", "supply", "empty")}
    dg = {q: z.clone() for q in ("hours", "uns_empty", "syn", "sb", "pem", "comp", "bat", "supply", "m_above_min", "uns_m_above_min")}
    for k in range(T):
        active = k < n
        t = torch.full_like(n, k) % n
        cfw, cfp = st.cf_wind[wrows, t].double(), st.cf_pv[wrows, t].double()
        m = ((s["H"] - rho * Ch) / (tau * P.GAMMA)).clamp(P.M_MIN, P.M_MAX)
        if capped:
            m = torch.where(s["prod"] >= k * P.D_MEOH / 1000.0, m.clamp(max=P.D_MEOH), m)
        m = torch.where(s["prod"] >= req, torch.full_like(m, P.M_MIN), m)
        sup = cfw * Cw + cfp * Cpv
        if powlim:
            dis = torch.minimum(P.C_RATE * Cb, P.ETA_DIS * ((1 - P.LOSS) * s["E"] - P.SOC_MIN * Cb)).clamp(min=0)
            m = torch.minimum(m, (sup + dis) / P.SP_MEOH)
        m = torch.minimum(torch.maximum(m, s["m"] - P.RAMP), s["m"] + P.RAMP).clamp(P.M_MIN, P.M_MAX)
        left = sup - P.SP_MEOH * m
        pem = left.clamp(min=0); pem = torch.minimum(pem, P.M_PEM * N)
        bat = ((left - pem) / (P.C_RATE * Cb)).clamp(-1, 1)
        sbf = torch.ones_like(m)
        if sbsmart:
            idle = (N - torch.ceil(pem / P.M_PEM)).clamp(min=0)
            sbf = torch.minimum(idle, torch.floor((left - pem).clamp(min=0) / (P.F_SB * P.M_PEM))) / N
        s2, i = sim.step(s, torch.stack([pem / (P.M_PEM * N), m, bat, sbf], -1), cfw, cfp)
        if diag:
            u = (i["P_uns"] > 1e-6) & active
            ud = u.double()
            dg["hours"] += ud; dg["uns_empty"] += i["P_uns"] * ud * (i["H_tank"] <= 1e-6 * Ch)
            dg["syn"] += P.SP_MEOH * i["m_MeOH"] * ud; dg["sb"] += P.F_SB * P.M_PEM * i["n_sb"] * ud; dg["pem"] += i["P_PEM"] * ud; dg["comp"] += i["P_comp"] * ud
            dg["bat"] += (i["P_ch"] - i["P_dis"]) * ud; dg["supply"] += i["supply"] * ud
            dg["m_above_min"] += ud * (i["m_MeOH"] > P.M_MIN + 1.0); dg["uns_m_above_min"] += i["P_uns"] * ud * (i["m_MeOH"] > P.M_MIN + 1.0)
        s = {q: torch.where(active, s2[q], s[q]) for q in s2}
        w = active.double()
        for q in ("c_run", "c_uns", "c_cold", "P_uns", "n_up", "P_curt", "supply"):
            acc[q] += i[q] * w
        acc["empty"] += (i["H_tank"] <= 1e-6 * Ch).double() * w
    sh = (req - s["prod"]).clamp(min=0)
    return dict(cost=(acc["c_run"] + acc["c_uns"] + acc["c_cold"] + P.C_SHORT * sh) / req, short=sh, uns=acc["P_uns"], cold=acc["n_up"], empty=acc["empty"],
                curt=acc["P_curt"] / acc["supply"], prod=s["prod"], **{"dg_" + k: v for k, v in dg.items()})


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pk = load(); st = Store(dev, pk)
    va = torch.nonzero(st.is_val).flatten()
    real_tr = torch.nonzero((pk["is_real"].to(dev)) & ~st.is_val).flatten()
    yrs = sorted(pk["source_year"][real_tr.cpu()].tolist())
    des = torch.unique(st.design[va])
    dcap = torch.stack([st.caps64[va[st.design[va] == d][0]] for d in des])            # [31,5]
    print(f"tank rule: tuned on {len(real_tr)} real train years {yrs} x {len(des)} plants; val = {len(va)} run-years")
    G = [(r, t) for r in RHO for t in TAU]
    W, D, NG = len(real_tr), len(des), len(G)
    ig, iw, idd = torch.meshgrid(torch.arange(NG), torch.arange(W), torch.arange(D), indexing="ij")
    ig, iw, idd = ig.reshape(-1).to(dev), iw.reshape(-1).to(dev), idd.reshape(-1).to(dev)
    gr = torch.tensor(G, device=dev, dtype=torch.float64)
    caps = dcap[idd]
    mid = dict(E=0.5 * (P.SOC_MIN + P.SOC_MAX) * caps[:, 3], H=0.5 * caps[:, 4], m=torch.full_like(caps[:, 0], P.D_MEOH), n_on=torch.zeros_like(caps[:, 0]),
               n_sb=torch.zeros_like(caps[:, 0]), prod=torch.zeros_like(caps[:, 0]))
    tm = st.n[va] - 1
    f = lambda x: x[va, tm].double()
    lab0 = dict(E=f(st.E_bess), H=f(st.H_tank), m=f(st.m_MeOH), n_on=f(st.n_on), n_sb=f(st.n_sb), prod=torch.zeros(len(va), device=dev, dtype=torch.float64))
    didx = (st.design[va][:, None] == des[None]).float().argmax(1)
    un = st.unseen[va]
    for capped, powlim, sbsmart in ((False, False, False), (False, True, False), (False, True, True), (False, False, True)):
        name = "free until the year's requirement is made" + (", methanol limited to the power at hand" if powlim else "") + (", standby only with spare power" if sbsmart else "")
        tic = time.time()
        o = rule_run(st, real_tr[iw], caps, gr[ig, 0], gr[ig, 1], capped, mid, powlim, sbsmart)
        c = o["cost"].reshape(NG, W, D)
        tab = c.mean((1, 2)).reshape(len(RHO), len(TAU))
        print(f"\n=== version: {name} ({len(ig)} run-years tuned in {time.time() - tic:.0f} s) ===")
        print("train, real years, mean annual cost USD/t; rows = reserve, columns = hours to use up what is above the reserve: " + " ".join(f"{t:6.0f}" for t in TAU))
        for a, r in enumerate(RHO):
            print(f"  reserve {r:4.2f}: " + " ".join(f"{tab[a, b]:6.1f}" for b in range(len(TAU))))
        gb = int(c.mean((1, 2)).argmin())
        pb = c.mean(1).argmin(0)                                                        # [D] best grid point per plant
        print(f"  best for all plants: reserve {G[gb][0]:.2f}, {G[gb][1]:.0f} h -> train {c.mean((1, 2))[gb]:.1f} USD/t; tuned per plant -> train {c.mean(1).gather(0, pb[None]).mean():.1f} USD/t")
        print("  per plant (reserve, hours): " + " ".join(f"{int(des[d])}:({G[int(pb[d])][0]:.2f},{G[int(pb[d])][1]:.0f})" for d in range(D)))
        for lab, rho, tau in (("one pair for all plants", torch.full((len(va),), G[gb][0], device=dev, dtype=torch.float64), torch.full((len(va),), G[gb][1], device=dev, dtype=torch.float64)),
                              ("pair tuned per plant", gr[pb[didx], 0], gr[pb[didx], 1])):
            v = rule_run(st, va, st.caps64[va], rho, tau, capped, lab0, powlim, sbsmart, diag=True)
            m = lambda q: v[q].mean().item()
            print(f"  VAL, {lab}: annual cost {m('cost'):.1f} USD/t (seen {v['cost'][~un].mean():.1f} / unseen {v['cost'][un].mean():.1f}), worst year {v['cost'].max():.1f} | shortage {m('short'):.1f} t/y | "
                  f"unserved {m('uns'):.1f} MWh | cold starts {m('cold'):.1f} | hours with an empty tank {m('empty'):.1f} | curtailed {m('curt'):.3f} | production {m('prod'):.1f} t", flush=True)
            g = lambda q: v["dg_" + q].mean().item()
            print(f"     where the unserved energy arises: {g('hours'):.0f} h/y with unserved power; of the unserved MWh {g('uns_empty') / max(m('uns'), 1e-9):.2f} with an empty tank, {g('uns_m_above_min') / max(m('uns'), 1e-9):.2f} with methanol above its minimum load; "
                  f"power balance summed over those hours (MWh/y): synthesis {g('syn'):.0f} + standby {g('sb'):.0f} + electrolyser {g('pem'):.0f} + compressor {g('comp'):.0f} + battery {g('bat'):+.0f} - wind and PV {g('supply'):.0f} = unserved {m('uns'):.0f}", flush=True)
            OUT.mkdir(parents=True, exist_ok=True)
            torch.save({k: x.cpu() for k, x in v.items()} | dict(rows=va.cpu(), rho=rho.cpu(), tau=tau.cpu()), OUT / f"tankrule2_{'pow' if powlim else 'free'}{'_sb' if sbsmart else ''}_{'all' if lab.startswith('one') else 'perplant'}.pt")
    print("\nreference, annual settlement on val: simple rule of batch 1 560.5, F0 72 h 339.0 / 343.9 / 341.7, LP label 262.9 USD/t")


if __name__ == "__main__":
    main()
