"""Step 2: replay the cleaned labels through the hard-mode simulator with annual settlement, compare with the labels.
Also a stress TEST with random actions (invariants only; not a result)."""
import time
import torch

from . import params as P
from .data import load
from .sim import Sim, label_actions, label_state


def replay(pk, rows, dev, hard=True, n_rule="nocold", force=False, uns_free=False, raw=False):
    """rows: run indices with the same n_hours. Returns per-run dict."""
    n = int(pk["n_hours"][rows[0]])
    caps = pk["caps"][rows].to(dev)
    sim = Sim(caps, hard=hard, n_rule=n_rule)
    g = lambda k: pk[k][rows, :n].to(dev).double()
    lab = {k: g(k) for k in ["P_PEM", "m_MeOH", "P_ch", "P_dis", "n_sb", "n_on", "E_bess", "H_tank", "cf_wind", "cf_pv", "P_uns", "P_curt", "n_up", "m_H2"]}
    N, Cb = caps[:, 2:3], caps[:, 3:4]
    act = torch.stack([lab["P_PEM"] / (P.M_PEM * N), lab["m_MeOH"], (lab["P_ch"] - lab["P_dis"]) / (P.C_RATE * Cb), lab["n_sb"] / N], -1)
    s = dict(E=lab["E_bess"][:, -1], H=lab["H_tank"][:, -1], m=lab["m_MeOH"][:, -1], n_on=lab["n_on"][:, -1], n_sb=lab["n_sb"][:, -1],
             prod=torch.zeros(len(rows), device=dev, dtype=torch.double))
    req = torch.full((len(rows),), P.D_MEOH / 1000 * n, device=dev, dtype=torch.double)
    z = torch.zeros(len(rows), device=dev, dtype=torch.double)
    o = dict(dE=z.clone(), dH=z.clone(), cost=z.clone(), short=z.clone(), uns=z.clone(), cold=z.clone(), dn=z.clone(), curt=z.clone(),
             corr=z.clone(), dm=z.clone(), dP=z.clone(), vstate=z.clone(), h2def=z.clone())
    for t in range(n):
        end = torch.full((len(rows),), t == n - 1, device=dev)
        s, i = sim.step(s, act[:, t], lab["cf_wind"][:, t], lab["cf_pv"][:, t], end, req, n_force=lab["n_on"][:, t] if (force or raw) else None,
                        h2_force=lab["m_H2"][:, t] if raw else None, uns_free=uns_free, raw=raw)
        o["dE"] = torch.maximum(o["dE"], (i["E_bess"] - lab["E_bess"][:, t]).abs())
        o["dH"] = torch.maximum(o["dH"], (i["H_tank"] - lab["H_tank"][:, t]).abs())
        o["dm"] = torch.maximum(o["dm"], (i["m_MeOH"] - lab["m_MeOH"][:, t]).abs())
        o["dP"] = torch.maximum(o["dP"], (i["P_PEM"] - lab["P_PEM"][:, t]).abs())
        o["cost"] += i["c_run"] + i["c_uns"] + i["c_cold"]
        o["short"] += i["short_t"]; o["uns"] += i["P_uns"]; o["cold"] += i["n_up"]; o["curt"] += i["P_curt"]
        o["dn"] += (i["n_on"] - lab["n_on"][:, t]).abs().gt(0.5).double()
        o["corr"] += i["v_clip"] + i["v_tank"] + i["v_bat"] + i["v_pow"]
        o["vstate"] = torch.maximum(o["vstate"], i["v_state"])
        o["h2def"] += (i["m_H2"] - lab["m_H2"][:, t])
    tac = pk["fixed_usd_y"][rows].to(dev) + 8760.0 / n * (o["cost"] + P.C_SHORT * o["short"])
    o["dTAC"] = tac - pk["TAC_usd"][rows].to(dev)
    o["TAC_lab"] = pk["TAC_usd"][rows].to(dev)
    o["d_uns"] = o["uns"] - lab["P_uns"].sum(1)
    o["d_curt"] = o["curt"] - lab["P_curt"].sum(1)
    o["d_short"] = o["short"] * 8760.0 / n - pk["shortfall_t_y"][rows].to(dev)
    o["hours"] = torch.full_like(z, n)
    return {k: v.cpu() for k, v in o.items()}


def run_set(pk, rows, dev, **kw):
    out = {}
    for n in (8760, 8784):
        r = rows[pk["n_hours"][rows] == n]
        if len(r):
            for k, v in replay(pk, r, dev, **kw).items():
                out.setdefault(k, []).append(v)
    return {k: torch.cat(v) for k, v in out.items()}


def show(name, o):
    print(f"{name}: runs {len(o['dE'])} | max|dE| {o['dE'].max():.3g} MWh | max|dH| {o['dH'].max():.4g} kg | max|dP_PEM| {o['dP'].max():.3g} MW | "
          f"max|dm| {o['dm'].max():.3g} kg/h | max|dTAC| {o['dTAC'].abs().max():.4g} USD/y (rel {(o['dTAC'].abs() / o['TAC_lab']).max():.2e}, "
          f"mean {o['dTAC'].mean():.4g}) | max|d shortage| {o['d_short'].abs().max():.3g} t/y | max|d unserved| {o['d_uns'].abs().max():.3g} MWh/y | "
          f"max|d curtailed| {o['d_curt'].abs().max():.3g} MWh/y | n_on differs in {o['dn'].sum().item() / o['hours'].sum().item():.5%} of hours | "
          f"cold starts per run-year {o['cold'].mean():.4g} | corrections sum {o['corr'].sum():.3g} | largest state-bound violation (share of capacity) {o['vstate'].max():.2e} | "
          f"mean dTAC {o['dTAC'].mean() / 8760:.3f} USD/t, mean |dTAC| {o['dTAC'].abs().mean() / 8760:.3f} USD/t, max {o['dTAC'].abs().max() / 8760:.3f} USD/t | H2 made minus label {o['h2def'].mean():.1f} kg/y", flush=True)


def stress_test(pk, dev):
    """TEST with random actions (made-up inputs): only checks that hard mode keeps every limit. Not a result."""
    rows = torch.nonzero(pk["is_val"]).flatten()
    caps = pk["caps"][rows].to(dev)
    B = len(rows)
    Cw, Cpv, N, Cb, Ch = caps.unbind(1)
    for rule in ("formula", "nocold"):
        sim = Sim(caps, hard=True, n_rule=rule)
        gen = torch.Generator(device="cpu").manual_seed(0)
        s = dict(E=0.5 * Cb, H=0.5 * Ch, m=torch.full_like(Cb, 1000.0), n_on=torch.zeros_like(Cb), n_sb=torch.zeros_like(Cb), prod=torch.zeros_like(Cb))
        worst = {}
        a = torch.rand(B, 4, generator=gen).double().to(dev)
        for t in range(3000):
            if t % 7 == 0:   # hold random actions for a while so that the tank really fills and empties
                new = (torch.rand(B, 4, generator=gen).double().to(dev) * 1.4 - 0.2)
                keep = (torch.rand(B, 1, generator=gen).to(dev) < 0.5)
                a = torch.where(keep, a, new)
            aa = a.clone(); aa[:, 1] = a[:, 1] * 1400; aa[:, 2] = a[:, 2] * 3 - 1.2
            if 1000 <= t < 1500: aa[:, 0] = aa[:, 0] * 0.1          # starve the tank
            if 2000 <= t < 2500: aa[:, 0] = 1.0; aa[:, 1] = 250.0    # overfill
            cfw, cfp = pk["cf_wind"][rows, t].to(dev).double(), pk["cf_pv"][rows, t].to(dev).double()
            if 1200 <= t < 1400: cfw, cfp = cfw * 0, cfp * 0          # no power at all
            s0 = s
            s, i = sim.step(s, aa, cfw, cfp)
            bal = i["supply"] - i["P_curt"] + i["P_dis"] + i["P_uns"] - (i["P_ch"] + i["P_PEM"] + P.F_SB * P.M_PEM * i["n_sb"] + i["P_comp"] + P.SP_MEOH * i["m_MeOH"])
            chk = dict(
                power_balance=bal.abs(), tank_low=-i["H_tank"], tank_high=i["H_tank"] - Ch,
                tank_balance=(s0["H"] + i["m_H2"] - P.GAMMA * i["m_MeOH"] - i["H_tank"]).abs(),
                soc_low=P.SOC_MIN * Cb - i["E_bess"], soc_high=i["E_bess"] - P.SOC_MAX * Cb,
                bat_rate=torch.maximum(i["P_ch"], i["P_dis"]) - P.C_RATE * Cb,
                pem_low=P.P_MOD_MIN * i["n_on"] - i["P_PEM"], pem_high=i["P_PEM"] - P.M_PEM * i["n_on"],
                modules=i["n_on"] + i["n_sb"] - N, integer=(i["n_on"] - i["n_on"].round()).abs() + (i["n_sb"] - i["n_sb"].round()).abs(),
                meoh_low=P.M_MIN - i["m_MeOH"], meoh_high=i["m_MeOH"] - P.M_MAX, ramp=(i["m_MeOH"] - s0["m"]).abs() - P.RAMP,
                curve=i["m_H2"] - (sim.a4 * i["P_PEM"][:, None] + P.M_PEM * sim.b4 * i["n_on"][:, None]).amin(-1),
                uns_and_curt=torch.minimum(i["P_uns"], i["P_curt"]))
            for k, v in chk.items():
                worst[k] = max(worst.get(k, -1e9), v.max().item())
            for k in ("P_uns", "P_curt", "n_up"):
                worst["sum_" + k] = worst.get("sum_" + k, 0) + i[k].sum().item()
        print(f"TEST random actions, hard mode, rule={rule} (largest violation of each limit, <= ~1e-6 means kept):")
        print("   ", {k: float(f"{v:.3g}") for k, v in worst.items()}, flush=True)
    # soft mode: finite values and gradients
    caps32 = caps.float().requires_grad_(False)
    sim = Sim(caps32, hard=False)
    a = torch.rand(B, 200, 4, device=dev, requires_grad=True)
    s = dict(E=0.5 * caps32[:, 3], H=0.5 * caps32[:, 4], m=torch.full_like(caps32[:, 0], 1000.0), n_on=torch.zeros_like(caps32[:, 0]),
             n_sb=torch.zeros_like(caps32[:, 0]), prod=torch.zeros_like(caps32[:, 0]))
    tot = 0
    for t in range(200):
        aa = torch.stack([a[:, t, 0] * 1.2 - 0.1, a[:, t, 1] * 1400, a[:, t, 2] * 3 - 1.5, a[:, t, 3] * 1.2 - 0.1], -1)
        s, i = sim.step(s, aa, pk["cf_wind"][rows, t].to(dev), pk["cf_pv"][rows, t].to(dev))
        tot = tot + (i["c_run"] + i["c_uns"] + i["c_cold"]).mean() + (i["v_clip"] + i["v_tank"] + i["v_pow"] + i["v_state"]).mean()
    tot.backward()
    print(f"TEST soft mode, random actions, 200 h: loss {tot.item():.4g}, grad finite {torch.isfinite(a.grad).all().item()}, "
          f"grad nonzero share {(a.grad != 0).float().mean().item():.3f}, H in [{s['H'].min().item():.3g},{(s['H'] / caps32[:, 4]).max().item():.3g} of cap]")


def facts(pk, rows, dev):
    """how often the labels leave the rules the simulator uses (val + the 100 train runs)"""
    T = pk["P_PEM"].shape[1]
    g = lambda k: pk[k][rows].to(dev).double()
    msk = torch.arange(T, device=dev)[None] < pk["n_hours"][rows].to(dev)[:, None]
    caps = pk["caps"][rows].to(dev)
    a, b = torch.tensor(P.PEM_A, device=dev, dtype=torch.double), torch.tensor(P.PEM_B, device=dev, dtype=torch.double)
    curve = (a * g("P_PEM")[..., None] + P.M_PEM * b * g("n_on")[..., None]).amin(-1)
    gap = (curve - g("m_H2")) * msk
    tot = msk.sum().item()
    print(f"FACT m_H2 below the curve by > 0.01 kg/h in {(gap > 1e-2).sum().item() / tot:.3%} of hours; mean gap {gap.sum().item() / len(rows):.1f} kg per run-year, "
          f"largest run {gap.sum(1).max().item():.0f} kg/y; above the curve max {(-gap).max().item():.2g}")
    m = g("m_MeOH"); mprev = torch.roll(m, 1, 1)   # roll is wrong only at hour 0 of 8760-h runs padded to 8784; negligible for a share
    mlo = (mprev - P.RAMP).clamp(min=P.M_MIN)
    u = (g("P_uns") > 1e-4) & msk
    print(f"FACT label P_uns > 0 in {u.sum().item() / tot:.3%} of hours, {(g('P_uns') * msk).sum().item() / len(rows):.2f} MWh per run-year; in {((m > mlo + 1e-2) & u).sum().item() / max(1, u.sum().item()):.1%} of them m_MeOH is above its lower limit, "
          f"in {((g('P_PEM') > 1e-4) & u).sum().item() / max(1, u.sum().item()):.1%} the electrolyser runs, in {((g('H_tank') > 1e-2) & u).sum().item() / max(1, u.sum().item()):.1%} the tank is not empty")
    N = caps[:, 2:3]
    nf = torch.minimum(N, torch.floor(g("P_PEM") / 0.25 + 1e-4))
    A = torch.roll(g("n_on") + g("n_sb"), 1, 1)
    nc = torch.minimum(nf, torch.maximum(torch.minimum(A, N), torch.ceil(g("P_PEM") / 2.5 - 1e-4)))
    print(f"FACT label n_on != formula in {((nf != g('n_on')) & msk).sum().item() / tot:.4%} of hours; != nocold rule in {((nc != g('n_on')) & msk).sum().item() / tot:.4%}", flush=True)


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pk = load()
    val = torch.nonzero(pk["is_val"]).flatten()
    tr = torch.nonzero(~pk["is_val"]).flatten()
    tr = tr[torch.randperm(len(tr), generator=torch.Generator().manual_seed(0))[:100]]
    stress_test(pk, dev)
    facts(pk, torch.cat([val, tr]), dev)
    for name, kw in [("A raw equations, label n_on and m_H2 given", dict(raw=True)),
                     ("B hard, label n_on given, unserved free", dict(force=True, uns_free=True)),
                     ("C hard, rule nocold, unserved free", dict(n_rule="nocold", uns_free=True)),
                     ("D hard, rule formula, unserved free", dict(n_rule="formula", uns_free=True)),
                     ("E hard as DESIGN (unserved last), rule nocold", dict(n_rule="nocold")),
                     ("F hard as DESIGN (unserved last), rule formula", dict(n_rule="formula"))]:
        for sname, rows in [("val 93", val), ("train 100 random", tr)]:
            t0 = time.time()
            o = run_set(pk, rows, dev, **kw)
            show(f"[{name}] {sname}", o)
            print(f"   {time.time() - t0:.1f} s for {len(rows)} simulated years", flush=True)
            torch.save(o, P.CACHE / f"reconcile_{name[0]}_{sname.split()[0]}.pt")
