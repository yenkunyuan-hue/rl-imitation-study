"""Equal-footing check for overfitting to the train weather (evaluation only, annual settlement, unserved 2000, shortage 5000).
View 1, same 31 plants on every weather year: virtual runs = weather and calendar of a real year x capacities of each of the 31 plants,
        start with tank and battery half full, all modules on standby. Years: the 14 real train years and the 3 val years.
View 2, the dataset's own runs (own plant, start = label state), where the LP label exists: 14 real train runs, 200 synthetic train runs (seed 0), 93 val runs.
Methods: F0 (month target x1.0, x1.1; with the standby switch), control (last checkpoint), tank rule (reserve 10 %, 1 h; with / without the standby switch),
         first simple rule, LP label replay (view 2 only).
usage: python -m rl1.fair
"""
import torch

from . import params as P
from .data import load
from .store import Store
from .closed import make_actor, RuleActor, LabelActor
from .eval2 import run, AOUT


class TankRule:
    def __init__(self, st, rho=0.10, tau=1.0, sbsmart=False):
        self.st, self.rho, self.tau, self.sb = st, rho, tau, sbsmart

    def __call__(self, roll, k):
        st, rows, s = self.st, roll.rows, roll.s
        t = roll.t(k)
        Cw, Cpv, N, Cb, Ch = st.caps64[rows].unbind(1)
        m = ((s["H"].double() - self.rho * Ch) / (self.tau * P.GAMMA)).clamp(P.M_MIN, P.M_MAX)
        m = torch.where(roll.acc["m_MeOH"] / 1000.0 >= st.n[rows].double() * P.D_MEOH / 1000.0, torch.full_like(m, P.M_MIN), m)
        m = torch.minimum(torch.maximum(m, s["m"].double() - P.RAMP), s["m"].double() + P.RAMP).clamp(P.M_MIN, P.M_MAX)
        left = st.cf_wind[rows, t].double() * Cw + st.cf_pv[rows, t].double() * Cpv - P.SP_MEOH * m
        pem = left.clamp(min=0); pem = torch.minimum(pem, P.M_PEM * N)
        bat = ((left - pem) / (P.C_RATE * Cb)).clamp(-1, 1)
        sbf = torch.ones_like(m)
        if self.sb:
            idle = (N - torch.ceil(pem / P.M_PEM)).clamp(min=0)
            sbf = torch.minimum(idle, torch.floor((left - pem).clamp(min=0) / (P.F_SB * P.M_PEM))) / N
        return torch.stack([pem / (P.M_PEM * N), m, bat, sbf], -1)


def virtual(pk, wrows, drows):
    """weather / calendar of the runs wrows x plant of the runs drows"""
    W, D = len(wrows), len(drows)
    wi = wrows.repeat_interleave(D); di = drows.repeat(W)
    R = len(pk["n_hours"])
    out = {k: (v[wi].clone() if torch.is_tensor(v) and v.shape[:1] == (R,) else v) for k, v in pk.items()}
    for k in ("caps", "design_id", "fixed_usd_y"):
        out[k] = pk[k][di].clone()
    c = out["caps"]
    out["H_tank"] = (0.5 * c[:, 4:5]).to(pk["H_tank"].dtype).expand_as(out["H_tank"]).clone()
    out["E_bess"] = (0.5 * c[:, 3:4]).to(pk["E_bess"].dtype).expand_as(out["E_bess"]).clone()
    out["n_on"] = torch.zeros_like(out["n_on"]); out["n_sb"] = c[:, 2:3].to(pk["n_sb"].dtype).expand_as(out["n_sb"]).clone()
    out["m_MeOH"] = torch.full_like(out["m_MeOH"], 1000.0)
    out["traj_id"] = [f"{pk['traj_id'][int(w)]}" for w in wi]
    out["is_val"] = pk["is_val"][wi].clone()
    return out, wi, di


def table(st, rows, groups, prof, dev, with_label):
    share, rlo, rhi = prof["share"].to(dev), prof["rlo"], prof["rhi"]
    f0, _ = make_actor(st, "F0_tb72_600", "none", dev)
    todo = [("F0 x1.0", f0, 1.0, False), ("F0 x1.1", f0, 1.1, False), ("F0 x1.0 + standby switch", f0, 1.0, True), ("F0 x1.1 + standby switch", f0, 1.1, True)]
    if (P.ROOT / "out" / "policy" / "F0_tb72_ctrl_s0_last.pt").exists():
        todo.append(("control, last checkpoint", make_actor(st, "F0_tb72_ctrl_s0_last", "none", dev)[0], 1.0, False))
    todo += [("tank rule 10 %, 1 h", TankRule(st), 1.0, False), ("tank rule + standby switch", TankRule(st, sbsmart=True), 1.0, False), ("first simple rule", RuleActor(st), 1.0, False)]
    if with_label:
        todo.append(("LP label replay", LabelActor(st), 1.0, False))
    res = {}
    for name, actor, mult, sb in todo:
        o = run(st, actor, rows, share, rlo, rhi, mult, sbspare=sb); res[name] = o
        for g, msk in groups.items():
            m = lambda k: o[k].double()[msk].mean().item()
            print(f"{name:28s} | {g:44s} | n {int(msk.sum()):4d} | cost {m('cost_usd_t'):7.1f} | shortage {m('short_t'):6.1f} | unserved {m('uns_mwh'):6.1f} | cold {m('cold'):7.1f} | empty h {m('empty_h'):6.1f} | production {m('meoh_t'):7.1f}", flush=True)
    return res


def main():
    dev = "cuda"; pk = load()
    prof = torch.load(P.ROOT / "out" / "eval_annual" / "_profile.pt")
    real, val, sy = pk["is_real"], pk["is_val"], pk["source_year"]
    print("what is in the pack (test split was never packed): real train years", sorted(sy[real & ~val].tolist()), "| val years", sorted(set(sy[val].tolist())),
          "| real val runs", int((real & val).sum()), "| synthetic val runs", int((~real & val).sum()), "| synthetic train runs", int((~real & ~val).sum()))
    ys = sy[~real & ~val]
    print("synthetic train runs by source year:", {int(y): int((ys == y).sum()) for y in ys.unique()})
    # ---- view 1: the same 31 plants on every real weather year
    va = torch.nonzero(val).flatten(); y0 = sy[va].min()
    drows = va[sy[va] == y0]
    assert len(drows) == 31
    wva = torch.stack([va[sy[va] == y][0] for y in sorted(set(sy[va].tolist()))])
    wtr = torch.nonzero(real & ~val).flatten()
    pk2, wi, di = virtual(pk, torch.cat([wtr, wva]), drows)
    st2 = Store(dev, pk2)
    isv = pk["is_val"][wi].to(dev); held = torch.tensor(P.HELD_OUT, device=dev); uns = (st2.design[:, None] == held[None]).any(1)
    groups = {"14 real train years x 31 plants": ~isv, "  of it the 25 plants seen in training": ~isv & ~uns, "  of it the 6 unseen plants": ~isv & uns,
              "3 val years x 31 plants": isv, "  of it the 25 seen plants": isv & ~uns, "  of it the 6 unseen plants ": isv & uns}
    for y in sorted(set(sy[wi].tolist())):
        groups[f"    year {y}"] = torch.tensor(sy[wi] == y, device=dev)
    print("\n=== view 1: same 31 plants on every year, start half full (annual USD/t) ===")
    r1 = table(st2, torch.arange(len(wi), device=dev), {k: v.cpu() for k, v in groups.items()}, prof, dev, False)
    torch.save({k: {q: v for q, v in o.items() if torch.is_tensor(v)} for k, o in r1.items()} | {"_year": sy[wi], "_design": pk2["design_id"]}, AOUT / "fair_view1.pt")
    del st2
    # ---- view 2: the dataset's own runs, with the LP label
    st = Store(dev, pk)
    syn = torch.nonzero(~real & ~val).flatten(); syn = syn[torch.randperm(len(syn), generator=torch.Generator().manual_seed(0))[:200]]
    rows = torch.cat([wtr, syn, va]); k1, k2 = len(wtr), len(wtr) + len(syn)
    ar = torch.arange(len(rows)); sr = sy[rows]
    g2 = {"14 real train runs (own plant)": ar < k1, "200 synthetic train runs": (ar >= k1) & (ar < k2),
          "  synthetic, source year up to 2020": (ar >= k1) & (ar < k2) & (sr <= 2020), "  synthetic, source year 2021-2023": (ar >= k1) & (ar < k2) & (sr >= 2021) & (sr <= 2023),
          "  synthetic, source year after 2023": (ar >= k1) & (ar < k2) & (sr > 2023), "93 val runs": ar >= k2}
    g2 = {k: v for k, v in g2.items() if v.any()}
    print("\n=== view 2: the dataset's own runs, start = label state, with the LP label (annual USD/t) ===")
    r2 = table(st, rows.to(dev), g2, prof, dev, True)
    torch.save({k: {q: v for q, v in o.items() if torch.is_tensor(v)} for k, o in r2.items()} | {"_rows": rows}, AOUT / "fair_view2.pt")


if __name__ == "__main__":
    main()
