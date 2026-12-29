"""DESIGN4 step 0a / 0b, evaluation only (val, annual settlement, unserved 2000, shortage 5000):
0a  the dispatch layer put on frozen F0 (month target x1.0 and x1.1) and frozen D-year-fade: only the policy's methanol load is kept,
    the layer decides electrolyser, battery and standby.
0b  the two-number tank rule and the initial value curve (no network) with the layer.
Year price for the curve: yearly balance table of F0's closed-loop train years (as at the start of D-year).
usage: python -m rl1.b4check
"""
import torch

from . import params as P
from .store import Store
from .closed import make_actor, PolicyActor
from .policy import pools
from .eval2 import run, AOUT, ann
from .tables import EOUT
from .critic import Year, COUT
from .heads import dispatch, curve_wish, knot_prices


class Layer:
    """wrapper: load from `inner` (its action 1), or from the tank rule, or from a value curve; everything else from the dispatch layer"""

    def __init__(self, st, inner=None, rule=None, curve=None, yr=None):
        self.st, self.inner, self.rule, self.curve, self.yr = st, inner, rule, curve, yr

    def wish(self, roll, k, cfw, cfp):
        st, rows, s = self.st, roll.rows, roll.s
        if self.inner is not None:
            return self.inner(roll, k)[:, 1]
        Ch = st.caps64[rows, 4]
        if self.rule is not None:
            rho, tau = self.rule
            return ((s["H"] - rho * Ch) / (tau * P.GAMMA)).clamp(P.M_MIN, P.M_MAX)
        made = (roll.acc["m_MeOH"] / 1000.0).float()
        vt = P.C_SHORT * self.yr.Pshort(st.caps[rows], roll.t(k), self.yr.req[rows] - made)
        pk = knot_prices(None, st.dev, torch.float64).expand(len(rows), -1) * self.curve
        return curve_wish(roll.sim, s, pk, cfw, cfp, vt.double())[0]

    def __call__(self, roll, k):
        st, rows = self.st, roll.rows
        t = roll.t(k)
        cfw, cfp = st.cf_wind[rows, t], st.cf_pv[rows, t]
        w = self.wish(roll, k, cfw, cfp)
        done = roll.acc["m_MeOH"] / 1000.0 >= st.n[rows].double() * P.D_MEOH / 1000.0
        w = torch.where(done, torch.full_like(w, P.M_MIN), w)
        return dispatch(roll.sim, roll.s, w, cfw, cfp)


def year_table(st, tr, tag="F0_tb72_600"):
    yr = Year(st, rows=tr)
    f = COUT / f"year_{tag}.pt"
    if f.exists():
        d = torch.load(f, map_location=st.dev); yr.cum, yr.F, yr.tot = d["cum"], d["F"], d["tot"]
    else:
        pol = make_actor(st, tag, "none", st.dev)[0]
        yr.refresh(pol); torch.save(dict(cum=yr.cum, F=yr.F, tot=yr.tot, rows=tr), f)
    return yr


def main():
    import sys
    from . import heads
    v2 = "--asworded" not in sys.argv
    heads.FORCED = v2; sfx = "_v2" if v2 else ""
    print("dispatch layer: " + ("battery also discharges for the electrolysis an empty tank forces (v2)" if v2 else "as worded in DESIGN4"))
    dev = "cuda"; st = Store(dev)
    prof = torch.load(P.ROOT / "out" / "eval_annual" / "_profile.pt"); share, rlo, rhi = prof["share"].to(dev), prof["rlo"], prof["rhi"]
    va = torch.nonzero(st.is_val).flatten()
    tr, _, _ = pools(st)
    lab = torch.load(EOUT / "label.pt", weights_only=False, map_location="cpu"); labc, labs = ann(lab)
    tshort = torch.tensor(labs > 1.0)
    print(f"val: {len(va)} run-years; the teacher (LP label) has a shortage > 1 t in {int(tshort.sum())} of them; LP label replay {labc.mean():.1f} USD/t ({labc[tshort.numpy()].mean():.1f} / {labc[~tshort.numpy()].mean():.1f})")
    print("who | month target | cost | cost without start costs | shortage t | unserved MWh | of it tank < 1 % / 1-5 % / above | cold | empty h | unserved at 10000 | teacher short / not short | simulator corrections (power, tank) per year")

    def show(name, actor, mult=1.0, key=None):
        ks = "" if (key is None or "plain" in key or key == "rule_sb") else sfx
        f = AOUT / f"b4_{key}{ks}.pt" if key else None
        o = torch.load(f, weights_only=False) if f is not None and f.exists() else run(st, actor, va, share, rlo, rhi, mult)
        if f is not None and not f.exists(): torch.save(o, f)
        m = lambda k: o[k].double().mean().item(); c = o["cost_usd_t"].double()
        print(f"{name:52s} | x{mult:g} | {m('cost_usd_t'):6.1f} | {m('cost_usd_t') - m('cold_usd_t'):6.1f} | {m('short_t'):6.1f} | {m('uns_mwh'):6.1f} | {m('bal_uns_f0'):5.1f} / {m('bal_uns_f1'):5.1f} / {m('bal_uns_f5'):5.1f} | "
              f"{m('cold'):6.1f} | {m('empty_h'):6.1f} | {m('cost_usd_t') + 4.0 * m('uns_usd_t'):6.1f} | {c[tshort].mean():6.1f} / {c[~tshort].mean():6.1f} | {m('bal_vpow'):.2f}, {m('bal_vtank'):.2f}", flush=True)
        return o

    for tag in ("F0_tb72_600", "Dyearfade_s0"):
        a0 = make_actor(st, tag, "none", dev)[0]
        for mult in (1.0, 1.1):
            show(f"{tag}, as trained", a0, mult, f"{tag}_plain_x{mult:g}")
            show(f"{tag} + dispatch layer", Layer(st, inner=a0), mult, f"{tag}_layer_x{mult:g}")
    from .fair import TankRule
    show("tank rule 10 %, 1 h, always standby (as before)", TankRule(st), 1.0, "rule_plain")
    show("tank rule 10 %, 1 h + standby switch (as before)", TankRule(st, sbsmart=True), 1.0, "rule_sb")
    for rho, tau in ((0.10, 1.0), (0.05, 1.0), (0.10, 3.0), (0.15, 1.0), (0.05, 3.0)):
        show(f"tank rule {rho:.0%}, {tau:g} h + dispatch layer", Layer(st, rule=(rho, tau)), 1.0, f"rule_layer_{rho}_{tau}")
    yr = year_table(st, tr)
    for sc in (1.0, 0.5, 0.25, 2.0):
        show(f"initial value curve x {sc:g} (no network) + dispatch layer", Layer(st, curve=sc, yr=yr), 1.0, f"curve0_{sc}")


def tune():
    """0b: the two numbers of the tank rule and the scale of the initial value curve, chosen on TRAIN runs only (14 real + 200 synthetic,
    the same runs as in eval2 --tune), layer v2; then val for the chosen settings."""
    from .data import load
    dev = "cuda"; st = Store(dev); pk = load()
    prof = torch.load(P.ROOT / "out" / "eval_annual" / "_profile.pt"); share, rlo, rhi = prof["share"].to(dev), prof["rlo"], prof["rhi"]
    va = torch.nonzero(st.is_val).flatten()
    real = torch.nonzero(pk["is_real"].to(dev) & ~st.is_val).flatten()
    syn = torch.nonzero(~pk["is_real"].to(dev) & ~st.is_val).flatten()
    syn = syn[torch.randperm(len(syn), generator=torch.Generator().manual_seed(0))[:200].to(dev)]
    rows = torch.cat([real, syn]); nr = len(real)
    tr, _, _ = pools(st)
    yr = year_table(st, tr)
    cand = [(f"tank rule {rho:.0%}, {tau:g} h", dict(rule=(rho, tau))) for rho in (0.05, 0.10, 0.15, 0.20) for tau in (1.0, 3.0)]
    cand += [(f"initial value curve x {sc:g}", dict(curve=sc, yr=yr)) for sc in (0.35, 0.5, 0.7, 1.0, 1.4)]
    print(f"0b tuning on train only, layer v2: {nr} real train run-years + {len(syn)} synthetic train run-years; chosen = lowest mean annual cost over all {len(rows)}")
    print("setting | all train: cost | real train: cost | synthetic train: cost | shortage t | unserved MWh | empty h | cold")
    best = {}
    for name, kw in cand:
        o = run(st, Layer(st, **kw), rows, share, rlo, rhi, 1.0)
        m = lambda k: o[k].double().mean().item(); c = o["cost_usd_t"].double()
        print(f"{name:32s} | {c.mean():6.1f} | {c[:nr].mean():6.1f} | {c[nr:].mean():6.1f} | {m('short_t'):6.1f} | {m('uns_mwh'):6.1f} | {m('empty_h'):6.1f} | {m('cold'):6.1f}", flush=True)
        fam = "rule" if "rule" in kw else "curve"
        if fam not in best or c.mean().item() < best[fam][0]:
            best[fam] = (c.mean().item(), name, kw)
    lab = torch.load(EOUT / "label.pt", weights_only=False, map_location="cpu"); labc, labs = ann(lab); tshort = torch.tensor(labs > 1.0)
    print("val (93 run-years) for the settings chosen on train:")
    print("who | cost | cost without start costs | shortage t | unserved MWh | of it tank < 1 % / 1-5 % / above | cold | empty h | unserved at 10000 | teacher short / not short")
    for fam in best:
        _, name, kw = best[fam]
        o = run(st, Layer(st, **kw), va, share, rlo, rhi, 1.0)
        torch.save(o, AOUT / f"b4_tuned_{fam}_v2.pt")
        m = lambda k: o[k].double().mean().item(); c = o["cost_usd_t"].double()
        print(f"{name + ' + layer v2':44s} | {m('cost_usd_t'):6.1f} | {m('cost_usd_t') - m('cold_usd_t'):6.1f} | {m('short_t'):6.1f} | {m('uns_mwh'):6.1f} | {m('bal_uns_f0'):5.1f} / {m('bal_uns_f1'):5.1f} / {m('bal_uns_f5'):5.1f} | "
              f"{m('cold'):6.1f} | {m('empty_h'):6.1f} | {m('cost_usd_t') + 4.0 * m('uns_usd_t'):6.1f} | {c[tshort].mean():6.1f} / {c[~tshort].mean():6.1f}", flush=True)


if __name__ == "__main__":
    import sys
    tune() if "--tune" in sys.argv else main()
