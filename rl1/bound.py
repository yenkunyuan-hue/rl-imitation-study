"""How much of the monthly shortage could no operator avoid?  A simple energy bound, no solver.

For each val run and calendar month:
  bound = min( 1250 kg/h * hours ,  (wind + PV energy of the month) / e_best  +  methanol of a FULL tank at the start )
  e_best = least electricity per kg methanol: hydrogen at the electrolyser's best efficiency point + synthesis power;
           no compressor, no standby, no battery loss, no curtailment, no ramp or minimum-load limit.
  The bound ignores when the energy arrives, so it is optimistic; shortage that no operator could avoid >= max(0, requirement - bound).
"""
import torch
from . import params as P
from .data import load
from .store import Store
from .tables import EOUT

NAMES = ["label", "label_free", "F0_tb168", "F1-24_tb72", "F0_im", "rule"]


def main():
    st = Store("cpu"); pk = load()
    res = {n: torch.load(EOUT / f"{n}.pt", weights_only=False) for n in NAMES if (EOUT / f"{n}.pt").exists()}
    ref = res["label"]; rows = ref["rows"]; R = len(rows); un = ref["unseen"]
    caps = pk["caps"][rows].double()
    a4 = torch.tensor(P.PEM_A, dtype=torch.double); b4 = torch.tensor(P.PEM_B, dtype=torch.double)
    p = torch.linspace(P.P_MOD_MIN, P.M_PEM, 2001, dtype=torch.double)
    g = (a4[None] * p[:, None] + P.M_PEM * b4[None]).amin(1)
    eta = (g / p).max().item(); p_best = p[(g / p).argmax()].item()
    e_best = P.GAMMA / eta + P.SP_MEOH                                    # MWh per kg methanol
    print(f"best electrolyser point: {eta:.2f} kg H2/MWh at {p_best:.2f} MW per module; least electricity {1000 * e_best:.2f} MWh per t methanol "
          f"(hydrogen {1000 * P.GAMMA / eta:.2f} + synthesis {1000 * P.SP_MEOH:.2f})")
    n_h = ref["series"]["supply"].shape[1]
    ms, mh = st.m_start[rows].long().cpu(), st.m_hours[rows].long().cpu()
    month = torch.full((R, n_h), -1, dtype=torch.long)
    for k in range(12):
        for i in range(R):
            ix = (torch.arange(int(mh[i, k])) + int(ms[i, k])) % n_h
            month[i, ix] = k
    assert (month >= 0).all()
    oh = torch.nn.functional.one_hot(month, 12).double()                 # [R, H, 12]
    agg = lambda x: torch.einsum("rh,rhk->rk", x.double(), oh)
    hrs = oh.sum(1); req = hrs * P.D_MEOH / 1000.0                       # t per month
    E = agg(ref["series"]["supply"])                                     # MWh per month
    tank_t = caps[:, 4:5] / P.GAMMA / 1000.0                             # t methanol in a full tank
    cap_t = hrs * P.M_MAX / 1000.0
    b_energy = E / e_best / 1000.0
    bound = torch.minimum(cap_t, b_energy + tank_t)
    bound0 = torch.minimum(cap_t, b_energy)                              # same, tank empty at the start
    unav = (req - bound).clamp(min=0); unav0 = (req - bound0).clamp(min=0)
    yr = pk["source_year"][rows]
    print(f"val: {R} run-years. Requirement {req.sum(1).mean():.0f} t/y. Mean per run-year:")
    print(f"  shortage that the bound proves unavoidable (full tank at each month start): {unav.sum(1).mean():.1f} t/y, in {(unav > 0.5).double().sum(1).mean():.2f} months/y")
    print(f"  same with an empty tank at each month start:                               {unav0.sum(1).mean():.1f} t/y, in {(unav0 > 0.5).double().sum(1).mean():.2f} months/y")
    print(f"  months where the bound is the 1250 kg/h cap: {(bound >= cap_t - 1e-9).double().mean():.3f} of all months; mean bound / requirement {(bound.sum(1) / req.sum(1)).mean():.3f}")
    print(f"{'policy':12s} {'set':8s} {'shortage t/y':>12s} {'proved unavoidable':>18s} {'rest (not proved)':>18s} {'short months':>12s} {'of them bound<req':>18s} {'production / bound in short months':>34s}")
    out = dict(req=req, bound=bound, bound0=bound0, E=E, hrs=hrs, rows=rows, unseen=un, design=ref["design"], year=yr, prod={})
    for n, o in res.items():
        assert torch.equal(o["rows"], rows)
        prod = agg(o["series"]["m_MeOH"]) / 1000.0
        short = (req - prod).clamp(min=0)
        out["prod"][n] = prod
        over = (prod - bound).max().item()
        for lab, m in (("all31", un | ~un), ("seen25", ~un), ("unseen6", un)):
            sm = short[m] > 0.5
            print(f"{n:12s} {lab:8s} {short[m].sum(1).mean():12.1f} {torch.minimum(short, unav)[m].sum(1).mean():18.1f} {(short - torch.minimum(short, unav))[m].sum(1).mean():18.1f} "
                  f"{sm.double().sum(1).mean():12.2f} {(sm & (unav[m] > 0.5)).double().sum(1).mean():18.2f} {(prod[m][sm].sum() / bound[m][sm].sum()).item():34.3f}")
        print(f"{'':12s} check: largest production above the bound in any month {over:+.1f} t (must be <= 0 for hard-mode columns)")
    print("by year, all designs: requirement, bound (full tank), proved unavoidable, shortage of label replay / F0_tb168, t per run-year")
    for y in sorted(set(yr.tolist())):
        m = yr == y
        f = lambda x: x[m].sum(1).mean().item()
        s = {n: f((req - out["prod"][n]).clamp(min=0)) for n in ("label", "F0_tb168") if n in out["prod"]}
        print(f"  {y}: requirement {f(req):.0f}  bound {f(bound):.0f}  unavoidable {f(unav):.1f}  " + "  ".join(f"{n} {v:.1f}" for n, v in s.items()))
    print("by calendar month, all runs: mean shortage t per month (label replay / F0_tb168 / proved unavoidable)")
    for k in range(12):
        s = [((req - out["prod"][n]).clamp(min=0))[:, k].mean().item() if n in out["prod"] else float("nan") for n in ("label", "F0_tb168")]
        print(f"  month {k + 1:2d}: {s[0]:6.1f} {s[1]:6.1f} {unav[:, k].mean().item():6.1f}   wind+PV energy / needed at best efficiency {(E[:, k] / (req[:, k] * 1000 * e_best)).mean().item():.2f}")
    torch.save(out, P.ROOT / "out" / "bound.pt")
    print("saved", P.ROOT / "out" / "bound.pt")


if __name__ == "__main__":
    main()
