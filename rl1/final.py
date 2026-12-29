"""Evaluation of one finished structure (evaluation only). Annual settlement, unserved 2000, shortage 5000.
1. every existing checkpoint (selected-in-training, _last, _b10k, _u<N>): val, seasonal month target -> out/eval_annual2/<ckpt>.pt
2. checkpoint choice: lowest ANNUAL val cost on the 25 seen plants (seasonal target). Reported: chosen and last.
3. for chosen and last: month target x1.0 / x1.1 on the 14 real train runs (the choice of the target is made THERE, never on val);
   val with x1.1; val with the standby switch; reporting-only columns U (315 unused runs, gap to the LP label) and Y (real 2014 + 2015 x 31 plants).
usage: python -m rl1.final --base Dyear_s0
"""
import argparse

import torch

from . import params as P
from . import data
from .store import Store
from .closed import make_actor, LabelActor
from .eval2 import run, AOUT
from .fair import virtual
from .fair2 import pack_unused


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--base", required=True); a = ap.parse_args()
    dev = "cuda"; base = a.base
    pol = P.ROOT / "out" / "policy"
    cks = [base + s for s in ["", "_last", "_b10k"] + [f"_u{u}" for u in range(50, 601, 50)] if (pol / f"{base}{s}.pt").exists()]
    pk, pu = data.load(), pack_unused()
    R, U = len(pk["n_hours"]), len(pu["n_hours"])
    mg = {k: (torch.cat([v, pu[k]]) if torch.is_tensor(v) and v.shape[:1] == (R,) else v) for k, v in pk.items()}
    mg["traj_id"] = list(pk["traj_id"]) + list(pu["traj_id"])
    prof = torch.load(P.ROOT / "out" / "eval_annual" / "_profile.pt"); share, rlo, rhi = prof["share"].to(dev), prof["rlo"], prof["rhi"]
    st = Store(dev, mg)
    va = torch.nonzero(st.is_val).flatten()
    seen = ~st.unseen[va].cpu()
    real_tr = torch.nonzero(mg["is_real"].to(dev) & ~st.is_val & (torch.arange(R + U, device=dev) < R)).flatten()
    urows = torch.arange(R, R + U, device=dev)
    sy = mg["source_year"]; vac = va.cpu(); drows = vac[sy[vac] == sy[vac].min()]
    pk2, wi, _ = virtual(mg, urows.cpu()[mg["is_real"][urows.cpu()]], drows)
    stY = Store(dev, pk2); rY = torch.arange(len(wi), device=dev)
    fl = AOUT / "extra_label.pt"
    lc = torch.load(fl, weights_only=False)["cost_usd_t"].double() if fl.exists() else run(st, LabelActor(st), urows, share, rlo, rhi)["cost_usd_t"].double()

    def get(f, fn):
        if f.exists():
            return torch.load(f, weights_only=False)
        o = fn(); torch.save(o, f); return o

    line = lambda o, msk=None: (lambda m: f"cost {m('cost_usd_t'):6.1f} | shortage {m('short_t'):6.1f} | unserved {m('uns_mwh'):6.1f} | cold {m('cold'):6.1f} | empty h {m('empty_h'):6.1f}")(
        lambda k: (o[k].double() if msk is None else o[k].double()[msk]).mean().item())
    actors = {}
    def act(ck, store=st):
        key = (ck, id(store))
        if key not in actors:
            actors[key] = make_actor(store, ck, "none", dev)[0]
        return actors[key]

    print(f"=== {base}: checkpoints {cks}")
    score = {}
    for ck in cks:
        o = get(AOUT / f"{ck}.pt", lambda: run(st, act(ck), va, share, rlo, rhi))
        score[ck] = o["cost_usd_t"].double()[seen].mean().item()
        step = torch.load(pol / f"{ck}.pt", map_location="cpu").get("step")
        print(f"  {ck:34s} update {step} | val, seasonal target: all 93 {line(o)} | seen 25: {score[ck]:.1f} | unseen 6: {o['cost_usd_t'].double()[~seen].mean():.1f}", flush=True)
        actors.clear()
    best = min(score, key=score.get)
    last = base + "_last" if base + "_last" in score else best
    print(f"  chosen on annual val (seen plants): {best}; last: {last}")
    from .tables import EOUT
    from .eval2 import ann
    _, labs = ann(torch.load(EOUT / "label.pt", weights_only=False, map_location="cpu")); tsh = torch.tensor(labs > 1.0)
    for ck in dict.fromkeys([best, last]):
        o = torch.load(AOUT / f"{ck}.pt", weights_only=False)
        if "bal_uns_f0" in o:      # DESIGN4 columns, val 93 run-years, seasonal target
            g = lambda k: o[k].double().mean().item(); c = o["cost_usd_t"].double()
            print(f"  [{ck}] val detail: cost without start costs {g('cost_usd_t') - g('cold_usd_t'):.1f} | unserved at 10000: {g('cost_usd_t') + 4.0 * g('uns_usd_t'):.1f} | unserved MWh with tank < 1 % / 1-5 % / above: "
                  f"{g('bal_uns_f0'):.1f} / {g('bal_uns_f1'):.1f} / {g('bal_uns_f5'):.1f} | teacher-short run-years ({int(tsh.sum())}) {c[tsh].mean():.1f}, not short ({int((~tsh).sum())}) {c[~tsh].mean():.1f}")
        tr = {m: get(AOUT / f"train14_{ck}__x{m:g}.pt", lambda m=m: run(st, act(ck), real_tr, share, rlo, rhi, m)) for m in (1.0, 1.1)}
        mt = min(tr, key=lambda m: tr[m]["cost_usd_t"].double().mean().item())
        print(f"  [{ck}] 14 real train runs: x1.0 {line(tr[1.0])} || x1.1 {line(tr[1.1])} -> month target chosen on train: x{mt:g}")
        v11 = get(AOUT / f"{ck}__x1.1.pt", lambda: run(st, act(ck), va, share, rlo, rhi, 1.1))
        vsb = get(AOUT / f"{ck}__sb.pt", lambda: run(st, act(ck), va, share, rlo, rhi, 1.0, sbspare=True))
        print(f"  [{ck}] val x1.1: {line(v11)} (seen {v11['cost_usd_t'].double()[seen].mean():.1f}) || val x1.0 + standby switch: {line(vsb)}")
        if torch.load(pol / f"{ck}.pt", map_location="cpu").get("info") == "F24":      # second column: val with ARTIFICIAL forecasts (the others use the archived real ones)
            from . import closed
            closed.FC_REAL = False; actors.clear()
            va_art = get(AOUT / f"{ck}__fcart.pt", lambda: run(st, act(ck), va, share, rlo, rhi, mt))
            closed.FC_REAL = True; actors.clear()
            print(f"  [{ck}] val x{mt:g} with artificial forecasts: {line(va_art)} (seen {va_art['cost_usd_t'].double()[seen].mean():.1f})")
        for m in (1.0, 1.1):
            e = get(AOUT / f"extra_{ck}__x{m:g}.pt", lambda m=m: dict(U=run(st, act(ck), urows, share, rlo, rhi, m), Y=run(stY, act(ck, stY), rY, share, rlo, rhi, m)))
            print(f"  [{ck}] reporting only, x{m:g}: 315 unused runs {line(e['U'])} | gap to LP {(e['U']['cost_usd_t'].double() - lc).mean():+.1f} || real 2014, 2015 x 31 plants {line(e['Y'])}", flush=True)
        actors.clear()


if __name__ == "__main__":
    main()
