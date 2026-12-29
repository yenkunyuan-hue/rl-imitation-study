"""Step 5: tables from the saved closed-loop evaluations (out/eval/*.pt), hard-hours report, saved hard states.
usage: python -m rl1.tables            (CPU only, small)
"""
import json

import numpy as np
import pandas as pd
import torch

from . import params as P
from .data import load, index

EOUT = P.ROOT / "out" / "eval"
HOUT = P.ROOT / "out" / "hard_states"
MIN_NEED = P.GAMMA * P.M_MIN / (P.PEM_A[0] + P.PEM_B[0] * P.M_PEM / P.P_MOD_MIN) + P.SP_MEOH * P.M_MIN    # MW
ORDER = ["rule", "label", "label_free", "B24_true", "B48_true", "B24_median", "B24_pred", "F0_im", "F0_cost", "F1-24_im", "F1-24_cost",
         "F1-48_im", "F1-48_cost", "F2-24_im", "F2-24_cost",
         "F0_tb168", "F0_tb168_600", "F0_tb72_600", "F1-24_tb168", "F1-24_tb168_600", "F1-24_tb72", "F1-24_tb72_600", "F1-48_tb168", "F1-48_tb168_600", "F2-24_tb168",
         "ppo_B0_scratch", "ppo_B0_imit", "sac_B0_scratch", "sac_B0_imit", "td3bc_B0_scratch", "ppo_B24_imit"]
NOTE = {"rule": "simple rule", "label": "label replay, hard-mode rules (NOT an upper bound: labels were made for annual delivery)",
        "label_free": "label replay with the labels' own unserved power (reference only; not allowed off-grid)",
        "B24_true": "B24, true future (reference, not a policy)", "B48_true": "B48, true future (reference, not a policy)",
        "B24_median": "B24, predicted median, no fine-tuning", "B24_pred": "B24, predicted quantiles, no fine-tuning",
        "F0_im": "F0 imitation only (= B0)", "F0_cost": "F0 after the cost step", "F1-24_im": "F1-24 imitation only", "F1-24_cost": "F1-24 after the cost step",
        "F1-48_im": "F1-48 imitation only", "F1-48_cost": "F1-48 after the cost step", "F2-24_im": "F2-24 imitation only", "F2-24_cost": "F2-24 after the cost step",
        "F0_cost": "F0 after the whole-month cost step (did not learn)",
        "F0_tb168": "F0 after the cost step, 168-h pieces", "F1-24_tb168": "F1-24 after the cost step, 168-h pieces",
        "F1-24_tb72": "F1-24 after the cost step, 72-h pieces", "F1-48_tb168": "F1-48 after the cost step, 168-h pieces",
        "F2-24_tb168": "F2-24 after the cost step, 168-h pieces",
        "ppo_B0_scratch": "standard RL: PPO from scratch", "ppo_B0_imit": "standard RL: PPO from the imitation weights",
        "sac_B0_scratch": "standard RL: SAC from scratch", "sac_B0_imit": "standard RL: SAC from the imitation weights",
        "td3bc_B0_scratch": "standard RL: TD3+BC", "ppo_B24_imit": "standard RL: PPO from F1-24 imitation, predicted quantiles"}


def rank(x):
    return pd.Series(x).rank().values


def spearman(a, b):
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def lull_mask(supply):
    """[R,T] bool: hour lies in a run of >= 24 h with supply below the minimum need"""
    low = (supply < MIN_NEED).numpy()
    out = np.zeros_like(low)
    for r in range(low.shape[0]):
        x = low[r]; d = np.diff(np.concatenate([[0], x.astype(np.int8), [0]]))
        for s, e in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
            if e - s >= 24:
                out[r, s:e] = True
    return torch.from_numpy(out)


def main():
    res = {p.stem: torch.load(p, weights_only=False) for p in sorted(EOUT.glob("*.pt")) if not p.stem.startswith("smoke")}
    names = [n for n in ORDER if n in res] + [n for n in res if n not in ORDER]
    if not names:
        print("no evaluations yet"); return
    pk = load(); idx = index()
    lines = []
    lines.append("Closed loop on val (real 2021-2023, 31 designs, whole years, hard mode, r = 1.0 t/h, monthly settlement at 5000 USD/t, unserved at 2000 USD/MWh).")
    lines.append("Cost = operating cost without fixed cost, USD per required tonne. Mean over runs. seen = 25 designs in training, unseen = 6 held out.")
    hdr = f"{'column':12s} {'set':7s} {'USD/t':>8s} {'shortage t/y':>12s} {'short months':>12s} {'unserved MWh':>12s} {'cold starts':>11s} {'curtailed':>9s} {'min tank':>8s}"
    lines.append(hdr)
    tab = {}
    for n in names:
        o = res[n]; un = o["unseen"]
        for lab, m in (("seen25", ~un), ("unseen6", un), ("all31", un | ~un)):
            f = lambda k: o[k][m].double().mean().item()
            tab[(n, lab)] = dict(cost=f("cost_usd_t"), short=f("short_t"), months=f("short_months"), uns=f("uns_mwh"), cold=f("cold"), curt=f("curt_share"), minfill=o["minfill"][m].min().item())
            t = tab[(n, lab)]
            lines.append(f"{n:12s} {lab:7s} {t['cost']:8.2f} {t['short']:12.1f} {t['months']:12.2f} {t['uns']:12.1f} {t['cold']:11.1f} {t['curt']:9.3f} {t['minfill']:8.3f}")
    lines.append("")
    lines.append("Rank correlation (Spearman) of the 31 designs' total cost (fixed + operating, mean of 3 years) with the label replay, and seconds per simulated year:")
    if "label" in res:
        def design_cost(o):
            df = pd.DataFrame(dict(d=o["design"].numpy(), c=(o["cost_usd_t"] + o["fixed_usd_t"]).numpy()))
            return df.groupby("d").c.mean().sort_index().values
        ref = design_cost(res["label"])
        for n in names:
            lines.append(f"{n:12s} rank corr {spearman(design_cost(res[n]), ref):+.3f}   {res[n]['sec_per_year']:.2f} s/year   ({NOTE.get(n, '')})")
    # ---------- hard hours ----------
    lines.append("")
    lines.append(f"Hard hours of each policy: its own tank fill below 15 %, or inside a lull (>= 24 h with wind + PV below {MIN_NEED:.2f} MW).")
    lines.append("Per run-year, within those hours: methanol t, unserved MWh, cold starts; label replay and simple rule summed over the SAME hours.")
    lines.append(f"{'column':12s} {'share of h':>10s} {'lull share':>10s} | {'MeOH t':>8s} {'uns MWh':>8s} {'cold':>6s} | {'label MeOH':>10s} {'uns':>6s} {'cold':>6s} | {'rule MeOH':>10s} {'uns':>6s} {'cold':>6s}")
    HOUT.mkdir(parents=True, exist_ok=True)
    if "label" in res and "rule" in res:
        rows = res["label"]["rows"]
        caps = pk["caps"][rows]
        lull = lull_mask(res["label"]["series"]["supply"])
        wfile = idx.weather_file.values[rows.numpy()]; traj = idx.traj_id.values[rows.numpy()]
        for n in names:
            S = res[n]["series"]
            assert torch.equal(res[n]["rows"], rows)
            H0 = torch.cat([pk["H_tank"][rows, pk["n_hours"][rows] - 1][:, None], S["H_tank"][:, :-1]], 1)   # tank at the start of the hour
            hard = (H0 / caps[:, 4:5].float() < 0.15) | lull
            R = len(rows)
            g = lambda nm, k: (res[nm]["series"][k] * hard).sum().item() / R
            lines.append(f"{n:12s} {hard.float().mean().item():10.3f} {lull.float().mean().item():10.3f} | {g(n, 'm_MeOH') / 1000:8.1f} {g(n, 'P_uns'):8.1f} {g(n, 'n_up'):6.1f} | "
                         f"{g('label', 'm_MeOH') / 1000:10.1f} {g('label', 'P_uns'):6.1f} {g('label', 'n_up'):6.1f} | {g('rule', 'm_MeOH') / 1000:10.1f} {g('rule', 'P_uns'):6.1f} {g('rule', 'n_up'):6.1f}")
            if n in ("label", "label_free"):
                continue
            # states at the start of every hard hour, for a possible later labelling elsewhere
            prev = lambda k, first: torch.cat([first[:, None], S[k][:, :-1]], 1)
            last = pk["n_hours"][rows] - 1
            st0 = {k: prev(k, pk[k][rows, last]) for k in ("E_bess", "H_tank", "m_MeOH", "n_on", "n_sb")}
            r_i, t_i = torch.nonzero(hard, as_tuple=True)
            np.savez_compressed(HOUT / f"{n}.npz", run=r_i.numpy().astype(np.int16), hour_index=t_i.numpy().astype(np.int16),
                                E_bess=st0["E_bess"][r_i, t_i].numpy(), H_tank=st0["H_tank"][r_i, t_i].numpy(), m_MeOH_prev=st0["m_MeOH"][r_i, t_i].numpy(),
                                n_on_prev=st0["n_on"][r_i, t_i].numpy(), n_sb_prev=st0["n_sb"][r_i, t_i].numpy(), in_lull=lull[r_i, t_i].numpy(),
                                run_traj_id=traj.astype(str), run_design_id=res[n]["design"].numpy(), run_weather_file=wfile.astype(str),
                                run_caps=caps.numpy(), caps_names=np.array(["C_wind_MW", "C_PV_MW", "N_PEM", "C_BESS_MWh", "C_H2_kg"]))
        lines.append(f"States at the hard hours saved to {HOUT}/<column>.npz (state at the start of the hour, plant, weather file, hour index).")
    txt = "\n".join(lines)
    print(txt)
    (P.ROOT / "out" / "results.txt").write_text(txt)
    json.dump({f"{k[0]}|{k[1]}": v for k, v in tab.items()}, open(P.ROOT / "out" / "results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
