"""Workbook rl1/out/RL_results.xlsx, regenerated from the evaluation files (out/eval/*.pt), the logs and out/jobs.json. No number is typed by hand.
usage: bash scripts/jobs_json.sh   (login node)   then   python -m rl1.xlsx   (CPU job)"""
import datetime, json, sys
import numpy as np
import pandas as pd
import torch

from . import params as P
from .data import load, index
from .tables import EOUT, lull_mask, spearman, MIN_NEED

sys.path.insert(0, str(P.ROOT / "vendor"))
import openpyxl
from openpyxl.styles import Font, Alignment

# eval file -> (group, what it is, sees, usable in practice, training job names)
POUT = P.ROOT / "out" / "policy"
REG = [
 ("rule", "baseline", "simple rule", "state only", "yes", []),
 ("label", "reference", "label replay, hard-mode rules", "whole year (LP)", "NO: needs the whole year in advance; NOT an upper bound (labels made for annual delivery)", []),
 ("label_free", "reference", "label replay with the labels' own unserved power", "whole year (LP)", "NO: off-grid plant cannot buy power; NOT an upper bound", []),
 ("B24_true", "reference", "imitation, true future 24 h", "past 48 h + TRUE next 24 h", "NO: sees the true future", ["B24"]),
 ("B48_true", "reference", "imitation, true future 48 h", "past 48 h + TRUE next 48 h", "NO: sees the true future", ["B48"]),
 ("B24_true_clip", "check", "B24 true future, state inputs clipped to training range", "past 48 h + TRUE next 24 h", "NO: sees the true future", ["B24"]),
 ("B24_median", "imitation only", "B24 with predicted median, no fine-tuning", "past 48 h + predicted median 24 h", "yes", ["A24", "B24"]),
 ("B24_pred", "imitation only", "B24 with predicted quantiles, no fine-tuning", "past 48 h + predicted quantiles 24 h", "yes", ["A24", "B24"]),
 ("F0_im", "imitation only", "F0 = B0, no future", "past 48 h", "yes", ["B0"]),
 ("B0_none_clip", "check", "F0 = B0, state inputs clipped to training range", "past 48 h", "yes", ["B0"]),
 ("F1-24_im", "imitation only", "F1-24, fine-tuned on predicted quantiles", "past 48 h + predicted quantiles 24 h", "yes", ["A24", "B24", "F1-24_im"]),
 ("F1-48_im", "imitation only", "F1-48, fine-tuned on predicted quantiles", "past 48 h + predicted quantiles 48 h", "yes", ["A48", "B48", "F1-48_im"]),
 ("F2-24_im", "imitation only", "F2-24, selector over 8 sampled paths + keep", "past 48 h + 8 sampled paths 24 h", "yes", ["A24", "B24", "F2-24_im"]),
 ("F0_cost", "cost step, whole month", "F0 after cost step (whole-month back-propagation, unstable)", "past 48 h", "yes", ["B0", "F0_cost"]),
 ("F0_tb168", "cost step, tb168", "F0 after cost step, 168-h pieces", "past 48 h", "yes", ["B0", "F0_tb168"]),
 ("F1-24_tb168", "cost step, tb168", "F1-24 after cost step, 168-h pieces", "past 48 h + predicted quantiles 24 h", "yes", ["A24", "B24", "F1-24_im", "F1-24_tb168"]),
 ("F1-48_tb168", "cost step, tb168", "F1-48 after cost step, 168-h pieces", "past 48 h + predicted quantiles 48 h", "yes", ["A48", "B48", "F1-48_im", "F1-48_tb168"]),
 ("F2-24_tb168", "cost step, tb168", "F2-24 selector after cost step, 168-h pieces", "past 48 h + 8 sampled paths 24 h", "yes", ["A24", "B24", "F2-24_im", "F2-24_tb168"]),
 ("F1-24_tb72", "cost step, tb72", "F1-24 after cost step, 72-h pieces", "past 48 h + predicted quantiles 24 h", "yes", ["A24", "B24", "F1-24_im", "F1-24_tb72"]),
 ("F0_tb168_600", "cost step, tb168", "F0, 168-h pieces, continued from update 250 by 300 more (new optimizer)", "past 48 h", "yes", ["B0", "F0_tb168", "F0_tb168_600"]),
 ("F1-24_tb168_600", "cost step, tb168", "F1-24, 168-h pieces, continued by 300 more updates (new optimizer)", "past 48 h + predicted quantiles 24 h", "yes", ["A24", "B24", "F1-24_im", "F1-24_tb168", "F1-24_tb168_600"]),
 ("F1-48_tb168_600", "cost step, tb168", "F1-48, 168-h pieces, continued by 300 more updates (new optimizer)", "past 48 h + predicted quantiles 48 h", "yes", ["A48", "B48", "F1-48_im", "F1-48_tb168", "F1-48_tb168_600"]),
 ("F1-24_tb72_600", "cost step, tb72", "F1-24, 72-h pieces, continued by 300 more updates (new optimizer)", "past 48 h + predicted quantiles 24 h", "yes", ["A24", "B24", "F1-24_im", "F1-24_tb72", "F1-24_tb72_600"]),
 ("F0_tb72_600", "cost step, tb72", "F0 after cost step, 72-h pieces, 600 updates in one run", "past 48 h", "yes", ["B0", "F0_tb72_600"]),
 ("F0_tb72_600_s1", "cost step, tb72", "F0, 72-h pieces, 600 updates, seed 1", "past 48 h", "yes", ["B0", "F0_tb72_600_s1"]),
 ("F0_tb72_600_s2", "cost step, tb72", "F0, 72-h pieces, 600 updates, seed 2", "past 48 h", "yes", ["B0", "F0_tb72_600_s2"]),
 ("F1-24_tb72_600_s1", "cost step, tb72", "F1-24, 72-h pieces, 600 updates in one run, seed 1", "past 48 h + predicted quantiles 24 h", "yes", ["A24", "B24", "F1-24_im", "F1-24_tb72_600_s1"]),
 ("F1-24_tb72_600_s2", "cost step, tb72", "F1-24, 72-h pieces, 600 updates in one run, seed 2", "past 48 h + predicted quantiles 24 h", "yes", ["A24", "B24", "F1-24_im", "F1-24_tb72_600_s2"]),
 ("F0_tb72_600_u2000", "cost step, tb72", "F0, 72-h pieces, 600 updates, unserved at 2000 USD/MWh in the training loss", "past 48 h", "yes", ["B0", "F0_tb72_600_u2000"]),
 ("ppo_B0_scratch", "standard RL", "PPO from scratch", "past 48 h", "yes", ["ppo_B0_scratch"]),
 ("ppo_B0_imit", "standard RL", "PPO from imitation weights (B0)", "past 48 h", "yes", ["B0", "ppo_B0_imit"]),
 ("sac_B0_scratch", "standard RL", "SAC from scratch", "past 48 h", "yes", ["sac_B0_scratch"]),
 ("sac_B0_imit", "standard RL", "SAC from imitation weights (B0)", "past 48 h", "yes", ["B0", "sac_B0_imit"]),
 ("td3bc_B0_scratch", "standard RL", "TD3+BC (data set as behaviour-cloning term, online)", "past 48 h", "yes", ["td3bc_B0_scratch"]),
 ("ppo_B24_imit", "standard RL", "PPO from F1-24 imitation weights, predicted quantiles", "past 48 h + predicted quantiles 24 h", "yes", ["A24", "B24", "F1-24_im", "ppo_B24_imit"]),
]


def sheet(wb, name, df, widths=None):
    ws = wb.create_sheet(name)
    ws.append(list(df.columns))
    for c in ws[1]:
        c.font = Font(bold=True); c.alignment = Alignment(wrap_text=True, vertical="top")
    for row in df.itertuples(index=False):
        ws.append([None if (isinstance(x, float) and np.isnan(x)) else (x.item() if hasattr(x, "item") else x) for x in row])
    ws.freeze_panes = "B2"
    for i, col in enumerate(df.columns):
        ws.column_dimensions[openpyxl.utils.get_column_letter(i + 1)].width = (widths or {}).get(col, max(10, min(60, len(str(col)) + 2)))
    return ws


STRUCT = [
 ("F0_tb72_600", "F0 (start of every structure; no future input)"),
 ("F0_tb72_ctrl_s0", "control: F0 cost step for 400 more updates, tank at the fixed 12.75 USD/kg, no critic"),
 ("D_w1_s0", "D: critic for the tank, unserved 10000 USD/MWh in training, extremes weight 1"),
 ("D_w3_s0", "D, extremes weight 3"), ("D_w5_s0", "D, extremes weight 5"),
 ("D2000_w1_s0", "D-2000: critic, unserved 2000 USD/MWh in training"),
 ("Dequal_w1_s0", "D-equal: critic, unserved 5000 USD/MWh = shortage 5000 USD/t in training"),
 ("A_truefuturemeans_ceiling_s0", "A: as D plus TRUE mean wind / PV of days 1, 2, 3, 4-7 as input (ceiling, not usable)"),
 ("Dyear_s0", "D-year: value of a tonne from the yearly balance + critic (unserved 2000)"),
 ("F0year_s0", "F0-year: value of a tonne from the yearly balance, no critic"),
 ("Dyearfade_s0", "D-year-fade: D-year, imitation weight faded out between update 200 and 300"),
]


def batch23(wb):
    """Batches 2 and 3, annual settlement (one delivery per year, unserved 2000 USD/MWh, shortage 5000 USD/t). Read from out/eval_annual2."""
    A2 = P.ROOT / "out" / "eval_annual2"
    ld = lambda f: torch.load(f, weights_only=False) if f.exists() else None
    held = torch.tensor(P.HELD_OUT)
    rows = []

    def add(structure, what, ck, upd, data, target, o, lc=None):
        if o is None:
            return
        m = lambda k: float(o[k].double().mean())
        r = {"structure": structure, "what": what, "checkpoint": ck, "update": upd, "data": data, "month target": target, "run-years": int(len(o["cost_usd_t"])),
             "cost USD/t": m("cost_usd_t"), "shortage t/y": m("short_t"), "unserved MWh/y": m("uns_mwh"), "cold starts/y": m("cold"), "hours with an empty tank": m("empty_h"),
             "cost with unserved at 10000 USD/MWh": m("cost_usd_t") + 4.0 * m("uns_usd_t")}
        if "design" in o and data.startswith("val"):
            un = (o["design"][:, None] == held[None]).any(1)
            r["cost, 25 seen plants"] = float(o["cost_usd_t"].double()[~un].mean()); r["cost, 6 unseen plants"] = float(o["cost_usd_t"].double()[un].mean())
        if lc is not None:
            r["gap to the LP label USD/t"] = float((o["cost_usd_t"].double() - lc).mean())
        rows.append(r)

    lab = ld(A2 / "extra_label.pt"); lc = lab["cost_usd_t"].double() if lab else None
    add("LP label replay", "reference: solved with the whole year known", "", "", "315 unused runs (reporting only)", "-", lab, lc)
    for base, what in STRUCT:
        cks = [base + x for x in ["", "_last", "_b10k"] + [f"_u{u}" for u in range(50, 401, 50)] if (A2 / f"{base}{x}.pt").exists()]
        if not cks:
            continue
        sc = {}
        for ck in cks:
            o = ld(A2 / f"{ck}.pt"); un = (o["design"][:, None] == held[None]).any(1); sc[ck] = float(o["cost_usd_t"].double()[~un].mean())
        best = min(sc, key=sc.get); last = base + "_last" if base + "_last" in sc else best
        for ck in cks:
            pf = POUT / f"{ck}.pt"
            upd = torch.load(pf, map_location="cpu").get("step") if pf.exists() else ""
            tag = "chosen on annual val (seen plants)" if ck == best else ("last" if ck == last else "other checkpoint")
            add(base, what, f"{ck} [{tag}]", upd, "val 2021-2023 x 31 plants", "seasonal shares", ld(A2 / f"{ck}.pt"))
            if ck in (best, last):
                add(base, what, f"{ck} [{tag}]", upd, "val 2021-2023 x 31 plants", "seasonal shares x1.1", ld(A2 / f"{ck}__x1.1.pt"))
                add(base, what, f"{ck} [{tag}]", upd, "val 2021-2023 x 31 plants", "seasonal shares + standby switch", ld(A2 / f"{ck}__sb.pt"))
                for mlt in ("1", "1.1"):
                    add(base, what, f"{ck} [{tag}]", upd, "14 real train runs (the month target is chosen here)", f"seasonal shares x{mlt}", ld(A2 / f"train14_{ck}__x{mlt}.pt"))
                    e = ld(A2 / f"extra_{ck}__x{mlt}.pt")
                    if e:
                        add(base, what, f"{ck} [{tag}]", upd, "315 unused runs: unseen weather and plants (reporting only)", f"seasonal shares x{mlt}", e["U"], lc)
                        add(base, what, f"{ck} [{tag}]", upd, "real 2014 + 2015 x 31 plants (reporting only)", f"seasonal shares x{mlt}", e["Y"])
    for f, nm in (("tankrule2_free_all.pt", "tank rule: reserve 10 %, used up in 1 h, idle modules always on standby"),
                  ("tankrule2_free_sb_all.pt", "tank rule + standby only with spare power"), ("tankrule2_pow_sb_all.pt", "tank rule + methanol limited to power at hand + standby only with spare power")):
        v = ld(A2 / f)
        if v:
            g = lambda k: float(torch.as_tensor(v[k]).double().mean())
            rows.append({"structure": "tank rule (no network)", "what": nm + "; two numbers tuned on 14 real train years x 31 plants", "data": "val 2021-2023 x 31 plants", "month target": "-", "run-years": int(len(v["cost"])),
                         "cost USD/t": g("cost"), "shortage t/y": g("short"), "unserved MWh/y": g("uns"), "cold starts/y": g("cold"), "hours with an empty tank": g("empty")})
    sheet(wb, "batch 2-3 (annual)", pd.DataFrame(rows), {"structure": 30, "what": 70, "checkpoint": 48, "data": 52, "month target": 30})


def main():
    pk, idx = load(), index()
    jobs = json.load(open(P.ROOT / "out" / "jobs.json")) if (P.ROOT / "out" / "jobs.json").exists() else {}
    res = {p.stem: torch.load(p, weights_only=False) for p in sorted(EOUT.glob("*.pt")) if not p.stem.startswith("smoke")}
    reg = REG + [(n, "other", n, "", "", []) for n in res if n not in [r[0] for r in REG]]
    ref = None
    def dcost(o):
        return pd.DataFrame(dict(d=o["design"].numpy(), c=(o["cost_usd_t"] + o["fixed_usd_t"]).numpy())).groupby("d").c.mean().sort_index().values
    if "label" in res:
        ref = dcost(res["label"])
    rows, by, hard = [], [], []
    lull = lull_mask(res["label"]["series"]["supply"]) if "label" in res else None
    for name, group, what, sees, usable, tj in reg:
        o = res.get(name)
        js = [jobs.get(j) for j in tj if jobs.get(j)]
        evj = jobs.get("ev_" + name)
        if o is not None:
            status = "finished"
        else:
            sts = [j["state"] for j in ([jobs[j] for j in tj if j in jobs] + ([evj] if evj else []))]
            status = "failed" if any(s in ("FAILED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL") for s in sts) else "running" if "RUNNING" in sts else "waiting" if sts else "not submitted"
        r = dict(policy=name, group=group, what=what, sees=sees, usable_in_practice=usable)
        if o is not None:
            un = o["unseen"]; f = lambda k, m=None: o[k][m if m is not None else slice(None)].double().mean().item()
            r.update({"cost USD/t all 31": f("cost_usd_t"), "cost USD/t seen 25": f("cost_usd_t", ~un), "cost USD/t unseen 6": f("cost_usd_t", un),
                      "cost USD/t all 31, unserved priced at 10000 USD/MWh": f("cost_usd_t") + 4.0 * f("uns_usd_t"), "shortage t/y": f("short_t"), "short months /y": f("short_months"), "unserved MWh/y": f("uns_mwh"), "cold starts /y": f("cold"),
                      "curtailed share": f("curt_share"), "lowest tank fill": o["minfill"].min().item(),
                      "rank corr 31 designs vs label replay": spearman(dcost(o), ref) if ref is not None else None, "s per simulated year": o["sec_per_year"]})
            yr = pk["source_year"][o["rows"]].numpy()
            df = pd.DataFrame(dict(policy=name, year=yr, design=o["design"].numpy(), unseen_design=o["unseen"].numpy(), cost_usd_t=o["cost_usd_t"].numpy(),
                                   running_usd_t=o["run_usd_t"].numpy(), unserved_usd_t=o["uns_usd_t"].numpy(), cold_usd_t=o["cold_usd_t"].numpy(), shortage_usd_t=o["short_usd_t"].numpy(),
                                   shortage_t=o["short_t"].numpy(), short_months=o["short_months"].numpy(), unserved_mwh=o["uns_mwh"].numpy(), cold_starts=o["cold"].numpy(),
                                   curtailed_share=o["curt_share"].numpy(), lowest_tank_fill=o["minfill"].numpy(), methanol_t=o["meoh_t"].numpy(), fixed_usd_t=o["fixed_usd_t"].numpy()))
            by.append(df)
            if lull is not None and "rule" in res and "series" in o and torch.equal(o["rows"], res["label"]["rows"]):
                rr = o["rows"]; caps = pk["caps"][rr]; S = o["series"]
                H0 = torch.cat([pk["H_tank"][rr, pk["n_hours"][rr] - 1][:, None], S["H_tank"][:, :-1]], 1)
                hm = (H0 / caps[:, 4:5].float() < 0.15) | lull
                R = len(rr); g = lambda nm, k: (res[nm]["series"][k] * hm).sum().item() / R
                hard.append({"policy": name, "share of hours hard": hm.float().mean().item(), "share of hours in a lull": lull.float().mean().item(),
                             "tank < 15 % share": (H0 / caps[:, 4:5].float() < 0.15).float().mean().item(),
                             "methanol t/y in hard hours": g(name, "m_MeOH") / 1000, "unserved MWh/y in hard hours": g(name, "P_uns"), "cold starts /y in hard hours": g(name, "n_up"),
                             "label replay, same hours: methanol t/y": g("label", "m_MeOH") / 1000, "label replay, same hours: unserved MWh/y": g("label", "P_uns"),
                             "label replay, same hours: cold starts": g("label", "n_up"), "simple rule, same hours: methanol t/y": g("rule", "m_MeOH") / 1000,
                             "simple rule, same hours: unserved MWh/y": g("rule", "P_uns"), "simple rule, same hours: cold starts": g("rule", "n_up")})
        cp = POUT / f"{name}.pt"
        if group.startswith("cost step") and cp.exists() and name.startswith("F") and not name.startswith("F2"):
            sel = torch.load(cp, weights_only=False, map_location="cpu").get("step")
            prev = {"F0_tb168_600": 250, "F1-24_tb168_600": 300, "F1-48_tb168_600": 300, "F1-24_tb72_600": 300}.get(name, 0)
            r["cost-step updates run (total)"] = prev + (600 if "tb72_600" in name and prev == 0 else 300)
            r["updates of the selected checkpoint (total)"] = prev + sel if sel is not None else None
        r.update({"training hours (sum of its training jobs)": round(sum(j["hours"] for j in js), 2) if js else None, "GPU type": ", ".join(sorted({j["gpu"] for j in js if j["gpu"]})) or None,
                  "seed": (int(name[-1]) if name[-3:-1] == "_s" else 0) if tj else None, "status": status,
                  "remark": {"reference": "reference only", "check": "evaluation-only check"}.get(group, "")})
        rows.append(r)
    # ---- "best possible, monthly": external lower bound, supplied as a file (not computed on this machine) ----
    ext = P.ROOT / "external" / "best_possible_monthly.csv"
    if ext.exists() and "label" in res:
        bp = pd.read_csv(ext, comment="#")
        o = res["label"]; un = o["unseen"].numpy(); des = o["design"].numpy(); yr = pk["source_year"][o["rows"]].numpy()
        key = {(int(d), int(y)): (c, sh, u) for d, y, c, sh, u in bp.itertuples(index=False)}
        bc = np.array([key[(int(d), int(y))][0] for d, y in zip(des, yr)]); bs = np.array([key[(int(d), int(y))][1] for d, y in zip(des, yr)])
        bu = np.array([key[(int(d), int(y))][2] for d, y in zip(des, yr)]); fx = o["fixed_usd_t"].numpy()
        NAME = "best possible, monthly (sees the future, lower bound)"
        btot = pd.DataFrame(dict(d=des, c=bc + fx)).groupby("d").c.mean().sort_index()
        brank = btot.rank().astype(int)                                   # 1 = cheapest design by the best-possible total cost
        rule = res["rule"]["cost_usd_t"].double().mean().item() if "rule" in res else None
        best = float(bc.mean())
        for r in rows:
            oo = res.get(r["policy"])
            if oo is None or not torch.equal(oo["rows"], o["rows"]):
                continue
            c = oo["cost_usd_t"].numpy()
            r["gap to best possible USD/t"] = float(c.mean() - best)
            if rule is not None:
                r["share of the way from the simple rule to best possible"] = (rule - float(c.mean())) / (rule - best)
            tot = pd.DataFrame(dict(d=des, c=c + fx)).groupby("d").c.mean().sort_index()
            r["rank corr 31 designs vs best possible"] = spearman(tot.values, btot.values)
            ch = int(tot.idxmin())
            r["design it would choose (lowest total cost)"] = ch
            r["true best-possible rank of that design (1 = best of 31)"] = int(brank[ch])
            r["runs below the lower bound (must be 0)"] = int((c < bc - 0.01).sum())
        ch = int(btot.idxmin())
        rows.append({"policy": "best_possible_monthly", "group": "reference (external)", "what": NAME, "sees": "whole year (LP relaxation, monthly delivery)",
                     "usable_in_practice": "NO: sees the future; lower bound of the cost of every policy", "cost USD/t all 31": best,
                     "cost USD/t seen 25": float(bc[~un].mean()), "cost USD/t unseen 6": float(bc[un].mean()), "cost USD/t all 31, unserved priced at 10000 USD/MWh": best + 4.0 * float(bu.mean()) * P.C_UNS / 8760.0, "shortage t/y": float(bs.mean()),
                     "short months /y": 5.6, "unserved MWh/y": float(bu.mean()), "rank corr 31 designs vs label replay": spearman(btot.values, ref) if ref is not None else None,
                     "gap to best possible USD/t": 0.0, "share of the way from the simple rule to best possible": 1.0, "rank corr 31 designs vs best possible": 1.0,
                     "design it would choose (lowest total cost)": ch, "true best-possible rank of that design (1 = best of 31)": 1, "status": "supplied",
                     "remark": "computed elsewhere and supplied as rl1/external/best_possible_monthly.csv; not computed or verified on this machine; "
                               "LP relaxation, no cold-start or standby cost, start state = label's last hour, free end; short months as stated by the supplier"})
        by.append(pd.DataFrame(dict(policy="best_possible_monthly", year=yr, design=des, unseen_design=un, cost_usd_t=bc, shortage_t=bs, unserved_mwh=bu, fixed_usd_t=fx)))
        for df in by:
            if len(df) == len(bc) and (df.design.values == des).all() and (df.year.values == yr).all():
                df["gap_to_best_possible_usd_t"] = df.cost_usd_t.values - bc
        print("best possible:", round(best, 2), "| policies with runs below the bound:", {r["policy"]: r["runs below the lower bound (must be 0)"] for r in rows if r.get("runs below the lower bound (must be 0)")})
        print("chosen designs:", {r["policy"]: (r.get("design it would choose (lowest total cost)"), r.get("true best-possible rank of that design (1 = best of 31)")) for r in rows if r.get("design it would choose (lowest total cost)") is not None})
        print("share of the way:", {r["policy"]: round(r["share of the way from the simple rule to best possible"], 3) for r in rows if r.get("share of the way from the simple rule to best possible") is not None})
        print("rank corr vs best possible:", {r["policy"]: round(r["rank corr 31 designs vs best possible"], 3) for r in rows if r.get("rank corr 31 designs vs best possible") is not None})
    wb = openpyxl.Workbook(); wb.remove(wb.active)
    sheet(wb, "Summary (monthly)", pd.DataFrame(rows), {"policy": 18, "group": 22, "what": 52, "sees": 36, "usable_in_practice": 40})
    if by:
        sheet(wb, "By year, design (monthly)", pd.concat(by))
    if hard:
        sheet(wb, "Hard hours (monthly)", pd.DataFrame(hard), {"policy": 18})
    # ---- annual settlement: one delivery per year (the final target); monthly targets are only a training device ----
    AOUT = P.ROOT / "out" / "eval_annual"
    if "label_free" in res and "rule" in res:
        REQ = 8760.0 * P.D_MEOH / 1000.0
        what = {r_[0]: r_[2] for r_ in reg}; grp = {r_[0]: r_[1] for r_ in reg}
        def ann(o):
            if "mode" in o:
                return o["cost_usd_t"].double().numpy(), o["short_t"].double().numpy()
            sh = (REQ - o["meoh_t"].double()).clamp(min=0)
            return ((o["run_usd_t"] + o["uns_usd_t"] + o["cold_usd_t"]).double() + P.C_SHORT * sh / REQ).numpy(), sh.numpy()
        o0 = res["label_free"]; des0 = o0["design"].numpy(); fx0 = o0["fixed_usd_t"].numpy(); un0 = o0["unseen"].numpy()
        refc, _ = ann(o0); rulec, _ = ann(res["rule"])
        rtot = pd.DataFrame(dict(d=des0, c=refc + fx0)).groupby("d").c.mean().sort_index(); rrank = rtot.rank().astype(int)
        items = [(n, "monthly target r = 1.0 (as trained), re-priced per year", res[n]) for n in [r_[0] for r_ in reg] if n in res]
        if AOUT.exists():
            for f in sorted(AOUT.glob("*__*.pt")):
                n, mode = f.stem.split("__")
                items.append((n, {"even": "annual target, even: remaining requirement / remaining hours", "season": "annual target, seasonal: remaining requirement by the labels' monthly profile",
                                 "T1": "annual target, T1: remaining requirement x share predicted by the month target network", "T2": "annual target, T2: 80 % quantile of this month's production predicted by the month target network"}.get(mode, mode),
                              torch.load(f, weights_only=False, map_location="cpu")))
        arows = []
        for n, sched, o in items:
            if not torch.equal(o["rows"], o0["rows"]):
                continue
            c, sh = ann(o); un = o["unseen"].numpy()
            tot = pd.DataFrame(dict(d=des0, c=c + fx0)).groupby("d").c.mean().sort_index(); ch = int(tot.idxmin())
            r = {"policy": n, "group": grp.get(n, ""), "what": what.get(n, n), "requirement shown to the policy": sched,
                 "annual cost USD/t all 31": float(c.mean()), "seen 25": float(c[~un].mean()), "unseen 6": float(c[un].mean()),
                 "annual shortage t/y": float(sh.mean()), "production t/y (requirement 8760)": float(o["meoh_t"].double().mean()), "share of years with a shortage": float((sh > 0.5).mean()),
                 "unserved MWh/y": float(o["uns_mwh"].double().mean()), "cold starts /y": float(o["cold"].double().mean()),
                 "annual cost, unserved priced at 10000 USD/MWh": float(c.mean() + 4.0 * o["uns_usd_t"].double().mean().item()),
                 "gap to the LP label (annual, full foresight) USD/t": float(c.mean() - refc.mean()),
                 "share of the way from the simple rule to the LP label": float((rulec.mean() - c.mean()) / (rulec.mean() - refc.mean())),
                 "rank corr 31 designs, total annual cost vs LP label": spearman(tot.values, rtot.values),
                 "design it would choose": ch, "true rank of that design by the LP label (1 = best of 31)": int(rrank[ch])}
            if "mode" in o:
                r["months with r clipped low"] = float((o["r_raw"] < o["rlo"]).float().mean()); r["months with r clipped high"] = float((o["r_raw"] > o["rhi"]).float().mean())
                r["months with r <= 0 (minimum load forced)"] = float((o["r_raw"] <= 0).float().mean())
                for k in range(12):
                    r[f"mean r month {k + 1}"] = float(o["r"][:, k].mean())
            arows.append(r)
        adf = pd.DataFrame(arows)
        sheet(wb, "annual settlement", adf, {"policy": 20, "group": 22, "what": 48, "requirement shown to the policy": 58})
        pd.set_option("display.width", 300); pd.set_option("display.max_rows", 200); pd.set_option("display.max_colwidth", 30)
        print(adf[["policy", "requirement shown to the policy", "annual cost USD/t all 31", "seen 25", "unseen 6", "annual shortage t/y", "production t/y (requirement 8760)", "unserved MWh/y", "cold starts /y",
                   "annual cost, unserved priced at 10000 USD/MWh", "share of the way from the simple rule to the LP label", "rank corr 31 designs, total annual cost vs LP label",
                   "design it would choose", "true rank of that design by the LP label (1 = best of 31)"]].round(3).to_string(header=["policy", "sched", "annual", "seen", "unseen", "short", "prod", "uns", "cold", "at10000", "share", "rank", "pick", "truerank"]))
        if (AOUT / "_profile.pt").exists():
            pf = torch.load(AOUT / "_profile.pt", weights_only=False)
            sheet(wb, "annual profile", pd.DataFrame({"month": list(range(1, 13)), "share of the year's production (LP labels, train runs)": pf["share"].tolist(), "std between runs": pf["share_std"].tolist()}))
    pr = []
    for H in (24, 48):
        f = P.ROOT / "out" / "forecast" / f"A{H}_report.json"
        if f.exists():
            for k, m in json.load(open(f)).items():
                var, lead = k.split("_")
                pr.append({"module": f"A{H}", "variable": var, "lead time h": lead, "MAE model (median)": m[0], "MAE persistence": m[1], "MAE season-and-hour average": m[2],
                           "skill vs persistence": 1 - m[0] / m[1], "skill vs season-and-hour": 1 - m[0] / m[2], "coverage of 10-90 % interval (target 0.80)": m[3],
                           "mean width of interval": m[5], "pinball loss": m[4]})
    sheet(wb, "Prediction module", pd.DataFrame(pr if pr else [{"note": "prediction reports not finished yet"}]))
    rm = [
        ("Generated", datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC") + " by rl1/rl1/xlsx.py from rl1/out/eval/*.pt; do not edit numbers by hand"),
        ("Plant", "single site Kasso, off-grid power-to-methanol, 31 designs (5 capacities); equations and parameters from the MILP data set (params.json)"),
        ("Evaluation", "closed loop in the hard-mode simulator: the policy runs whole years by itself, one decision per hour; every limit is enforced; unserved power only as the last resort"),
        ("Evaluation data", "val = real weather 2021, 2022, 2023 x 31 designs = 93 run-years. seen = 25 designs used in training, unseen = 6 held out (2, 10, 13, 20, 25, 30)"),
        ("Training data", "train split without the 6 held-out designs: 1317 run-years (14 real years 2005-2013, 2016-2020 and 1303 synthetic years made from 2005-2020)"),
        ("Test data", "real 2024 and 2025 are not read anywhere in this batch"),
        ("Model selection", "on val (same years as the evaluation, so val numbers are slightly optimistic)"),
        ("FINAL TARGET", "delivery once a YEAR (decision of 2026-12-25). Sheet 'annual settlement': one shortage per year = max(0, 8760 t - annual production); reference = the LP label "
                         "(annual delivery, full foresight, may buy unserved power = label_free). Monthly settlement was only a training device; sheets marked (monthly) use it"),
        ("annual target runs", "evaluation only: the finished policies run the continuous year; the monthly requirement they see is recalculated at each month start from what is still owed "
                               "(even or by the labels' seasonal profile), clipped to the label range of training; policies were NOT retrained for this"),
        ("Settlement (monthly sheets)", "per calendar month: 5000 USD per tonne below 1.0 t/h x hours of the month. Start state = the label's state of the last hour of the year (cyclic)"),
        ("cost USD/t", "operating cost without fixed cost per required tonne: water + CO2 feed + 0.01 USD/MWh electrolyser + 2000 USD/MWh unserved + 128.75 USD per cold start + 5000 USD/t shortage"),
        ("shortage t/y, short months", "tonnes below the monthly requirement summed over the year; number of months with more than 0.5 t shortage"),
        ("unserved MWh/y", "power the plant needed but did not have (off-grid: does not exist; charged 2000 USD/MWh)"),
        ("curtailed share", "wind + PV energy not used / available"),
        ("rank corr", "Spearman rank correlation of the 31 designs' total cost (fixed + operating, mean of the 3 years) with the label replay (hard-mode rules)"),
        ("Hard hours", f"the policy's own tank fill below 15 % at the start of the hour, or the hour lies in a lull: at least 24 consecutive hours with wind + PV below {MIN_NEED:.2f} MW; label replay and rule are summed over the same hours"),
        ("label replay", "the LP/MILP actions replayed; solved with the whole year known and for ANNUAL delivery, so it is neither usable in practice nor an upper bound under monthly settlement"),
        ("true-future references", "B24_true / B48_true see the real next 24 / 48 h: reference only"),
        ("standard RL", "PPO, SAC, TD3+BC trained in the hard-mode simulator on monthly episodes; hourly reward = -(running + unserved + cold starts) - 5000 x change of max(0, shortfall so far); discount 0.998"),
        ("training hours / GPU", "wall time of the training jobs behind the policy (from the scheduler), including the stages it starts from; one seed (0) each"),
    ]
    sheet(wb, "Read me", pd.DataFrame(rm, columns=["item", "meaning"]), {"item": 28, "meaning": 150})
    out = P.ROOT / "out" / "RL_results.xlsx"
    try:
        batch23(wb)
    except Exception as e:                                   # the older sheets must not be lost if a new file is missing
        sheet(wb, "batch 2-3 (annual)", pd.DataFrame([{"note": f"not built: {e!r}"}]))
    wb.save(out)
    print("saved", out, "| policies with results:", [r["policy"] for r in rows if r["status"] == "finished"])


if __name__ == "__main__":
    main()
