"""Evaluation-only checks on finished policies: where is the gap to best possible?
(b) per design, with plant size; (c) per calendar month and by how much energy the month had.
The best-possible values exist per design and year only (external file), not per month, so (c) uses the label replay and the
energy bound of rl1/bound.py as the monthly references."""
import numpy as np
import pandas as pd
import torch
from . import params as P
from .data import load
from .tables import EOUT, spearman

POL = ["F0_tb168_600", "F1-24_tb72_600", "ppo_B0_imit"]
REF = ["label", "rule"]


def main():
    pk = load()
    res = {n: torch.load(EOUT / f"{n}.pt", weights_only=False) for n in POL + REF}
    o = res["label"]; rows = o["rows"]; des = o["design"].numpy(); yr = pk["source_year"][rows].numpy(); caps = pk["caps"][rows].numpy()
    bp = pd.read_csv(P.ROOT / "external" / "best_possible_monthly.csv", comment="#")
    key = {(int(d), int(y)): c for d, y, c, *_ in bp.itertuples(index=False)}
    bc = np.array([key[(int(d), int(y))] for d, y in zip(des, yr)])
    df = pd.DataFrame(dict(design=des, wind=caps[:, 0], pv=caps[:, 1], n_pem=caps[:, 2], bess=caps[:, 3], tank=caps[:, 4], unseen=o["unseen"].numpy(), best=bc))
    for n in POL + REF:
        assert torch.equal(res[n]["rows"], rows)
        df[n] = res[n]["cost_usd_t"].numpy() - bc
        df[n + "_uns"] = res[n]["uns_mwh"].numpy(); df[n + "_short"] = res[n]["short_t"].numpy()
    g = df.groupby("design").mean().sort_values("F0_tb168_600")
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 100)
    print("(b) gap to best possible per design, USD/t, mean of 2021-2023 (sorted by the gap of F0_tb168_600); plant sizes: wind MW, PV MW, modules, battery MWh, tank kg")
    print(g[["wind", "pv", "n_pem", "bess", "tank", "unseen", "best"] + POL + REF].round(1).to_string())
    print("\nSpearman correlation over the 31 designs of the gap with plant size (and with the best-possible cost itself):")
    for n in POL + REF:
        print(f"  {n:16s} " + "  ".join(f"{c} {spearman(g[n].values, g[c].values):+.2f}" for c in ["wind", "pv", "n_pem", "bess", "tank", "best"])
              + f"   | gap mean {g[n].mean():.1f}, min {g[n].min():.1f} (design {int(g[n].idxmin())}), max {g[n].max():.1f} (design {int(g[n].idxmax())})")
    print("  relative gap (gap / best-possible cost):")
    for n in POL + REF:
        rel = g[n] / g["best"]
        print(f"  {n:16s} " + "  ".join(f"{c} {spearman(rel.values, g[c].values):+.2f}" for c in ["wind", "pv", "n_pem", "bess", "tank", "best"]) + f"   | mean {rel.mean():.2f}, min {rel.min():.2f}, max {rel.max():.2f}")
    # ---------- (c) per month ----------
    b = torch.load(P.ROOT / "out" / "bound.pt", weights_only=False)
    assert torch.equal(b["rows"], rows)
    req, bound, E = b["req"], b["bound"], b["E"]
    n_h = o["series"]["m_MeOH"].shape[1]
    from .store import Store
    st = Store("cpu"); ms, mh = st.m_start[rows].long(), st.m_hours[rows].long()
    month = torch.full((len(rows), n_h), -1, dtype=torch.long)
    for k in range(12):
        for i in range(len(rows)):
            month[i, (torch.arange(int(mh[i, k])) + int(ms[i, k])) % n_h] = k
    oh = torch.nn.functional.one_hot(month, 12).double()
    agg = lambda x: torch.einsum("rh,rhk->rk", x.double(), oh)
    e_best = (req * 1000).clamp(min=1) * 0 + 1
    ratio = E / (req * 8.69)                                              # wind + PV energy / energy needed at best efficiency (8.69 MWh/t, see bound.py)
    hopeless = (req - bound) > 0.5
    cls = torch.where(hopeless, 2, torch.where(ratio < 1.3, 1, 0))
    names = ["enough energy (ratio >= 1.3)", "borderline (ratio < 1.3, bound >= requirement)", "hopeless (energy bound below requirement)"]
    M = {}
    for n in POL + REF:
        S = res[n]["series"]
        M[n] = dict(short=(req - agg(S["m_MeOH"]) / 1000.0).clamp(min=0), uns=agg(S["P_uns"]), cold=agg(S["n_up"]))
    R = len(rows)
    cost = lambda n, m: ((P.C_SHORT * M[n]["short"] + P.C_UNS * M[n]["uns"] + P.C_COLD * M[n]["cold"]) * m).sum().item() / R / 8760.0     # USD per required tonne of the year
    print("\n(c) by how much energy the month had. Monthly references: label replay and the energy bound (no monthly best-possible values exist).")
    print("    cost part = shortage + unserved + cold starts of those months, in USD per required tonne of the YEAR (running cost left out: about 91-94 for every policy)")
    print(f"{'class':50s} {'months/y':>8s} | " + " | ".join(f"{n:>16s}" for n in POL + REF) + " | proved unavoidable shortage t/y")
    for c in range(3):
        m = (cls == c).double()
        print(f"{names[c]:50s} {m.sum().item() / R:8.2f} | " + " | ".join(f"{cost(n, m):16.1f}" for n in POL + REF) + f" | {((req - bound).clamp(min=0) * m).sum().item() / R:.1f}")
        print(f"{'   shortage t/y':50s} {'':8s} | " + " | ".join(f"{(M[n]['short'] * m).sum().item() / R:16.1f}" for n in POL + REF))
        print(f"{'   unserved MWh/y':50s} {'':8s} | " + " | ".join(f"{(M[n]['uns'] * m).sum().item() / R:16.1f}" for n in POL + REF))
        print(f"{'   months with a shortage, share':50s} {'':8s} | " + " | ".join(f"{((M[n]['short'] > 0.5).double() * m).sum().item() / m.sum().item():16.2f}" for n in POL + REF))
    allm = torch.ones_like(req)
    print(f"{'all months':50s} {12.0:8.2f} | " + " | ".join(f"{cost(n, allm):16.1f}" for n in POL + REF))
    print("\n    per calendar month: cost part as above (USD per required tonne of the year), then energy ratio")
    for k in range(12):
        m = torch.zeros_like(req); m[:, k] = 1
        print(f"    month {k + 1:2d}: " + " | ".join(f"{n} {cost(n, m):6.1f}" for n in POL + REF) + f" | ratio {ratio[:, k].mean().item():.2f} | hopeless share {hopeless[:, k].double().mean().item():.2f}")


if __name__ == "__main__":
    main()
