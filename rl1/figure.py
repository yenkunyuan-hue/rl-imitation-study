"""Figure: one long lull on val (design 0): methanol load, tank fill, predicted interval. Static PNG.
usage: python -m rl1.figure      (CPU only)"""
import re
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import params as P
from .data import load, index

E = P.ROOT / "out" / "eval"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"label replay": "#257de0", "F0, cost step 168 h": "#f47230", "F1-24, cost step 72 h": "#00b894", "F0, imitation only": "#8a8a8a"}    # first three slots of the validated default palette


def pick(*names):
    for n in names:
        if (E / f"{n}.pt").exists():
            return n, torch.load(E / f"{n}.pt", weights_only=False)
    return None, None


def main():
    pk, idx = load(), index()
    cols = {"F0, imitation only": pick("F0_im"), "label replay": pick("label"), "F0, cost step 168 h": pick("F0_tb168"), "F1-24, cost step 72 h": pick("F1-24_tb72")}
    cols = {k: v for k, v in cols.items() if v[1] is not None}
    ref = cols["label replay"][1]
    rows = ref["rows"]
    cand = torch.nonzero(ref["design"] == 0).flatten()
    W = 24 * 14
    sup = ref["series"]["supply"][cand]
    roll = sup.unfold(1, W, 24).mean(2)
    j = int(roll.min(1).values.argmin()); s = int(roll[j].argmin()) * 24
    r = int(cand[j]); run = int(rows[r]); sl = slice(s, s + W)
    caps = pk["caps"][run]
    days = np.arange(W) / 24.0
    fig, ax = plt.subplots(4, 1, figsize=(10, 9.5), sharex=True, dpi=150)
    for a in ax:
        a.grid(True, color=GRID, lw=0.6); a.set_axisbelow(True)
        for sp in ("top", "right"): a.spines[sp].set_visible(False)
        for sp in ("left", "bottom"): a.spines[sp].set_color(GRID)
        a.tick_params(colors=INK2, labelsize=9)
    ax[0].fill_between(days, 0, sup[j, sl].numpy(), color="#bdbdbd", lw=0)
    ax[0].axhline(2.17, color=INK2, lw=1, ls="--"); ax[0].text(days[-1], 2.17, " minimum need 2.17 MW", va="bottom", ha="right", fontsize=8, color=INK2)
    ax[0].set_ylabel("wind + PV, MW", color=INK2, fontsize=9)
    for name, (tag, o) in cols.items():
        S = o["series"]
        ls = "--" if "imitation" in name else "-"
        ax[1].plot(days, S["m_MeOH"][r, sl].numpy(), color=COL[name], lw=1.5 if ls == "--" else 2, ls=ls, label=name)
        ax[2].plot(days, (S["H_tank"][r, sl] / caps[4]).numpy(), color=COL[name], lw=1.5 if ls == "--" else 2, ls=ls)
    ax[1].set_ylabel("methanol load, kg/h", color=INK2, fontsize=9); ax[1].set_ylim(0, 1300)
    ax[2].set_ylabel("tank fill, share", color=INK2, fontsize=9); ax[2].set_ylim(0, 1)
    ax[1].legend(loc="upper center", ncol=4, frameon=False, fontsize=9, labelcolor=INK, bbox_to_anchor=(0.5, 1.22))
    # predicted interval of the next-24-h mean wind capacity factor
    traj = list(dict.fromkeys(idx.traj_id))
    w = traj.index(idx.traj_id[run])
    F = P.ROOT / "out" / "forecast"
    done = False
    for f in sorted(F.glob("wids_A24_s*of*.npy")):
        if not re.fullmatch(r"wids_A24_s\d+of\d+\.npy", f.name): continue
        ids = np.load(f)
        if w in ids:
            q = np.load(str(f).replace("wids_", "q_"), mmap_mode="r")[int(np.nonzero(ids == w)[0][0]), s:s + W, 0, 0].astype(np.float32) / 255
            cf = pk["cf_wind"][run].numpy(); n = int(pk["n_hours"][run])
            truth = np.array([cf[(np.arange(t + 1, t + 25)) % n].mean() for t in range(s, s + W)])
            ax[3].fill_between(days, q[:, 0], q[:, 8], color="#bdbdbd", lw=0, label="predicted 10-90 %")
            ax[3].plot(days, q[:, 4], color=INK2, lw=1.5, label="predicted median")
            ax[3].plot(days, truth, color=INK, lw=2, label="what happened")
            ax[3].legend(loc="upper left", ncol=3, frameon=False, fontsize=9, labelcolor=INK)
            done = True
    ax[3].set_ylabel("mean wind capacity factor\nof the next 24 h", color=INK2, fontsize=9)
    ax[3].set_xlabel(f"days from hour {s} of {idx.traj_id[run]}", color=INK2, fontsize=9)
    fig.suptitle(f"Longest lull on val, design 0 ({idx.traj_id[run]}): the two weeks with the least wind + PV", x=0.02, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = P.ROOT / "out" / "lull.png"
    fig.savefig(out, facecolor="white")
    print("saved", out, "interval panel:", done, "columns:", {k: v[0] for k, v in cols.items()})


if __name__ == "__main__":
    main()
