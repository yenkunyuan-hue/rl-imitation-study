"""Evaluation only: finished policies run over the continuous year with ONE delivery per year.
The monthly requirement shown to the policy is recalculated at the start of each month from what is still owed for the year, without knowledge of the future:
  even:   r = remaining annual requirement / remaining hours of the year
  season: r = remaining annual requirement * share(month) / sum of the shares of the remaining months / hours of the month
share(month) = mean share of the year's production in that month, LP labels of TRAIN runs only.
r is clipped to the range of the label r seen in training; if the raw r is <= 0 (year already delivered) the methanol load is set to its minimum.
Cost = running + unserved (2000 USD/MWh) + cold starts + 5000 USD/t * max(0, annual requirement - annual production), per required tonne."""
import argparse, time
import torch
from . import params as P
from .store import Store
from .closed import Roll, make_actor
from .tables import EOUT

AOUT = P.ROOT / "out" / "eval_annual"
JOBS = [("ppo_B0_scratch", "none"), ("ppo_B24_imit", "pred"), ("sac_B0_scratch", "none"), ("sac_B0_imit", "none"), ("td3bc_B0_scratch", "none"), ("F0_tb72_600", "none"), ("F0_tb168_600", "none"), ("F1-24_tb72_600", "pred"), ("F1-48_tb168_600", "pred"), ("ppo_B0_imit", "none"), ("B0", "none"),
        ("F0_tb72_600_u2000", "none"), ("F0_tb72_600_s1", "none"), ("F0_tb72_600_s2", "none"), ("F1-24_tb72_600_s1", "pred"), ("F1-24_tb72_600_s2", "pred")]


@torch.no_grad()
def run(st, actor, rows, mode, share, rlo, rhi):
    B = len(rows); dev = st.dev
    roll = Roll(st, rows, torch.zeros_like(rows), st.n[rows], hard=True)
    n = st.n[rows].double(); req_y = n * P.D_MEOH / 1000.0
    midx = torch.full((B,), -1, dtype=torch.long, device=dev)
    tail = torch.flip(torch.cumsum(torch.flip(share, [0]), 0), [0])
    minload = torch.zeros(B, dtype=torch.bool, device=dev)
    rlog = torch.zeros(B, 12, device=dev); rraw = torch.zeros(B, 12, device=dev)
    tic = time.time()
    for k in range(roll.T):
        t = roll.t(k)
        start = st.h_in_month[rows, t] == 0
        if start.any():
            midx = midx + start.long()
            mi = midx.clamp(0, 11)
            rem = req_y - roll.acc["m_MeOH"] / 1000.0
            if mode == "even":
                raw = rem / (n - k).clamp(min=1.0)
            else:
                raw = rem * share[mi] / tail[mi] / st.m_len[rows, t].double()
            r = raw.clamp(rlo, rhi)
            roll.r = torch.where(start, r.to(roll.dt), roll.r)
            minload = torch.where(start, raw <= 0, minload)
            rlog[start, mi[start]] = r[start].float(); rraw[start, mi[start]] = raw[start].float()
        a = actor(roll, k).clone()
        a[:, 1] = torch.where(minload, torch.full_like(a[:, 1], P.M_MIN), a[:, 1])
        roll.step(k, a)
    sec = time.time() - tic
    a = roll.acc
    sh = (req_y - a["m_MeOH"] / 1000.0).clamp(min=0)
    return dict(rows=rows.cpu(), design=st.design[rows].cpu(), unseen=st.unseen[rows].cpu(), mode=mode,
                run_usd_t=(a["c_run"] / req_y).cpu(), uns_usd_t=(a["c_uns"] / req_y).cpu(), cold_usd_t=(a["c_cold"] / req_y).cpu(),
                short_t=sh.cpu(), cost_usd_t=((a["c_run"] + a["c_uns"] + a["c_cold"] + P.C_SHORT * sh) / req_y).cpu(),
                meoh_t=(a["m_MeOH"] / 1000.0).cpu(), uns_mwh=a["P_uns"].cpu(), cold=a["n_up"].cpu(), curt_share=(a["P_curt"] / a["supply"]).cpu(),
                minfill=roll.minfill.cpu(), fixed_usd_t=(st.fixed[rows] / 8760.0).cpu(), r=rlog.cpu(), r_raw=rraw.cpu(), share=share.cpu(), rlo=rlo, rhi=rhi, sec_per_year=sec / B)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only", default=""); a = ap.parse_args()
    dev = "cuda"; st = Store(dev)
    AOUT.mkdir(parents=True, exist_ok=True)
    tr = torch.nonzero(~st.is_val).flatten(); va = torch.nonzero(st.is_val).flatten()
    # monthly production of the labels: sum of m_MeOH over the hours of each month
    prod = torch.zeros(len(tr), 12, device=dev)
    for i0 in range(0, len(tr), 256):
        rr = tr[i0:i0 + 256]
        for k in range(12):
            L = int(st.m_hours[rr, k].max())
            ix = (st.m_start[rr, k][:, None] + torch.arange(L, device=dev)[None]) % st.n[rr][:, None]
            msk = torch.arange(L, device=dev)[None] < st.m_hours[rr, k][:, None]
            prod[i0:i0 + 256, k] = (st.m_MeOH[rr[:, None], ix] * msk).sum(1) / 1000.0
    sh_run = prod / prod.sum(1, keepdim=True)
    share = sh_run.mean(0).double()
    rl = st.r_label[tr]
    rlo, rhi = float(rl.min()), float(rl.max())
    print("share of the year's production per month, LP labels of the train runs (mean of", len(tr), "runs):", [round(x, 4) for x in share.tolist()])
    print("  same as a rate relative to an even year (share * 12 or by hours):", [round(x, 3) for x in (share * prod.sum(1).mean() / st.m_hours[tr].float().mean(0).double()).tolist()], "t/h")
    print("  spread between runs (std of the share):", [round(x, 4) for x in sh_run.std(0).tolist()])
    caps = st.caps[tr]; summer = sh_run[:, 5:9].sum(1)
    from .tables import spearman
    print("  does it depend on plant size? Spearman of the Jun-Sep share with wind, PV, modules, battery, tank:",
          [round(spearman(summer.cpu().numpy(), caps[:, j].cpu().numpy()), 2) for j in range(5)], "| Jun-Sep share mean", round(summer.mean().item(), 3), "min", round(summer.min().item(), 3), "max", round(summer.max().item(), 3))
    print(f"r is clipped to the label range of the train runs: [{rlo:.3f}, {rhi:.3f}]")
    torch.save(dict(share=share.cpu(), share_std=sh_run.std(0).cpu(), rlo=rlo, rhi=rhi), AOUT / "_profile.pt")
    for what, fut in JOBS:
        if a.only and what not in a.only.split(","):
            continue
        name = "F0_im" if what == "B0" else what
        if not (P.ROOT / "out" / "policy" / f"{what}.pt").exists() or not (EOUT / f"{name}.pt").exists():
            print("skip (not finished):", what); continue
        actor, _ = make_actor(st, what, fut, dev)
        for mode in ("even", "season"):
            if (AOUT / f"{name}__{mode}.pt").exists():
                continue
            o = run(st, actor, va, mode, share.to(dev), rlo, rhi)
            torch.save(o, AOUT / f"{name}__{mode}.pt")
            un = o["unseen"]; f = lambda q: o[q].double().mean().item()
            clo = (o["r_raw"] < rlo).float().mean().item(); chi = (o["r_raw"] > rhi).float().mean().item(); neg = (o["r_raw"] <= 0).float().mean().item()
            print(f"{name:20s} {mode:6s} annual cost {f('cost_usd_t'):7.1f} USD/t (seen {o['cost_usd_t'][~un].double().mean():.1f} / unseen {o['cost_usd_t'][un].double().mean():.1f}) | "
                  f"shortage {f('short_t'):6.1f} t/y | production {f('meoh_t'):7.1f} t | unserved {f('uns_mwh'):6.1f} MWh | cold {f('cold'):6.1f} | "
                  f"r clipped low {clo:.3f} high {chi:.3f} of months, r <= 0 in {neg:.3f} | mean r by month {[round(x, 2) for x in o['r'].mean(0).tolist()]} | {o['sec_per_year']:.2f} s/year", flush=True)


if __name__ == "__main__":
    main()
