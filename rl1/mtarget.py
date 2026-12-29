"""DESIGN2 section 6: month target network, and its evaluation with finished policies (no policy training).

The network learns from the LP labels of the TRAIN runs. Input at the start of month m: 5 capacities, month, daily mean cf_wind and cf_pv of the
30 days before the month (days before the start of the year are unknown and set to the train mean), remaining annual amount per remaining hour.
Output: production rate (t/h) of month m and of every later month, mean and 80 % quantile.
  T1: month target = remaining annual amount x predicted share of this month among the remaining months
  T2: month target = min(predicted 80 % quantile of this month's production, remaining annual amount)
What is missed stays in the remaining amount and moves on. r = target / hours of the month, clipped to the label range as before.

usage: python -m rl1.mtarget [--policies F0_tb72_600,F0_tb72_600_s1,F0_tb72_600_s2]
"""
import argparse
import time

import torch
import torch.nn as nn

from . import params as P
from .store import Store, D0
from .closed import Roll, make_actor

AOUT = P.ROOT / "out" / "eval_annual"
OUT = P.ROOT / "out" / "mtarget"


def month_prod(st, rows):
    dev = st.dev
    prod = torch.zeros(len(rows), 12, device=dev)
    for i0 in range(0, len(rows), 256):
        rr = rows[i0:i0 + 256]
        for k in range(12):
            L = int(st.m_hours[rr, k].max())
            ix = (st.m_start[rr, k][:, None] + torch.arange(L, device=dev)[None]) % st.n[rr][:, None]
            msk = torch.arange(L, device=dev)[None] < st.m_hours[rr, k][:, None]
            prod[i0:i0 + 256, k] = (st.m_MeOH[rr[:, None], ix] * msk).sum(1) / 1000.0
    return prod


class Feats:
    def __init__(self, st, tr):
        self.st = st
        w, p = st.cf_wind[tr, :8760], st.cf_pv[tr, :8760]
        self.mu = torch.stack([w.mean(), p.mean()]); self.sd = torch.stack([w.reshape(len(tr), 365, 24).mean(2).std(), p.reshape(len(tr), 365, 24).mean(2).std()])
        self.d0 = torch.tensor(D0, device=st.dev)
        self.lo, self.hi = 0.0, 10.0

    def __call__(self, rows, m, rem_rate):
        """rows [B], m [B] month index, rem_rate [B] -> [B, 5 + 12 + 60 + 2]"""
        st = self.st
        t0 = st.m_start[rows, m]
        offs = torch.arange(-720, 0, device=st.dev)
        idx = t0[:, None] + offs[None]
        known = (idx >= 0).reshape(len(rows), 30, 24).all(2)                  # whole day before now and inside the year
        idx = idx.clamp(min=0)
        dw = st.cf_wind[rows[:, None], idx].reshape(len(rows), 30, 24).mean(2); dp = st.cf_pv[rows[:, None], idx].reshape(len(rows), 30, 24).mean(2)
        dw = torch.where(known, (dw - self.mu[0]) / self.sd[0], torch.zeros_like(dw)); dp = torch.where(known, (dp - self.mu[1]) / self.sd[1], torch.zeros_like(dp))
        oh = torch.zeros(len(rows), 12, device=st.dev).scatter_(1, m[:, None], 1.0)
        return torch.cat([st.caps[rows] / self.d0 - 1.0, oh, dw, dp, known.float().mean(1, keepdim=True), rem_rate.clamp(self.lo, self.hi)[:, None] - 1.0], -1)


def pinball(pred, y, q):
    e = y - pred
    return torch.maximum(q * e, (q - 1) * e)


def train_net(st, tr, gen, steps=4000):
    dev = st.dev
    prod = month_prod(st, tr); hrs = st.m_hours[tr]
    rate = prod / hrs                                                         # [R,12] t/h
    before = torch.cat([torch.zeros(len(tr), 1, device=dev), prod.cumsum(1)[:, :-1]], 1)
    hleft = hrs.sum(1, keepdim=True) - torch.cat([torch.zeros(len(tr), 1, device=dev), hrs.cumsum(1)[:, :-1]], 1)
    rem_rate = (st.n[tr].float()[:, None] * P.D_MEOH / 1000.0 - before) / hleft   # [R,12]
    ft = Feats(st, tr)
    ft.lo, ft.hi = rem_rate.min().item(), rem_rate.max().item()
    # hold out the runs of 10 % of the train weather for a check
    wids = st.wid[tr]; uw = torch.unique(wids); hw = uw[torch.randperm(len(uw), generator=gen, device=dev)[:max(1, len(uw) // 10)]]
    ho = (wids[:, None] == hw[None]).any(1)
    net = nn.Sequential(nn.Linear(79, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 24)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    ii = torch.nonzero(~ho).flatten()
    mm = torch.arange(12, device=dev)

    def loss_fn(i, m):
        o = net(ft(tr[i], m, rem_rate[i, m]))
        msk = (mm[None] >= m[:, None]).float()
        y = rate[i]
        return (((o[:, :12] + 1.0 - y) ** 2 + pinball(o[:, 12:] + 1.0, y, 0.8)) * msk).sum() / msk.sum(), o

    for s in range(steps):
        i = ii[torch.randint(len(ii), (512,), generator=gen, device=dev)]; m = torch.randint(12, (512,), generator=gen, device=dev)
        loss, _ = loss_fn(i, m)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
    net.eval()
    with torch.no_grad():
        ih = torch.nonzero(ho).flatten()
        share = (prod[~ho] / prod[~ho].sum(1, keepdim=True)).mean(0); base = share * prod[~ho].sum(1).mean() / hrs[~ho].float().mean(0)     # seasonal profile as a rate
        e_net, e_base, cover, cnt = 0.0, 0.0, 0.0, 0
        for m0 in range(12):
            m = torch.full((len(ih),), m0, device=dev)
            o = net(ft(tr[ih], m, rem_rate[ih, m0]))
            e_net += (o[:, m0] + 1.0 - rate[ih, m0]).abs().sum().item(); e_base += (base[m0] - rate[ih, m0]).abs().sum().item()
            cover += (rate[ih, m0] <= o[:, 12 + m0] + 1.0).float().sum().item(); cnt += len(ih)
        print(f"month target network: {steps} steps, train runs {int((~ho).sum())}, held-out train runs {int(ho.sum())} (10 % of the weather)")
        print(f"  this month's production rate, held-out runs: mean abs error {e_net / cnt:.4f} t/h (seasonal profile alone: {e_base / cnt:.4f}); label is below the 80 % quantile in {cover / cnt:.3f} of the cases")
        print(f"  remaining amount per remaining hour in the labels: {ft.lo:.3f} .. {ft.hi:.3f} (the input is clipped to this range)")
    return net, ft


@torch.no_grad()
def run(st, actor, rows, mode, net, ft, share, rlo, rhi):
    B = len(rows); dev = st.dev
    roll = Roll(st, rows, torch.zeros_like(rows), st.n[rows], hard=True)
    n = st.n[rows].double(); req_y = n * P.D_MEOH / 1000.0
    midx = torch.full((B,), -1, dtype=torch.long, device=dev)
    tail = torch.flip(torch.cumsum(torch.flip(share, [0]), 0), [0])
    minload = torch.zeros(B, dtype=torch.bool, device=dev)
    rlog = torch.zeros(B, 12, device=dev); rraw = torch.zeros(B, 12, device=dev)
    hrs = st.m_hours[rows].double()
    mm = torch.arange(12, device=dev)
    tic = time.time()
    for k in range(roll.T):
        t = roll.t(k)
        start = st.h_in_month[rows, t] == 0
        if start.any():
            midx = midx + start.long()
            mi = midx.clamp(0, 11)
            rem = req_y - roll.acc["m_MeOH"] / 1000.0
            mlen = st.m_len[rows, t].double()
            if mode == "season":
                raw = rem * share[mi] / tail[mi] / mlen
            else:
                o = net(ft(rows, mi, (rem / (n - k).clamp(min=1.0)).float())).double() + 1.0
                if mode == "T1":
                    ton = o[:, :12].clamp(min=1e-3) * hrs * (mm[None] >= mi[:, None])
                    raw = rem * ton.gather(1, mi[:, None]).squeeze(1) / ton.sum(1) / mlen
                else:
                    raw = torch.minimum(o[:, 12:].gather(1, mi[:, None]).squeeze(1) * mlen, rem) / mlen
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
    ap = argparse.ArgumentParser(); ap.add_argument("--policies", default="F0_tb72_600,F0_tb72_600_s1,F0_tb72_600_s2"); ap.add_argument("--redo", action="store_true"); a = ap.parse_args()
    dev = "cuda"; torch.manual_seed(0); st = Store(dev)
    gen = torch.Generator(device=dev).manual_seed(0)
    tr = torch.nonzero(~st.is_val).flatten(); va = torch.nonzero(st.is_val).flatten()
    OUT.mkdir(parents=True, exist_ok=True)
    net, ft = train_net(st, tr, gen)
    torch.save(dict(model=net.state_dict(), mu=ft.mu, sd=ft.sd, lo=ft.lo, hi=ft.hi), OUT / "mtarget.pt")
    prof = torch.load(AOUT / "_profile.pt")
    share, rlo, rhi = prof["share"].to(dev), prof["rlo"], prof["rhi"]
    # the network on the val labels (labels of val are used to judge it, never to train it)
    with torch.no_grad():
        pv = month_prod(st, va); hv = st.m_hours[va]; rv = pv / hv
        base = (share * 8760.0).float() / hv.float().mean(0)
        e1, e0, cov = 0.0, 0.0, 0.0
        for m0 in range(12):
            before = pv[:, :m0].sum(1); hl = hv[:, m0:].sum(1)
            o = net(ft(va, torch.full((len(va),), m0, device=dev), (st.n[va].float() * P.D_MEOH / 1000.0 - before) / hl)) + 1.0
            e1 += (o[:, m0] - rv[:, m0]).abs().mean().item() / 12; e0 += (base[m0] - rv[:, m0]).abs().mean().item() / 12; cov += (rv[:, m0] <= o[:, 12 + m0]).float().mean().item() / 12
        print(f"  on the val labels (real 2021-2023): mean abs error of this month's rate {e1:.4f} t/h (seasonal profile alone {e0:.4f}); label below the 80 % quantile in {cov:.3f}")
    print("\nannual settlement, val (93 run-years), hard mode, unserved at 2000 USD/MWh; month targets: seasonal shares / T1 / T2")
    for what in a.policies.split(","):
        actor, _ = make_actor(st, what, "none", dev)
        for mode in ("season", "T1", "T2"):
            f_ = AOUT / f"{what}__{mode}.pt"
            if f_.exists() and (mode == "season" or not a.redo):
                o = torch.load(f_)
            else:
                o = run(st, actor, va, mode, net, ft, share, rlo, rhi)
                torch.save(o, f_)
            un = o["unseen"]; f = lambda q: o[q].double().mean().item()
            chi = (o["r_raw"] > rhi).float().mean().item(); clo = (o["r_raw"] < rlo).float().mean().item()
            print(f"{what:18s} {mode:6s} annual cost {f('cost_usd_t'):7.1f} USD/t (seen {o['cost_usd_t'][~un].double().mean():.1f} / unseen {o['cost_usd_t'][un].double().mean():.1f}) | worst year {o['cost_usd_t'].max():.1f} | "
                  f"shortage {f('short_t'):6.1f} t/y | unserved {f('uns_mwh'):6.1f} MWh | cold {f('cold'):6.1f} | r clipped low {clo:.3f} high {chi:.3f} | mean r by month {[round(x, 2) for x in o['r'].mean(0).tolist()]}", flush=True)


if __name__ == "__main__":
    main()
