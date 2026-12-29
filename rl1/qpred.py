"""Own prediction module of column M (DESIGN4 addition of 26 Dec): past 48 h -> quantiles 10 / 50 / 90 % of the next 24 h.
One forward pass (no sampling), so it can run inside the critic's continuations and be trained along with the policy.
Two outputs: means of the eight 3-hour blocks (policy input) and the 24 single hours (file for a rolling-LP comparison).
Trained on TRAIN weather only; early stopping on held-out TRAIN weather (5 % of the train weather years). Val 2021-2023 is only
reported. (The batch-1 sampling predictor A24 had its early stopping on the val years, so it is not used here.)
usage: python -m rl1.qpred train | report
"""
import math
import sys
import time

import numpy as np
import torch
import torch.nn as nn

from . import params as P
from .store import Store, PAST

OUT = P.ROOT / "out" / "forecast"
QL = torch.tensor([0.1, 0.5, 0.9])


class QPred(nn.Module):
    def __init__(self, d=128, layers=3, heads=4):
        super().__init__()
        self.inp = nn.Linear(6, d)
        self.pos = nn.Parameter(torch.zeros(PAST, d)); nn.init.normal_(self.pos, std=0.02)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 2 * d, 0.0, "gelu", batch_first=True, norm_first=True), layers)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 256), nn.GELU(), nn.Linear(256, (8 + 24) * 2 * 3))

    def forward(self, past6):
        """past6 [B,48,6] (cf_wind, cf_pv, sin / cos hour, sin / cos day of year; last = now) -> blocks [B,8,2,3], hours [B,24,2,3]; quantiles ordered, in 0..1"""
        z = self.head(self.enc(self.inp(past6) + self.pos)[:, -1]).reshape(-1, 32, 2, 3)
        q50 = torch.sigmoid(z[..., 1])
        q = torch.stack([q50 * torch.sigmoid(z[..., 0]), q50, q50 + (1 - q50) * torch.sigmoid(z[..., 2])], -1)
        return q[:, :8], q[:, 8:]

    def loss(self, past6, fut):
        """fut [B,24,2] true cf of hours t+1..t+24 -> pinball loss (blocks + hours)"""
        qb, qh = self(past6)
        yb = fut.reshape(len(fut), 8, 3, 2).mean(2)
        ql = QL.to(fut.device)
        pin = lambda q, y: torch.maximum(ql * (y[..., None] - q), (ql - 1) * (y[..., None] - q)).mean()
        return pin(qb.float(), yb) + pin(qh.float(), fut)


def window(st, rows, t):
    po = torch.arange(-PAST + 1, 1, device=st.dev)
    w, p = st.wx(rows, t, po)
    return window_of(w, p, st.hod[rows, t], st.doy[rows, t])


def window_of(w, p, hod, doy):
    """w, p [B,48] ending now; hod, doy [B] of now -> [B,48,6]"""
    po = torch.arange(-PAST + 1, 1, device=w.device)
    h = (hod[:, None] + po[None]) * (2 * math.pi / 24)
    d = (doy * (2 * math.pi / 365.25))[:, None].expand(-1, PAST)
    return torch.stack([w.float(), p.float(), h.sin(), h.cos(), d.sin(), d.cos()], -1)


def split(st):
    """train weather years for fitting / held out for early stopping (5 %, fixed), val weather years (report only)"""
    w_tr, w_va = torch.nonzero(~st.w_val).flatten(), torch.nonzero(st.w_val).flatten()
    pm = torch.randperm(len(w_tr), generator=torch.Generator().manual_seed(0)).to(st.dev)
    k = max(8, len(w_tr) // 20)
    return w_tr[pm[k:]], w_tr[pm[:k]], w_va


def rand(st, wids, B, gen):
    w = wids[torch.randint(len(wids), (B,), generator=gen, device=st.dev)]
    rows = st.w_run[w]
    return rows, (torch.rand(B, generator=gen, device=st.dev) * st.n[rows]).long()


def fut_of(st, rows, t):
    w, p = st.wx(rows, t, torch.arange(1, 25, device=st.dev))
    return torch.stack([w, p], -1).float()


def load_qpred(dev, tag="Q24"):
    m = QPred().to(dev)
    m.load_state_dict(torch.load(OUT / f"{tag}.pt", map_location=dev)["model"])
    return m.eval()


def cmd_train():
    dev = "cuda"; torch.manual_seed(0)
    st = Store(dev)
    w_fit, w_ho, w_va = split(st)
    gen = torch.Generator(device=dev).manual_seed(0)
    hg = torch.Generator(device=dev).manual_seed(1)
    held = [rand(st, w_ho, 8192, hg) for _ in range(6)]
    model = QPred().to(dev)
    steps, bs, lr = 15000, 1024, 3e-4
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    print(f"Q24: params {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M; train weather years {len(w_fit)}, held out for early stopping {len(w_ho)} (train), val years {len(w_va)} not used here", flush=True)
    best, bad, t0 = 1e9, 0, time.time()
    for step in range(1, steps + 1):
        rows, t = rand(st, w_fit, bs, gen)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model.loss(window(st, rows, t), fut_of(st, rows, t))
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if step % 500 == 0 or step == steps:
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                hl = sum(model.loss(window(st, r, tt), fut_of(st, r, tt)).item() for r, tt in held) / len(held)
            model.train()
            print(f"step {step} train {loss.item():.5f} held-out train weather {hl:.5f}  {time.time() - t0:.0f} s", flush=True)
            if hl < best - 1e-6:
                best, bad = hl, 0
                torch.save(dict(model=model.state_dict(), step=step, held=hl), OUT / "Q24.pt")
            else:
                bad += 1
                if bad >= 6:
                    print("early stop"); break
    print(f"done Q24: best held-out loss {best:.5f}, {time.time() - t0:.0f} s")


@torch.no_grad()
def cmd_report():
    """quality on val 2021-2023 (reported, not used): rmse of the median by lead next to damped persistence, coverage of the 10-90 % band;
    hourly predictions of the val years saved in out/qpred_val_hourly.npz"""
    dev = "cuda"; st = Store(dev)
    model = load_qpred(dev)
    w_fit, w_ho, w_va = split(st)
    # climatology month x hour and the damping time of persistence, from train weather
    g = torch.Generator(device=dev).manual_seed(3)
    rows, t = rand(st, w_fit, 400000, g)
    clim = torch.zeros(2, 12, 24, device=dev); cnt = torch.zeros(12, 24, device=dev)
    w0, p0 = st.cf_wind[rows, t].float(), st.cf_pv[rows, t].float()
    mo, hod = st.month[rows, t], st.hod[rows, t].long()
    clim[0].index_put_((mo, hod), w0, accumulate=True); clim[1].index_put_((mo, hod), p0, accumulate=True); cnt.index_put_((mo, hod), torch.ones_like(w0), accumulate=True)
    clim = clim / cnt.clamp(min=1)

    def persist(rows, t, tau):
        """damped persistence towards the climatology: clim(t+h) + (cf(t) - clim(t)) exp(-h / tau); PV: ratio to the climatology kept, damped"""
        mo, hod = st.month[rows, t], st.hod[rows, t].long()
        h = torch.arange(1, 25, device=dev)
        hh = (hod[:, None] + h[None]) % 24
        cw, cp = clim[0][mo[:, None], hh], clim[1][mo[:, None], hh]
        a = torch.exp(-h.float() / tau)[None]
        w = cw + (st.cf_wind[rows, t].float() - clim[0][mo, hod])[:, None] * a
        ratio = torch.where(clim[1][mo, hod] > 0.02, st.cf_pv[rows, t].float() / clim[1][mo, hod].clamp(min=0.02), torch.ones_like(cw[:, 0]))
        p = cp * (1 + (ratio[:, None] - 1) * a)
        return torch.stack([w.clamp(0, 1), p.clamp(0, 1)], -1)

    y = fut_of(st, rows, t)
    taus = [3.0, 5.0, 8.0, 12.0, 18.0, 27.0, 40.0]
    tb = min(taus, key=lambda tau: (persist(rows, t, tau) - y).pow(2).mean().item())
    print(f"damped persistence: damping time chosen on train weather {tb:g} h")
    leads = (1, 3, 6, 12, 18, 23)
    for name, wids in (("held-out train weather", w_ho), ("val 2021-2023", w_va)):
        se = torch.zeros(3, 24, 2, device=dev); n = 0; cov = torch.zeros(2, 2, device=dev); pin = 0.0; nb = 0
        for w in wids.tolist():
            row = st.w_run[w]; N = int(st.n[row])
            for s in range(0, N, 4096):
                tt = torch.arange(s, min(N, s + 4096), device=dev); rr = row.expand(len(tt))
                with torch.autocast("cuda", dtype=torch.float16):
                    qb, qh = model(window(st, rr, tt))
                qb, qh = qb.float(), qh.float()
                yy = fut_of(st, rr, tt)
                se[0] += (qh[..., 1] - yy).pow(2).sum(0)
                se[1] += (qb[..., 1].repeat_interleave(3, 1) - yy).pow(2).sum(0)
                se[2] += (persist(rr, tt, tb) - yy).pow(2).sum(0)
                yb = yy.reshape(len(tt), 8, 3, 2).mean(2)
                cov[0] += ((yy >= qh[..., 0]) & (yy <= qh[..., 2])).float().mean((0, 1)) * len(tt)
                cov[1] += ((yb >= qb[..., 0]) & (yb <= qb[..., 2])).float().mean((0, 1)) * len(tt)
                n += len(tt)
        r = (se / n).sqrt()
        f = lambda x: " / ".join(f"{x[k - 1]:.3f}" for k in leads)
        print(f"{name}: rmse at lead 1 / 3 / 6 / 12 / 18 / 23 h")
        print(f"   wind  own module, hourly median {f(r[0, :, 0])} | median of the 3-h block {f(r[1, :, 0])} | damped persistence {f(r[2, :, 0])} | NOAA (external, not allowed) 0.049 / 0.093 / 0.111 / 0.124 / 0.132 / 0.139")
        print(f"   PV    own module, hourly median {f(r[0, :, 1])} | median of the 3-h block {f(r[1, :, 1])} | damped persistence {f(r[2, :, 1])} | NOAA mean over leads 0.049; own mean over leads {r[0, :, 1].mean():.3f}, persistence {r[2, :, 1].mean():.3f}")
        print(f"   share of the truth inside the 10-90 % band (should be 0.80): hours wind {cov[0, 0] / n:.3f}, PV {cov[0, 1] / n:.3f}; 3-h blocks wind {cov[1, 0] / n:.3f}, PV {cov[1, 1] / n:.3f}", flush=True)
    # hourly predictions of the val weather years
    yrs, Q, TR = [], [], []
    for w in w_va.tolist():
        row = st.w_run[w]; N = int(st.n[row]); out = []
        for s in range(0, N, 4096):
            tt = torch.arange(s, min(N, s + 4096), device=dev)
            out.append(model(window(st, row.expand(len(tt)), tt))[1].float())
        q = torch.cat(out)
        pad = torch.zeros(8784 - N, 24, 2, 3, device=dev)
        Q.append(torch.cat([q, pad]).cpu().numpy().astype(np.float16)); yrs.append(int(st.source_year[row])); TR.append(N)
    np.savez_compressed(P.ROOT / "out" / "qpred_val_hourly.npz", q=np.stack(Q), years=np.array(yrs), n_hours=np.array(TR),
                        note="q[year, hour t, lead h-1 (h = 1..24), 0 = cf_wind / 1 = cf_pv, quantile 10 / 50 / 90 %]: own module Q24, standing at hour t (hour t known), past 48 h only")
    print("saved out/qpred_val_hourly.npz for the val years", yrs)


if __name__ == "__main__":
    {"train": cmd_train, "report": cmd_report}[sys.argv[1]]()
