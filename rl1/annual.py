"""Evaluation only: the finished closed-loop runs, settled once per YEAR instead of per month.
annual cost = running + unserved + cold starts (as evaluated) + 5000 USD/t * max(0, yearly requirement - yearly production), per required tonne.
The policies were trained and run with the monthly target as an input, so this only re-prices what they did."""
import torch
from . import params as P
from .tables import EOUT

N = ["rule", "label", "label_free", "F0_im", "F0_tb168_600", "F0_tb72_600", "F1-24_tb72_600", "F1-48_tb168_600", "F0_tb72_600_u2000", "ppo_B0_imit", "td3bc_B0_scratch", "sac_B0_scratch", "B48_true"]
print(f"{'policy':20s} {'monthly USD/t':>13s} {'annual USD/t':>12s} (seen / unseen) {'annual short t/y':>16s} {'monthly short':>13s} {'production t/y':>14s} {'years short':>11s} {'at 10000: annual':>16s}")
for n in N:
    f = EOUT / f"{n}.pt"
    if not f.exists():
        continue
    o = torch.load(f, weights_only=False, map_location="cpu"); un = o["unseen"]
    req = 8760.0 * P.D_MEOH / 1000.0
    sh = (req - o["meoh_t"].double()).clamp(min=0)
    base = (o["run_usd_t"] + o["uns_usd_t"] + o["cold_usd_t"]).double()
    c = base + P.C_SHORT * sh / req
    c10 = c + 4.0 * o["uns_usd_t"].double()
    print(f"{n:20s} {o['cost_usd_t'].double().mean():13.1f} {c.mean():12.1f} ({c[~un].mean():.1f} / {c[un].mean():.1f}) {sh.mean():16.1f} {o['short_t'].double().mean():13.1f} "
          f"{o['meoh_t'].double().mean():14.1f} {(sh > 0.5).double().mean():11.2f} {c10.mean():16.1f}")
