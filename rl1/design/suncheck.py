"""Batch 24: is the sun put on 1981-2000 as strongly tied to the wind as the real sun is? python -m rl1.design.suncheck (needs out/design/sun.pt)"""
import torch
from .world import Sel
from ..common import FOLD, series
from .years import SEL
with torch.no_grad():
    W = Sel(2, courses=False); st, dv = W.st, W.dv; day = lambda x: x[:, :8760].float().view(len(x), 365, 24).mean(2); a = torch.stack([W.row[W.years.index(y)] for y in SEL]); new = [y for f in FOLD.values() for y in f]; b = torch.cat([series(st, y)[:1] for y in sorted(new)]); d4 = W.tr; doy = torch.arange(365, device=dv)
    for n, r in (("1981-2000, donor sun", a), ("2001-2004, real sun", d4), ("2005-2020 (without 2014 2015), real sun", b), ("2001-2020 real, together", torch.cat([d4, b]))):
        w, s = day(st.cf_wind[r]), day(st.cf_pv[r]); sea = (doy - 172).abs(); L = []
        for nm, m in (("winter", sea > 121), ("spring/autumn", (sea <= 121) & (sea > 61)), ("summer", sea <= 61)): x, y = w[:, m].flatten(), s[:, m].flatten(); rk = lambda v: v.argsort().argsort().double(); q = lambda i: y[(x >= x.quantile(i[0])) & (x <= x.quantile(i[1]))].mean().item(); low = lambda u, v: ((x < .1) & (y < u)).float().mean().item(); L.append(f"{nm}: correlation {torch.corrcoef(torch.stack([rk(x), rk(y)]))[0, 1]:+.2f}, mean sun {y.mean():.3f}, on days with wind < .1 {y[x < .1].mean():.3f}, wind > .6 {y[x > .6].mean():.3f}, days calm AND dark (wind < .1, sun below its lowest quarter) {100 * ((x < .1) & (y < y.quantile(.25))).float().mean():.1f} %")
        w7, s7 = w.unfold(1, 7, 1).mean(2), s.unfold(1, 7, 1).mean(2); c = (w * 31.7 + s * 14.2); c7 = c.unfold(1, 7, 1).mean(2); print(f"{n}: {len(r)} years, mean wind {w.mean():.3f} sun {s.mean():.4f}\n   " + "\n   ".join(L) + f"\n   lowest 7-day supply of plant 0 a year, mean {c7.amin(1).mean():.2f} MW, 7-day windows below 3 MW {100 * (c7 < 3).float().mean():.2f} %", flush=True)
