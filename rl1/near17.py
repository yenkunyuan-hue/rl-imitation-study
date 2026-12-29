"""Batch 13 A3 (ii), control: courses that are real days of the training years. For every renewal the 64 most similar moments (same hour, season +-30 days; distance of the last 48 h of wind, e-fold 12 h, plus sun),
the first hours joined to the present wind (difference now, e-fold 6 h). Saved four times over as 256 courses, so that s1.pick17 / s1.export work unchanged. usage: python -m rl1.near17 --fold 1"""
import argparse, torch
from .common import FOLD, series, train_years
from .s1 import OO, STEP
from .store import Store
ap = argparse.ArgumentParser(); ap.add_argument("--fold", type=int, default=1); a = ap.parse_args(); st = Store("cuda"); dv = st.dev; ys = train_years(a.fold); assert not set(ys) & set(FOLD[a.fold]); tr = torch.cat([series(st, y)[:1] for y in ys]); T = torch.arange(0, 8760, STEP, device=dv); p = torch.arange(-47, 1, device=dv); f = torch.arange(1, 73, device=dv); wt = torch.exp(p / 12.0); wt = wt / wt.sum(); dd = torch.arange(-30, 31, device=dv); res = {}
for y in FOLD[a.fold]:
    r = series(st, y)[0]; W, X = [], []
    for t in T.split(16):
        s = (t[:, None] + 24 * dd[None])[:, None].expand(-1, len(tr), -1).flatten(1); rr = tr[:, None].expand(-1, len(dd)).flatten()[None, :, None]; at = lambda c, o: c[rr, (s[..., None] + o) % 8760].float(); now = lambda c: c[r][(t[:, None] + p) % 8760].float()
        pw, ps = at(st.cf_wind, p), at(st.cf_pv, p); e = ((pw - now(st.cf_wind)[:, None]) ** 2 * wt).sum(2) + ((ps - now(st.cf_pv)[:, None]) ** 2 * wt).sum(2); k = e.topk(64, 1, largest=False).indices; g = lambda v: v.gather(1, k[..., None].expand(-1, -1, 72))
        w, q = g(at(st.cf_wind, f)), g(at(st.cf_pv, f)); j = now(st.cf_wind)[:, -1:] - pw[..., -1].gather(1, k); w = (w + j[..., None] * torch.exp(-f / 6.0)).clamp(0, 1); W.append((w * 255).round().byte().repeat(1, 4, 1).cpu()); X.append((q * 255).round().byte().repeat(1, 4, 1).cpu())
    res[y] = (torch.cat(W), torch.cat(X)); z = res[y][0][:, :64, :24].float().mean((1, 2)) / 255; v = st.cf_wind[r][(T[:, None] + f[:24]) % 8760].float().mean(1).cpu(); print(y, "24-h mean wind: variance explained by the courses' mean", round((1 - ((z - v) ** 2).mean() / v.var()).item(), 3), "bias", round((z - v).mean().item(), 4), flush=True)
torch.save(res, OO / f"courses_NN_{a.fold}.pt")
