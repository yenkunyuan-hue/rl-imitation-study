"""Batch 6, F: what the past says about the next days. Small network: past 72 h of cf wind / cf sun + clock hour + season -> quantiles 10 / 50 / 90 % of the
mean wind and mean sun over the next 6, 24 and 72 h (18 numbers). Pinball loss, train weather only (siblings with their source year), cross-fitted by source
year: the numbers of a source year come from a network that never saw it; years outside the list (left out, validation) get the mean of all networks."""
import math
import time

import torch
import torch.nn as nn

from . import params as P

HZ, FOLDS = (6, 24, 72), 6


def inputs(st, r, t):
    w, p = st.wx(r, t, torch.arange(-71, 1, device=st.dev)); h, d = st.hod[r, t] * (2 * math.pi / 24), st.doy[r, t] * (2 * math.pi / 365.25)
    return torch.cat([w.float() * 2 - 0.7, p.float() * 3 - 0.3, torch.stack([h.sin(), h.cos(), d.sin(), d.cos()], 1).float()], 1)


def targets(st, r, t):
    w, p = st.wx(r, t, torch.arange(1, 73, device=st.dev)); return torch.stack([x[:, :h].float().mean(1) for x in (w, p) for h in HZ], 1)      # [B,6]


def mlp():
    return nn.Sequential(nn.Linear(148, 512), nn.GELU(), nn.Dropout(0.1), nn.Linear(512, 512), nn.GELU(), nn.Dropout(0.1), nn.Linear(512, 18))


def quant(z):
    z = z.view(-1, 6, 3); m = z[..., 1]
    return torch.stack([m - nn.functional.softplus(z[..., 0]) * 0.1, m, m + nn.functional.softplus(z[..., 2]) * 0.1], -1)


def pin(q, y):
    l = torch.tensor([0.1, 0.5, 0.9], device=y.device); e = y[..., None] - q; return torch.maximum(l * e, (l - 1) * e)


class Fut:
    def __init__(self, st, years, steps=5000, name=None):
        f = P.ROOT / "out" / "batch6" / f"qfut_{name or str(len(years)) + 'y'}.pt"; self.fold = {y: i % FOLDS for i, y in enumerate(years)}
        dev = st.dev; self.nets = [mlp().to(dev) for _ in range(FOLDS)]
        if f.exists():
            for n, s in zip(self.nets, torch.load(f, map_location=dev)): n.load_state_dict(s); n.eval()
            return
        sy = st.source_year[st.w_run]; W = torch.nonzero(~st.w_val).flatten(); fo = torch.tensor([self.fold.get(int(y), -1) for y in sy[W]], device=dev); tic = time.time()
        for k, n in enumerate(self.nets):
            torch.manual_seed(k); g = torch.Generator(device=dev).manual_seed(k); w_in, w_out = W[(fo >= 0) & (fo != k)], W[fo == k]
            draw = lambda ws, B: (lambda r: (r, (torch.rand(B, generator=g, device=dev) * st.n[r]).long()))(st.w_run[ws[torch.randint(len(ws), (B,), generator=g, device=dev)]])
            opt = torch.optim.AdamW(n.parameters(), lr=1e-3, weight_decay=0.01); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.05)
            for _ in range(steps):
                r, t = draw(w_in, 4096); l = pin(quant(n(inputs(st, r, t))), targets(st, r, t)).mean(); opt.zero_grad(); l.backward(); opt.step(); sch.step()
            n.eval()
            with torch.no_grad():
                r, t = draw(w_out, 60000); y = targets(st, r, t); q = quant(n(inputs(st, r, t))); e = pin(q, y).mean((0, 2)); m = st.month[r, t]
                c = torch.stack([torch.stack([torch.quantile(y[m == i], z, dim=0) for z in (0.1, 0.5, 0.9)], -1) for i in range(12)])[m]; e0 = pin(c, y).mean((0, 2)); cov = ((y > q[..., 0]) & (y < q[..., 2])).float().mean(0)
            print(f"   fold {k}: unseen source years, pinball loss as a share of the monthly climate's, wind {'/'.join(map(str, HZ))} h {[round(float(z), 2) for z in (e / e0)[:3]]} sun {[round(float(z), 2) for z in (e / e0)[3:]]}, inside 10-90 % {[round(float(z), 2) for z in cov]}, {time.time() - tic:.0f} s", flush=True)
        torch.save([n.state_dict() for n in self.nets], f)

    @torch.no_grad()
    def __call__(self, st, R, T):
        out = []
        for i in range(0, len(R), 8192):
            r, t = R[i:i + 8192], T[i:i + 8192]; x = inputs(st, r, t); q = torch.stack([quant(n(x)).flatten(1) for n in self.nets])            # [folds,B,18]
            fo = torch.tensor([self.fold.get(int(y), -1) for y in st.source_year[r]], device=x.device)
            z = torch.where((fo >= 0)[:, None], q[fo.clamp(min=0), torch.arange(len(r), device=x.device)], q.mean(0))
            out.append(torch.cat([z, st.cf_wind[r, t].float()[:, None], st.cf_pv[r, t].float()[:, None]], 1))
        return torch.cat(out)
