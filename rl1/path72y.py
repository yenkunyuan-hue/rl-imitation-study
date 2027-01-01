"""Batch 30, step 1: forecasts WITHOUT maps (b = 0) for the real years 2021-2025, as for the expanded years (rl1/path72x.py: head w3 at b = 0, speed-only own-site ridge). Past of the first hours = the real December before. Weather itself (cf, pv) copied from the b = 1 file of the same year.
python -m rl1.path72y write   -> out/p15wh3_y000/wind_{year}_b0.pt
python -m rl1.path72y error   -> logs, out/share/design27/d30_forecast_error_24h.csv"""
import argparse, csv, json
import numpy as np, torch
from . import path72 as M, params as P
from .p15gen import start
from .path72r import Y5, TO as R100, record
from .path72x import One, PAST, issue, tools
TO = P.ROOT / "out" / "p15wh3_y000"


def speed(y):
    """wind speed of the whole calendar year (2024 with 29 Feb and 31 Dec)"""
    if y != 2024: return record(y)[0]
    q = json.loads((P.ROOT / "out/expand/real/power_2024.json").read_text())["properties"]["parameter"]["WS50M"]; ks = sorted(q); assert len(ks) == 8784; return torch.tensor([q[k] for k in ks], dtype=torch.float64)


@torch.no_grad()
def write():
    TO.mkdir(exist_ok=True); L, z, G, z7 = tools(); f8 = lambda q: (q * 255).round().byte().cpu(); s = start(2021); c = np.loadtxt(P.ROOT / "out/expand/real/kasso_dataset1_real/real_2020.csv", delimiter=",", skiprows=1, usecols=(1,))[-PAST:]; q = L.v[s - PAST:s].cpu().double().numpy(); assert len(q) >= 700; print("December 2020 from the zip; our record ends", PAST - len(q), "h earlier; largest difference in m/s where both exist", np.abs(c[:len(q)] - q).max(), flush=True); c = torch.from_numpy(c.copy())
    for y in Y5:
        f = TO / f"wind_{y}_b0.pt"; assert not f.exists(), f; old = torch.load(R100 / f"wind_{y}.pt"); v0 = c if y == 2021 else speed(y - 1)[-PAST:]; o = One(L, torch.cat([v0, speed(y)[:8760]]), y)
        if y == 2024: o.cal = L.D.cal[start(2020) - PAST + torch.arange(PAST + 8760, device=L.dv)]          # leap year
        print(y, "wind power through the power curve against the b = 1 file, largest difference", (o.cf[PAST:].cpu() - old["cf"]).abs().max().item(), flush=True); H, D_ = [], []
        for i in torch.arange(8760, device=L.dv).split(1024): h, d = issue(L, z, G, z7, o, i); assert torch.isfinite(h).all() and torch.isfinite(d).all(); H.append(f8(h)); D_.append(f8(d))
        torch.save(dict(hour=torch.cat(H), day=torch.cat(D_), cf=old["cf"], pv=old["pv"]), f.with_suffix(".tmp")); f.with_suffix(".tmp").rename(f); print("written", f.name, flush=True)
    print("WRITE DONE")


@torch.no_grad()
def error():
    """error of the trajectories' mean wind power over hours 1-24, and hour by hour; hours of issue 0..8735"""
    out = []; X = {}
    for y in Y5:
        for b, f in ((1, R100 / f"wind_{y}.pt"), (0, TO / f"wind_{y}_b0.pt")):
            o = torch.load(f); n = 8736; h = o["hour"][:n, :, :24].cuda().float() / 255; w = o["cf"].cuda().float(); t = w[torch.arange(n, device="cuda")[:, None] + 1 + torch.arange(24, device="cuda")]; m = h.mean(2); u = t.mean(1); e = m.mean(1) - u; g = h.mean(1) - t; X[y, b] = (e, g, M.crps(m, u) * n, m.var(1), n)
    for nm, ys in [(str(y), [y]) for y in Y5] + [("2021-2023", Y5[:3]), ("2024-2025", Y5[3:]), ("2021-2025", Y5)]:
        for b in (1, 0): q = [X[y, b] for y in ys]; N = sum(v[4] for v in q); e = torch.cat([v[0] for v in q]); g = torch.cat([v[1] for v in q]); out.append(dict(years=nm, b=b, rmse_24h_mean=e.pow(2).mean().sqrt().item(), bias_24h_mean=e.mean().item(), mae_hourly=g.abs().mean().item(), rmse_hourly=g.pow(2).mean().sqrt().item(), crps_24h_mean=float(sum(v[2] for v in q) / N), spread_24h_mean=torch.cat([v[3] for v in q]).mean().sqrt().item())); print(" ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in out[-1].items()), flush=True)
    with open(P.ROOT / "out/share/design27/d30_forecast_error_24h.csv", "w", newline="") as h: w = csv.DictWriter(h, out[0].keys()); w.writeheader(); w.writerows(out)
    print("ERROR DONE")


if __name__ == "__main__": ap = argparse.ArgumentParser(); ap.add_argument("cmd"); dict(write=write, error=error)[ap.parse_args().cmd]()
