"""Batch 27, set B1: maps, module output and trajectories (b = 1) of the real years 2021-2025, by the code of the years before: map module 'Two' (as 2005-2020), own-site ridge, head w3, days 4-7. Nothing is trained here.
python -m rl1.path72r check                     2020 through this code against the stored files; needs no new data
python -m rl1.path72r fetch --go                time block 5 of the archive (2020-12-31 on), coarse maps and the site record, cut at 2025-12-31T23 -> ../maps/{U50M,V50M,SLP}_5.npy, site_5.npz
python -m rl1.path72r write --go                -> out/p15wh3_r100/wind_{year}.pt (hour, day, cf, pv)
Only after J's plant is frozen and the expected gaps are written (order of batch 27)."""
import argparse, builtins, math, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch
from . import maps_get as MG, outlook as O1, outlook2 as O2, outlook3 as O3, params as P, path72 as M, path72b as B2, path72c as C3, p15day as D7
from .outlook import OUT as OO
from .outlook3 import NQ, NT, Net2, Two, future, run2
from .p15gen import NC, pool, start
TO = P.ROOT / "out" / "p15wh3_r100"; LEN = 1827 * 24; Y5 = (2021, 2022, 2023, 2024, 2025)


def fetch():
    R = MG.R; g = np.load(R / "grid.npz"); lat, lon = MG.arr("lat", "0"), MG.arr("lon", "0"); LI = [i for i in range(72) if 35 <= lat[5 * i + 2] <= 72]; LJ = [j for j in range(115) if -60 <= lon[5 * j + 2] <= 35]; assert np.array_equal(lat[[5 * i + 2 for i in LI]], g["lat"]) and np.array_equal(lon[[5 * j + 2 for j in LJ]], g["lon"]); si, sj = int(abs(lat - 55.0).argmin()), int(abs(lon - 9.3).argmin())
    cube = lambda v, i, j: MG.arr(v, f"5.{i}.{j}").reshape(MG.TC, 5, 5)[:LEN]; tic = time.time(); s = {v: cube(v, si // 5, sj // 5) for v in ("U50M", "V50M", "SLP", "WS50M")}; ok = np.isfinite(s["WS50M"]).all((1, 2)) & (abs(s["WS50M"]) < 900).all((1, 2)); print("site record: hours", LEN, "usable", int(ok.sum()), "first missing", None if ok.all() else str(np.datetime64("2020-12-31T00") + np.timedelta64(int(np.argmin(ok)), "h")), flush=True); assert ok.all(), "the archive is not complete to the end of 2025"
    np.savez(R / "site_5.npz", lat=lat[si // 5 * 5:si // 5 * 5 + 5], lon=lon[sj // 5 * 5:sj // 5 * 5 + 5], **s)
    for v, off in (("U50M", 0.), ("V50M", 0.), ("SLP", 1000.)):
        out = np.empty((LEN, len(LI), len(LJ)), np.int16)
        def one(a): x = cube(v, LI[a[0]], LJ[a[1]])[:, 2, 2]; assert np.isfinite(x).all() and abs(x).max() < 2000, (v, a); out[:, a[0], a[1]] = np.round((x - off) * 100).clip(-32000, 32000)
        with ThreadPoolExecutor(16) as ex: list(ex.map(one, [(a, b) for a in range(len(LI)) for b in range(len(LJ))]))
        np.save(R / f"tmp_{v}_5.npy", out); (R / f"tmp_{v}_5.npy").rename(R / f"{v}_5.npy"); print(v, f"{time.time() - tic:.0f} s, mean {out.mean() / 100 + off:.2f} sd {out.std() / 100:.2f}", flush=True)
    print("FETCH DONE")


@torch.no_grad()
def build(years, new):
    """D, T with the module's raw output and the own-site ridge of these years"""
    if new:
        r6 = lambda *a: builtins.range(6) if a == (5,) else builtins.range(*a); O1.range = O2.range = r6
    D = O1.Data(); S = O2.Cells(D); dv = D.dev; p = 0; T2 = Two(D, S); fs = [OO / f"Two_s{s}.pt" for s in (0, 1, 2)]; t = torch.cat([start(y) + torch.arange(8760, device=dv) for y in years]); assert int(t.max()) < D.N; p = torch.zeros(len(t), NT, device=dv)
    for f in fs:
        o = torch.load(f, map_location=dv)
        for k, w in o["nets"].items(): n = Net2(D, NT + 2 * NQ).to(dv).eval(); n.load_state_dict(w); p += run2(D, S, [n], t)[0] * (o["which"].to(dv) == k) / len(fs)
    raw = (p * T2.sd[0] + torch.einsum("bk,kw->bw", D.B[t].float(), T2.C[0].float())).clamp(0, 1)[:, :31]
    X = lambda t: (lambda h, c, k: torch.cat([torch.ones(len(t), 1, device=dv), h, c ** 2, c[:, :1] ** 3, (c[:, :4, None] * k[:, None]).flatten(1), c.mean(1, keepdim=True) * k], 1).double())(D.inputs(t)[1].float(), D.cf[t[:, None] - torch.arange(12, device=dv)[None]].float(), D.cal[t].float()); Y = lambda t: (lambda f: torch.cat([f[:, :24], f.view(-1, 7, 24).mean(2)], 1).double())(future(S, t, torch.zeros_like(t), 168)); G, b, n = 0, 0, 0          # the ridge of rl1/p15deg.py, all of 1981-2004
    for g in range(3):
        for q in pool(D, g, True).split(8192): x, y = X(q), Y(q); G, b, n = G + x.T @ x, b + x.T @ y, n + len(q)
    w = torch.linalg.solve(G + 3e-3 * n * torch.diag((G.diag() / n).clamp(min=1e-6)), b); own = torch.cat([(X(q) @ w).float() for q in t.split(8192)]).clamp(0, 1); T = C3.Set3.__new__(C3.Set3); T.D, T.S = D, S; T.v = D.own[:, 1:3].mul(6).pow(2).sum(1).sqrt(); T.M = torch.full((D.N, 2, 31), float("nan"), device=dv); T.M[t] = torch.stack([raw, own], 1)
    for i in range(len(years)): h = start(years[i]) + torch.arange(8760, device=dv); T.M[h, 0] = T.M[h - h % C3.AGES, 0]          # the module is run every 3 hours
    return D, T, raw, own


@torch.no_grad()
def issue(D, T, y, hours, b=1.):
    dv = D.dev; M.Head = C3.Head3; C3.Set3.plain = False; H = M.heads("w3", dv); z = M.fixed(dv); z7 = D7.noise(dv); G = []; h, d = [], []; f8 = lambda v: (v * 255).round().byte().cpu()
    for g in range(3): n = D7.Head().to(dv).eval(); n.load_state_dict(torch.load(P.ROOT / "out" / "p15w2_b100" / f"day47_g{g}.pt", map_location=dv)); G.append(n)
    for i in hours.split(256): t = start(y) + i; x = M.draw(H, T, t, b, z, None); own = T.M[t, 1]; m = (own + b * (T.module(t) - own)).clamp(.005, .995); ph = i * (2 * math.pi / 8766); d3 = x.view(len(i), NC, 3, 24).mean(3); d.append(f8(torch.cat([d3, D7.draw(G, y, m, torch.stack([ph.sin(), ph.cos()], 1).float(), d3, z7)], 2))); h.append(f8(x))
    return torch.cat(h), torch.cat(d)


def check():
    D, T, raw, own = build([2020], False); a, b = torch.load(OO / "Raw15.pt")[2020].to(raw), torch.load(OO / "b000_Mean15.pt")[2020].to(own); q = torch.nonzero(torch.isnan(raw).any(1)).flatten(); print("hours without a module value", len(q), q[:20].tolist(), "stored", int(torch.isnan(a).any(1).sum()), "X finite", bool(torch.isfinite(D.X[start(2020) + q[:3]]).all()) if len(q) else ""); print("differences elsewhere", (raw - a).abs().nan_to_num().max().item()); print("2020, largest difference to the stored files: module", (raw - a).abs().max().item(), "own-site ridge", (own - b).abs().max().item(), flush=True); T_ = torch.arange(0, 8760, device=D.dev)[:1024]; h, d = issue(D, T, 2020, T_); o = torch.load(P.ROOT / "out" / "p15wh3_b100" / "wind_2020.pt"); e = lambda u, v: ((u.int() - v.int()).abs().max().item(), (u != v).float().mean().item()); v = (h.int() - o["hour"][:1024].int()).abs(); print("share over 2/255", (v > 2).float().mean().item(), "of these at the cut-out (one of the two is 0, the other full)", ((v > 2) & (torch.minimum(h, o["hour"][:1024]) == 0) & (torch.maximum(h, o["hour"][:1024]) == 255)).sum().item() / max(1, (v > 2).sum().item()), "by day", [(v[24 * a:24 * a + 24] > 2).float().mean().item() for a in range(0, 42, 3)], "largest apart from the cut-out", v[~((torch.minimum(h, o["hour"][:1024]) == 0) & (torch.maximum(h, o["hour"][:1024]) == 255))].max().item()); u_ = (d.int() - o["day"][:1024].int()).abs(); print("days: share over 2/255 by day of the trajectory", (u_ > 2).float().mean((0, 1)).tolist(), "largest", u_.amax((0, 1)).tolist()); print("trajectories in 1/255 of full power: largest difference, share that differs: hours", e(h, o["hour"][:1024]), "days", e(d, o["day"][:1024]), "wind", (D.cf[start(2020):start(2020) + 8760].cpu() - o["cf"][:8760]).abs().max().item(), f"peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB\nCHECK DONE", flush=True)


def record(y):
    """the year from the POWER record as in kasso_dataset1_real.zip (first 8760 hours by the calendar; 29 Feb 2024, which the zip leaves out, from the same POWER source): wind speed, sun cf"""
    R = P.ROOT / "out" / "expand" / "real"
    if y == 2024: import json; q = json.loads((R / "power_2024.json").read_text())["properties"]["parameter"]; ks = sorted(q["WS50M"]); assert len(ks) == 8784; v, g = [torch.tensor([q[n][k] for k in ks], dtype=torch.float64)[:8760] for n in ("WS50M", "ALLSKY_SFC_SW_DWN")]
    else: v, g = torch.from_numpy(np.loadtxt(R / "kasso_dataset1_real" / f"real_{y}.csv", delimiter=",", skiprows=1, usecols=(1, 2)).T.copy())
    assert v.shape == (8760,) and v.min() >= 0 and g.min() >= 0; return v, (.86 * g / 1000).clamp(0, 1)


def write():
    from .store import Store
    TO.mkdir(exist_ok=True); D, T, raw, own = build(list(Y5), True); st = Store("cuda")
    for y in Y5:
        f = TO / f"wind_{y}.pt"
        if f.exists():
            o = torch.load(f); v, pv = record(y); print(y, "already written; the zip's record against it: wind", (O1.curve(v.to(D.dev)).float().cpu() - o["cf"]).abs().max().item(), "sun", (pv.float() - o["pv"]).abs().max().item(), flush=True); continue
        w = D.cf[start(y):start(y) + 8760]; v, pv = record(y); i = torch.nonzero((st.source_year == y) & st.is_real).flatten(); print(y, "wind of the archive against the zip's record through the power curve, largest difference", (w - O1.curve(v.to(D.dev)).float()).abs().max().item(), "| own series:", [(w - st.cf_wind[j, :8760]).abs().max().item() for j in i], "sun", [(pv.to(D.dev) - st.cf_pv[j, :8760]).abs().max().item() for j in i], flush=True); h, d = issue(D, T, y, torch.arange(8760, device=D.dev)); k = torch.arange(8000, device=D.dev); fu = future(T.S, start(y) + k, torch.zeros_like(k), 24).mean(1); print("   error of the 24-h mean of the trajectories", ((h[:8000, :, :24].float().mean((1, 2)) / 255).to(fu) - fu).pow(2).mean().sqrt().item(), "(years before: about .096)", flush=True)
        torch.save(dict(hour=h, day=d, cf=w.float().cpu(), pv=pv.float().cpu()), f.with_suffix(".tmp")); f.with_suffix(".tmp").rename(f); print("written", f.name, flush=True)
    print("WRITE DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--go", action="store_true"); a = ap.parse_args(); assert a.cmd == "check" or a.go, "waits for the frozen plant and the expected gaps"; dict(check=check, fetch=fetch, write=write)[a.cmd]()
