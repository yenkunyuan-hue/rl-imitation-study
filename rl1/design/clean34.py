"""Batch 34: forecast files with sun days of 2001-2004 only, for every year. Wind trajectories unchanged (files of p15wh3_b100 / r100, 2014 and 2015 new by the same code).
P15=p15wh3_b100 python -m rl1.design.clean34 donors            sun of 1981-2000: list of the source years of every day, rebuilt and compared with out/design/sun.pt; writes the weather of 1981-2004
... wind                                                       2014, 2015 (new) and 2010 (compared with its stored file)
... files --items 2005,2006                                    sun days -> out/c34/sun_{y}.pt; 16 kept trajectories, mean of the 256 -> out/share/c34/*_s0104.npz
... weather                                                    real wind and sun 2005-2025 -> weather_2005_2025_s0104.npz"""
import argparse, collections, hashlib, os, time
import numpy as np, torch
from . import export16 as X16
from .. import params as P
from ..fuse import chosen
from ..p15 import NC, OLD, PO, Some
from .world import Sel
from .years34 import DONOR, TRAIN, guard
R = P.ROOT / "out"; C = R / "c34"; O = R / "share" / "c34"; f8 = lambda x: (x * 250).round().byte().cpu().numpy()
LEAP = (2008, 2012, 2016, 2020, 2024)


def wpath(y): return R / "p15wh3_x000" / f"wind_{y}.pt" if isinstance(y, str) else R / "p15wh3_r100" / f"wind_{y}.pt" if y > 2020 else C / f"wind_{y}.pt" if y in (2014, 2015) else R / "p15wh3_b100" / f"wind_{y}.pt"


def real(y):
    """[2, 8760] cf of wind and sun, 2005-2025; "2021_07" = generated copy 7 of 2021 (own-site forecast, b = 0)"""
    
    if isinstance(y, str) or y > 2020: o = torch.load(wpath(y)); return torch.stack([o["cf"][:8760].float(), o["pv"][:8760].float()])
    z = np.load(R / "design" / "d33_weather.npz"); i = z["years"].tolist().index(y); return torch.stack([torch.from_numpy(z["real_wind"][i]).float(), torch.from_numpy(z["real_sun"][i]).float()])


class W34(Sel):
    """any years 1981-2025 as series of their own behind the store's; W.ix[y] = index for courses, W.row = series. The donors (W.tr) are the real days of 2001-2004"""
    def __init__(self, items, courses=True, sun=True):
        super().__init__(2, courses=False); st, dv = self.st, self.dv; assert sorted(st.source_year[self.tr].tolist()) == list(DONOR); m, n0, r0 = len(items), len(self.years), st.R; f = [torch.load(wpath(y), map_location="cpu") for y in items]; w = []
        for y, o in zip(items, f):
            if y in OLD: i = self.row[OLD.index(y)]; w.append(torch.stack([st.cf_wind[i, :8760].float(), st.cf_pv[i, :8760].float()]))
            else: w.append(real(y).to(dv))
            assert (w[-1][0].cpu() - o["cf"][:8760].float()).abs().max() < 1e-3, ("wind of the file against the weather", y)
        w = torch.stack(w); pad = lambda x: torch.cat([x, torch.zeros(m, st.T - 8760, device=dv)], 1); st.cf_wind, st.cf_pv = torch.cat([st.cf_wind, pad(w[:, 0]).to(st.cf_wind.dtype)]), torch.cat([st.cf_pv, pad(w[:, 1]).to(st.cf_pv.dtype)])
        like, leap = int(self.row[0]), int(torch.nonzero((st.source_year == 2020) & st.is_real)[0]); lk = torch.tensor([leap if y in LEAP else like for y in items], device=dv); c = lambda x: torch.cat([x, x[lk.to(x.device)]])
        for q in ("month", "hod", "doy", "n", "is_real", "is_val"): setattr(st, q, c(getattr(st, q)))
        st.n[r0:] = 8760; add = torch.arange(m, device=dv); st.w_val = torch.cat([st.w_val, torch.zeros(m, dtype=st.w_val.dtype, device=dv)]); st.source_year = torch.cat([st.source_year, torch.tensor([int(str(y)[:4]) for y in items], device=dv, dtype=st.source_year.dtype)]); st.w_run = torch.cat([st.w_run, r0 + add]); st.wid = torch.cat([st.wid, st.W + add]); st.W += m; st.R += m
        self.row = torch.cat([self.row, r0 + add]); self.years = [f"old{y}" for y in self.years] + list(items); self.ix = {y: n0 + i for i, y in enumerate(items)}; self.have = list(range(n0, n0 + m)); N = n0 + m
        if courses: g = lambda q: Some(torch.stack([o[q] for o in f]).to(dv), self.have, N); self.Hw, self.Dw = g("hour"), g("day"); self.Sx = Some(torch.stack([torch.load(wpath(y).with_name(f"sun_{y}.pt") if isinstance(y, str) else C / f"sun_{y}.pt") for y in items]).to(dv), self.have, N) if sun else None

    @torch.no_grad()
    def sun(self, year):
        """as World.makesun, hourly starts, same random numbers"""
        y = self.ix[year]; T = torch.arange(8760, device=self.dv); u = torch.randint(12, (NC, 7), generator=torch.Generator().manual_seed(5)).to(self.dv); o = torch.zeros(8760, NC, 7, dtype=torch.int16); r = self.row[y]; m = torch.cat([self.Hw[y].float().view(8760, NC, 3, 24).mean(3), self.Dw[y].float()[:, :, 3:]], 2) / 255; ny = self.st.source_year[r][None]
        for i in T.split(128):
            prev = self.st.cf_pv[r][(T[i][:, None] - 23 + torch.arange(24, device=self.dv)) % 8760].mean(1)[:, None].expand(-1, NC)
            for b in range(7): t0 = T[i] + 1 + 24 * b; j = self.nearest(t0, m[i, :, b], prev, ny.expand(len(i))).gather(2, u[None, :, b:b + 1].expand(len(i), -1, -1))[..., 0]; o[i.cpu(), :, b] = j.short().cpu(); prev = self.cum[1][j // 31, (t0[:, None] + 24 * (j % 31 - 15)) % 8760 + 24]
        f = C / f"sun_{year}.pt"; torch.save(o, f.with_suffix(".tmp")); f.with_suffix(".tmp").rename(f); d = torch.bincount((o // 31).long().flatten(), minlength=4).tolist(); assert len(d) == 4 and (year not in DONOR or d[DONOR.index(year)] == 0); return dict(zip(DONOR, d))


def save(n, **o): f = O / n; np.savez_compressed(O / (n + ".part.npz"), **o); os.rename(O / (n + ".part.npz"), f); x = f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {n}"; (O / f"{n}.sha").write_text(x + "\n"); print(x, flush=True)


def donors():
    W = Sel(2, courses=False); st = W.st; rec = []; old = W.donor
    def donor(idx, t0, x): rec.append(st.source_year[W.tr[idx // 31]].cpu()); return old(idx, t0, x)
    W.donor = donor; new = st.cf_wind[W.row, :8760].float(); st.cf_pv[W.row[:20], :8760] = 0; s = torch.load(R / "design" / "sun.pt", map_location="cpu")["old"].cpu().float(); a = W.oldsun(new).cpu(); D = torch.stack(rec, 1); print("rebuilt sun of 1981-2004 against out/design/sun.pt, largest difference by year:", [(y, round((a[i] - s[i]).abs().max().item(), 7)) for i, y in enumerate(OLD)], flush=True)
    for i, y in enumerate(OLD): print(y, "real record" if y in DONOR else "source years of the 365 days " + str(dict(sorted(collections.Counter(D[i].tolist()).items()))) + f" mean sun {s[i].mean().item():.4f}", flush=True)
    assert set(D.flatten().tolist()) <= set(DONOR) and (a - s).abs().max() < 1e-6; guard("weather 1981-2004", TRAIN); save("weather_1981_2004_s0104.npz", wind=new.cpu().numpy(), sun=s.float().numpy(), years=np.array(OLD)); i = [OLD.index(1984), OLD.index(1993)]; save("weather_1984_1993_s0104.npz", wind=new.cpu().numpy()[i], sun=s.float().numpy()[i], years=np.array([1984, 1993])); print("DONORS DONE")


def wind():
    from .. import path72r as M
    ys = [2014, 2015, 2010]; D, T, raw, own = M.build(ys, False); print("maps module and own-site ridge without a gap:", bool(torch.isfinite(raw).all() and torch.isfinite(own).all()), flush=True)
    for y in ys[::-1]:
        w = D.cf[M.start(y):M.start(y) + 8760].float().cpu(); print(y, "wind of the archive against the weather file, largest difference", (w - real(y)[0]).abs().max().item(), flush=True); h, d = M.issue(D, T, y, torch.arange(8760, device=D.dev)); k = torch.arange(8000, device=D.dev); fu = M.future(T.S, M.start(y) + k, torch.zeros_like(k), 24).mean(1); print("   error of the 24-h mean", ((h[:8000, :, :24].float().mean((1, 2)) / 255).to(fu) - fu).pow(2).mean().sqrt().item(), flush=True)
        if y == 2010: o = torch.load(wpath(y)); e = (h.int() - o["hour"].int()).abs(); g = (d.int() - o["day"].int()).abs(); print("2010 against its stored file: equal", (e == 0).float().mean().item(), "within 1/255", (e <= 1).float().mean().item(), "more than 2/255", int((e > 2).sum()), "of", e.numel(), "| days equal", (g == 0).float().mean().item(), "more than 2/255", int((g > 2).sum()), flush=True); assert (e > 2).float().mean() < 1e-4 and (g > 2).float().mean() < 1e-4, "STOP: the code does not give the stored trajectories"
        else: assert torch.isfinite(own).all(); f = wpath(y); torch.save(dict(hour=h, day=d, cf=w), f.with_suffix(".tmp")); f.with_suffix(".tmp").rename(f); print("written", f.name, flush=True)
    print("WIND DONE")


def files(it):
    tic = time.time(); guard("forecast files, sun days", DONOR); X16.O = O
    for c in range(0, len(it), 5):
        q = it[c:c + 5]; W = W34(q, sun=False)
        for y in q: print(y, "sun days by source year", W.sun(y), f"{time.time() - tic:.0f} s", flush=True)
        W.Sx = Some(torch.stack([torch.load(C / f"sun_{y}.pt") for y in q]).to(W.dv), W.have, len(W.years)); dv = W.dv; T = torch.arange(8760, device=dv)
        for y in q:
            i = W.ix[y]; h = W.Hw[i]; o = torch.load(wpath(y))["hour"]; assert torch.equal(h.cpu(), o); x = X16.one(W, i, f"courses16_w3_b100_{y}_s0104.npz"); (O / f"courses16_w3_b100_{y}_s0104.npz.sha").write_text(x + "\n"); m = [], []
            for t in T.split(64): v = chosen(W, torch.full((len(t),), i, device=dv), t, torch.zeros_like(t), 256); [z.append(v[j][..., :24].mean(1)) for j, z in enumerate(m)]
            a, b = f8(torch.cat(m[0])), f8(torch.cat(m[1])); save(f"means_w3_b100_{y}_s0104.npz", mean_wind=a, mean_sun=b, issue_hour=np.arange(8760), lead_hours=np.arange(1, 25), scale=250, source_year=y, copy=-1)
            for g in (R / "share" / "design" / f"d24_means_{y}.npz", R / "share" / "design27" / f"d27_means_w3_b100_{y}.npz"):
                if g.exists(): z = np.load(g); print(f"   {y}: mean wind equal to {g.name}:", bool((z["mean_wind"] == a).all()), "mean sun equal:", bool((z["mean_sun"] == b).all()), flush=True)
        del W; torch.cuda.empty_cache()
    print("FILES DONE", it)


def weather(): ys = list(range(2005, 2026)); w = torch.stack([real(y) for y in ys]).numpy(); assert np.isfinite(w).all(); save("weather_2005_2025_s0104.npz", wind=w[:, 0], sun=w[:, 1], years=np.array(ys)); print("WEATHER DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--items", default=""); a = ap.parse_args()
    with torch.no_grad(): files([int(y) for y in a.items.split(",")]) if a.cmd == "files" else dict(donors=donors, wind=wind, weather=weather)[a.cmd]()
