"""Batch 27, set B2: forecasts for the expanded (written) years of kasso_dataset1.zip, model new_network. There are no maps for them: head w3 at b = 0 with the speed-only own-site ridge of rl1/path72s.py (wind speed of the last 720 h, the power made from it, hour and season). Nothing is moved or stretched after drawing.
Past of the first hours of a year: the last 744 h of the copy with the same number of the source year before, so no hour of the year itself is known early. Heads as for 2005-2020: three parts, ridge fitted on 1981-2004. Copies have no 29 February: calendar of a year of 365 days.
wind: min(v, 25), sun: min(GHI, cap) with --clip as in the training data; default: as written.
python -m rl1.path72x smoke | write --years 2021 --copies 0:20 [--clip CAP]   -> out/p15wh3_x000/wind_{year}_{copy}.pt (hour, day, cf, pv)"""
import argparse, math
import numpy as np, torch
from . import path72 as M, path72c as C3, path72s as S, p15day as D7, params as P
from .outlook import curve
from .p15gen import NC, start
X = P.ROOT / "out" / "expand" / "kasso_dataset1" / "new_network"; TO = P.ROOT / "out" / "p15wh3_x000"; PAST = 744


def read(y, k, clip=0.):
    a = np.loadtxt(X / str(y) / f"new_network_{y}_{k:02d}.csv", delimiter=",", skiprows=1, usecols=(1, 2)); assert a.shape == (8760, 2) and np.isfinite(a).all() and (a >= 0).all(); v, g = a.T; n = int((v > 25).sum()), int((g > clip).sum()) if clip else 0
    if clip: v, g = np.minimum(v, 25), np.minimum(g, clip)
    return torch.from_numpy(v.copy()), torch.from_numpy(.86 * g / 1000).clamp(0, 1), n


class One:
    """a single written series in the place of the site's record; hour 0 of the year = index PAST"""
    def __init__(self, L, v, y, cf=None):
        self.L, dv = L, L.dv; self.v = v.to(dv).float(); self.cf = (curve(v.to(dv).double()) if cf is None else cf.to(dv)).float(); t = start(2005) + (torch.arange(len(v), device=dv) - PAST) % 8760; self.cal = L.D.cal[t]; self.v0 = v

    def inp(self, i, b):
        """i [N] index of the hour of issue"""
        h = i[:, None] + torch.arange(-719, 1, device=i.device); own = self.L.own(self.v[h], self.cf[h], self.cal[i], None); j = i[:, None] + torch.arange(-5, 1, device=i.device); return own, b * 0, torch.stack([self.v[j] / 6 - 1, self.cf[j] * 2 - 1], 2), torch.cat([self.cal[i], M.inv(own) / 6 - 1, torch.zeros(len(i), C3.AGES, device=i.device)], 1)


def tools():
    L = S.Lines(); z = M.fixed(L.dv); G = []
    for g in range(3): n = D7.Head().to(L.dv).eval(); n.load_state_dict(torch.load(P.ROOT / "out" / "p15w2_b000" / f"day47_g{g}.pt", map_location=L.dv)); G.append(n)
    return L, z, G, D7.noise(L.dv)


@torch.no_grad()
def issue(L, z, G, z7, o, hours):
    h, d = [], []
    for i in hours.split(256): x = M.draw(L.H, o, PAST + i, 0., z, None); m = o.inp(PAST + i, torch.zeros(len(i), device=L.dv))[0].clamp(.005, .995); ph = i * (2 * math.pi / 8766); d3 = x.view(len(i), NC, 3, 24).mean(3); d.append(torch.cat([d3, D7.draw(G, 2021, m, torch.stack([ph.sin(), ph.cos()], 1).float(), d3, z7)], 2)); h.append(x)
    return torch.cat(h), torch.cat(d)


def smoke():
    """no plant, no cost: real 2010 through this code against the way the real years are written, then one written copy of 2010, and what the clipping would change (source years 2009, 2010 only)"""
    import time
    from .store import Store
    L, z, G, z7 = tools(); D, dv = L.D, L.dv; T = L.T; s = start(2010); hrs = torch.arange(0, 8760, 41, device=dv); r = One(L, L.v[s - PAST:s + 8760].cpu(), 2010, D.cf[s - PAST:s + 8760]); a, _ = issue(L, z, G, z7, r, hrs)
    own = L.own(*L.hist(s + hrs), D.cal[s + hrs], None); T.M[s + hrs, 1] = T.M[s + hrs, 0] = own; b = torch.cat([M.draw(L.H, T, s + i, 0., z, None) for i in hrs.split(256)]); print("real 2010: largest difference to the present way", (a - b).abs().max().item(), "calendar difference", (r.cal[PAST + hrs] - D.cal[s + hrs]).abs().max().item(), flush=True)
    st = Store("cuda"); i = int(torch.nonzero((st.source_year == 2010) & st.is_real)[0]); w = st.cf_wind[i, :8760]; vr = L.v[s:s + 8760]; print("real 2010: series' wind power against the power curve of the record", (w - D.cf[s:s + 8760]).abs().max().item(), "| hours over 25 m/s", int((vr > 25).sum()), "largest sun cf", st.cf_pv[i, :8760].max().item())
    e = [(int((L.v[start(y):start(y) + 8760] > 25).sum()), [round(q, 2) for q in st.cf_wind[int(torch.nonzero((st.source_year == y) & st.is_real)[0]), :8760][L.v[start(y):start(y) + 8760] > 25].tolist()][:4]) for y in (2005, 2007, 2011, 2013, 2018)]; print("hours over 25 m/s in real years and their wind power in our series:", e)
    v0, _, _ = read(2009, 0); v, pv, n = read(2010, 0); tic = time.time(); o = One(L, torch.cat([v0[-PAST:], v]), 2010); x, d = issue(L, z, G, z7, o, hrs[hrs < 8680]); q = hrs[hrs < 8680]; y = o.cf[PAST + q[:, None] + 1 + torch.arange(72, device=dv)]; f = lambda u, k: u[..., :k].mean(-1)
    print("written 2010_00:", tuple(x.shape), tuple(d.shape), "no missing values", bool(torch.isfinite(x).all() and torch.isfinite(d).all()), "in 0..1", bool(x.min() >= 0 and x.max() <= 1), "| mean wind power", round(o.cf[PAST:].mean().item(), 3), "real 2010", round(w.mean().item(), 3), "sun", round(pv.mean().item(), 4), "real", round(st.cf_pv[i, :8760].mean().item(), 4), "hours over 25 m/s", n[0])
    a, yr = a[: len(q)], D.cf[s + q[:, None] + 1 + torch.arange(72, device=dv)].float()
    for nm, X_, Y_ in (("written 2010_00", x, y), ("real 2010      ", a, yr)): print(f"   {nm}: " + " | ".join(f"hours 1-{k}: error {(f(X_, k).mean(1) - f(Y_, k)).pow(2).mean().sqrt():.3f}, CRPS {M.crps(f(X_, k), f(Y_, k)):.3f}, spread {f(X_, k).var(1).mean().sqrt():.3f}" for k in (3, 24, 72)))
    print(f"time for one whole year about {(time.time() - tic) / len(q) * 8760:.0f} s, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB\nSMOKE DONE", flush=True)


def write(a):
    TO.mkdir(exist_ok=True); L, z, G, z7 = tools(); f8 = lambda q: (q * 255).round().byte().cpu(); u, w = [int(q) for q in a.copies.split(":")]
    for y in [int(q) for q in a.years.split(",")]:
        for k in range(u, w):
            f = TO / f"wind_{y}_{k:02d}.pt"
            if f.exists(): continue
            v0, v, pv = read(y - 1, k, a.clip)[0], *read(y, k, a.clip)[:2]; o = One(L, torch.cat([v0[-PAST:], v]), y); H, D_ = [], []
            for i in torch.arange(8760, device=L.dv).split(1024): h, d = issue(L, z, G, z7, o, i); H.append(f8(h)); D_.append(f8(d))
            torch.save(dict(hour=torch.cat(H), day=torch.cat(D_), cf=o.cf[PAST:].cpu(), pv=pv.float()), f.with_suffix(".tmp")); f.with_suffix(".tmp").rename(f); print("written", f.name, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--years"); ap.add_argument("--copies", default="0:20"); ap.add_argument("--clip", type=float, default=0.); a = ap.parse_args(); smoke() if a.cmd == "smoke" else write(a)
