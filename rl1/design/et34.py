"""Batch 34: value network Et, structure, loss, optimiser, schedule and seed of Ew (rl1/vnet.py --wide), one network, real weather 1981-2004 (sun of 1981-2000 from days of 2001-2004). The encoder start is fitted anew on the same years.
python -m rl1.design.et34 enc --set check|all [--steps N]      -> Qt34_{set}.pt; check: 1981-1998, loss on 1999-2004 every 500 steps, best step kept; all: 24 years, exactly N steps
python -m rl1.design.et34 train --set check|all --stop N       -> out/batch6/Et34{set}_u{u}.pt every 500 updates
python -m rl1.design.et34 judge                                error of the value differences of the check run at every kept update, on whole years of its own policy (no closing value); old Ew beside it
Rule, fixed before any result: number of updates = lowest total error on the six years 1999-2004."""
import argparse, copy, json, math, time
import torch, torch.nn as nn
from .. import params as P, vnet as V
from ..fast import plan, walk
from ..fores import endv
from ..grid import Grid, Plants
from ..hist import OUT
from ..p15gen import OLD
from ..qpred import OUT as FO, QPred, fut_of, window
from .years34 import TRAIN, guard
FIT, OUTY = tuple(range(1981, 1999)), tuple(range(1999, 2005)); UPD, B, L, EV = 8850, 32, 168, 500
LO, HI = (19., 8.5, 7, .28, 2200.), (47., 25., 13, 2.8, 16500.)


class Wx:
    """the weather of 1981-2004 only; nothing else is loaded"""
    def __init__(self, ys):
        import numpy as np
        z = np.load(P.ROOT / "out" / "share" / "c34" / "weather_1981_2004_s0104.npz"); i = [z["years"].tolist().index(y) for y in ys]; dv = self.dev = "cuda"; self.cf_wind, self.cf_pv = torch.from_numpy(z["wind"][i]).to(dv), torch.from_numpy(z["sun"][i]).to(dv); assert self.cf_wind.shape == (len(ys), 8760) and torch.isfinite(self.cf_pv).all(); t = torch.arange(8760, device=dv); self.n = torch.full((len(ys),), 8760, device=dv); self.hod, self.doy = (t % 24).float().expand(len(ys), -1), self.day(t).expand(len(ys), -1); self.years = ys

    def add(self, ys, mix="g"):
        """generated copies of these source years behind the real rows; self.k real rows"""
        from ..outlook import curve
        import numpy as np
        self.k = len(self.years); F = [np.load(P.ROOT / "gen8104" / q / f"y{y}.npz") for q in dict(g=("",), h=("", "more"))[mix] for y in ys]; assert all((f["source_year"] == y).all() for f, y in zip(F, list(ys) * 2)) and sum(len(f["wind"]) for f in F) == dict(g=20, h=50)[mix] * len(ys); c = lambda n: torch.from_numpy(np.concatenate([f[n] for f in F])).to(self.dev).double(); w, s = curve(c("wind")).float(), (.86 * c("ghi") / 1000).clamp(0, 1).float(); self.cf_wind, self.cf_pv = torch.cat([self.cf_wind, w]), torch.cat([self.cf_pv, s]); m = len(self.cf_wind); self.n = torch.full((m,), 8760, device=self.dev); self.hod, self.doy = self.hod[:1].expand(m, -1), self.doy[:1].expand(m, -1); print("generated years added:", m - self.k, "copies of", list(ys), flush=True); return self

    def rows(self, n, g):
        """rows of a batch: real years, or half real and half generated"""
        if not hasattr(self, "k"): return torch.randint(len(self.years), (n,), generator=g, device=self.dev)
        h = n // 2; return torch.cat([torch.randint(self.k, (h,), generator=g, device=self.dev), torch.randint(self.k, len(self.cf_wind), (n - h,), generator=g, device=self.dev)])

    @staticmethod
    def day(t): return (t // 24 + DOY0).float()

    def wx(self, r, t, o): i = (t[:, None] + o[None]) % 8760; return self.cf_wind[r[:, None], i], self.cf_pv[r[:, None], i]


DOY0 = 1          # compared with the store in `cal`


def cal():
    from ..store import Store
    st = Store("cuda"); r = int(torch.nonzero((st.n == 8760) & st.is_real)[0]); w = Wx(FIT); print("store hour", st.hod[r, :26].tolist(), "day", st.doy[r, [0, 23, 24, 8759]].tolist(), "ours", w.doy[0, [0, 23, 24, 8759]].tolist()); assert torch.equal(st.hod[r, :8760], w.hod[0]) and torch.equal(st.doy[r, :8760], w.doy[0]); print("CALENDAR OK")


def box(n, gen, dv="cuda"):
    lo, hi = [torch.tensor(x, device=dv, dtype=torch.float64) for x in (LO, HI)]; c = lo + torch.rand(n, 5, generator=gen, device=dv, dtype=torch.float64) * (hi - lo); c[:, 2] = torch.randint(7, 14, (n,), generator=gen, device=dv).double(); return c


def enc(a):
    ys = FIT if a.set == "check" else TRAIN; guard(f"encoder start of Et, {a.set}", ys); st, ho = Wx(ys), Wx(OUTY); a.mix and st.add(ys, a.mix); torch.manual_seed(0); gen = torch.Generator(device="cuda").manual_seed(0); hg = torch.Generator(device="cuda").manual_seed(1); dr = lambda s, n, g: (s.rows(n, g), torch.randint(8760, (n,), generator=g, device="cuda")); held = [dr(ho, 8192, hg) for _ in range(6)]; m = QPred().to("cuda"); steps = 15000; opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=.01); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps, pct_start=.05); best = 1e9; f = FO / f"Qt34{a.mix}_{a.set}.pt"; tic = time.time(); tr = 0.
    N = steps if a.set == "check" else a.steps or json.loads((P.ROOT / "out" / "c34" / f"enc{a.mix}.json").read_text())["steps"]
    for s in range(1, N + 1):
        r, t = dr(st, 1024, gen)
        with torch.autocast("cuda", dtype=torch.float16): l = m.loss(window(st, r, t), fut_of(st, r, t))
        opt.zero_grad(set_to_none=True); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step(); sch.step(); tr += l.item() / 500
        if s % 500 == 0 and a.set == "check":
            m.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16): h = sum(m.loss(window(ho, r, t), fut_of(ho, r, t)).item() for r, t in held) / 6
            m.train(); print(f"encoder step {s}: loss on 1981-1998 {tr:.5f}, on 1999-2004 {h:.5f}, {time.time() - tic:.0f} s", flush=True); tr = 0.
            if h < best: best = h; torch.save(dict(model=m.state_dict(), step=s, held=h, years=ys), f); (P.ROOT / "out" / "c34" / f"enc{a.mix}.json").write_text(json.dumps(dict(steps=s, held=h)))
    if a.set == "all": torch.save(dict(model=m.state_dict(), step=N, years=ys), f)
    print("ENC DONE", a.set, torch.load(f)["step"], f"{time.time() - tic:.0f} s", flush=True)


def train(a):
    ys = FIT if a.set == "check" else TRAIN; stop = a.stop or json.loads((P.ROOT / "out" / "c34" / f"steps{a.mix}.json").read_text())["updates"]; guard(f"Et, {a.set}, {stop} updates of a schedule of {UPD}", ys); torch.manual_seed(0); V.QTAG = f"Qt34{a.mix}_{a.set}"; assert set(torch.load(FO / f"{V.QTAG}.pt")["years"]) == set(ys); st = Wx(ys); a.mix and st.add(ys, a.mix); dv = "cuda"; gen = torch.Generator(device=dv).manual_seed(0); allc = box(4096, gen); G = Grid(Plants(allc), 48, joint=True); cp_ = allc.float(); print("plants from", allc.amin(0).tolist(), "to", allc.amax(0).tolist(), flush=True)
    net = V.VNet(G, cp_.mean(0), cp_.std(0)).to(dv); ema = copy.deepcopy(net).requires_grad_(False); isenc = lambda n: n.startswith(("enc", "inp", "pos")); opt = torch.optim.Adam([dict(params=[p for n, p in net.named_parameters() if isenc(n)], lr=1e-4), dict(params=[p for n, p in net.named_parameters() if not isenc(n)], lr=1e-3)]); base = [1e-4, 1e-3]; gen = torch.Generator(device=dv).manual_seed(0); A = argparse.Namespace(ema=.99); acc = []; tic = time.time(); from ..fast import sweep; M = L - 24
    for u in range(stop):
        for g, b in zip(opt.param_groups, base): g["lr"] = b * min(1., (u + 1) / 100) * (.05 + .95 * .5 * (1 + math.cos(math.pi * u / UPD)))
        r = st.rows(B, gen); d = torch.randint(4096, (B,), generator=gen, device=dv); T = (torch.randint(8760, (B,), generator=gen, device=dv)[:, None] + torch.arange(L, device=dv)) % 8760; rr = r[:, None].expand_as(T); cp = cp_[d]; win = window(st, rr.reshape(-1), T.reshape(-1)); C = net(win, cp[:, None].expand(B, L, 5).reshape(-1, 5)).view((B, L) + G.shape)
        with torch.no_grad(): Y = sweep(G, d, st.cf_wind[rr, T], st.cf_pv[rr, T], C.detach(), ema(win.view(B, L, 48, 6)[:, -1], cp))
        ch = cp[:, None, 4].expand(B, M).reshape(-1); l = [((x - y) ** 2).mean() for x, y in zip(V.diffs(C[:, :M].flatten(0, 1), G.f, ch), V.diffs(Y[:, :M].flatten(0, 1), G.f, ch))]; loss = l[0] + .02 * l[1] + .005 * l[2]; opt.zero_grad(set_to_none=True); loss.backward(); gn = nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); V.step_ema(ema, net, A, u + 1); acc.append([x.item() for x in l] + [float(gn)])
        if (u + 1) % 100 == 0: m = torch.tensor(acc).mean(0).tolist(); acc = []; print(f"u {u + 1}: loss tank {m[0]:.5f} load {m[1]:.5f} warm {m[2]:.5f} |g| {m[3]:.2f}, {(time.time() - tic) / (u + 1):.2f} s an update", flush=True)
        if (u + 1) % EV == 0 or u + 1 == stop: f = OUT / f"Et34{a.mix}{a.set}_u{u + 1}.pt"; torch.save(dict(model=ema.state_dict(), u=u + 1, years=",".join(map(str, ys)), box=(LO, HI)), f.with_suffix(".tmp")); f.with_suffix(".tmp").rename(f)
    print("TRAIN DONE", a.set, flush=True)


@torch.no_grad()
def error(net, G, st, d, r):
    """paths d x r over whole years: squared errors of the differences of the network against its own policy booked to the end of the year -> [path, 3]"""
    dv = "cuda"; n = len(d); cp = G.pl.caps[d].float(); J = endv(G, G.pl, d, .75 * G.pl.caps[d][:, 4], G.q.float()[None].expand(n, -1)); S = torch.zeros(n, 3, device=dv, dtype=torch.float64); N = 0; h = 6
    for b in range(8760, 0, -h):
        t = torch.arange(b - h, b, device=dv); rr = r[:, None].expand(n, h).reshape(-1); tt = t[None].expand(n, h).reshape(-1); dd = d[:, None].expand(n, h).reshape(-1); C = net(window(st, rr, tt), cp[:, None].expand(n, h, 5).reshape(-1, 5)); p = {k: v.view((n, h) + v.shape[1:]) for k, v in plan(G, dd, st.cf_wind[rr, tt], st.cf_pv[rr, tt], C).items()}; C = C.view((n, h) + G.shape)
        for i in range(h - 1, -1, -1):
            if b <= 8760 - 336: S += torch.stack([((x - y) ** 2).flatten(1).mean(1) for x, y in zip(V.diffs(C[:, i], G.f, cp[:, 4]), V.diffs(J, G.f, cp[:, 4]))], 1).double(); N += 1
            J = walk(G, {k: v[:, i] for k, v in p.items()}, J); J = J - J[:, :1, :1, :1]
    return S / N


def design(a):
    """batch 35: error of the FINAL networks A, B, C (24 years) on real 2005-2015, same 12 plants and measure as judge; nothing is chosen from it"""
    import csv, numpy as np
    from .years34 import DESIGN
    guard("error of the final A, B, C", TRAIN, DESIGN, "design"); dv = "cuda"; z = np.load(P.ROOT / "out" / "share" / "c34" / "weather_2005_2025_s0104.npz"); i = [z["years"].tolist().index(y) for y in DESIGN]; st = Wx(TRAIN[:len(DESIGN)]); st.cf_wind, st.cf_pv = torch.from_numpy(z["wind"][i]).to(dv), torch.from_numpy(z["sun"][i]).to(dv); st.years = DESIGN; n = len(DESIGN); pl = box(12, torch.Generator(device=dv).manual_seed(34)); G = Grid(Plants(pl), 48, joint=True); d = torch.arange(12, device=dv).repeat_interleave(n); r = torch.arange(n, device=dv).repeat(12); w = torch.tensor([1., .02, .005], device=dv, dtype=torch.float64); L_ = [["network", "updates", "year", "total_error", "tank_part"]]
    for nm, m in (("A", ""), ("B", "g"), ("C", "h")):
        s = P.ROOT / "out" / "c34" / f"steps{m}.json"
        if not s.exists(): print(nm, "not there yet"); continue
        u = json.loads(s.read_text())["updates"]; ck = torch.load(OUT / f"Et34{m}all_u{u}.pt", map_location=dv); assert ck["years"] == ",".join(map(str, TRAIN)); V.QTAG = f"Qt34{m}_all"; net = V.VNet(G, ck["model"]["cmu"], ck["model"]["csd"]).to(dv).eval(); net.load_state_dict(ck["model"]); e = torch.cat([error(net, G, st, d[q], r[q]) for q in torch.arange(12 * n, device=dv).split(48)]); x = (e @ w).view(12, n).mean(0).tolist(); k = e[:, 0].view(12, n).mean(0).tolist(); L_ += [[nm, u, y, f"{x[j]:.6f}", f"{k[j]:.6f}"] for j, y in enumerate(DESIGN)]; print(f"{nm} at {u} updates, real 2005-2015: total error {sum(x) / n:.5f}, tank part {sum(k) / n:.5f}, by year {[round(v, 4) for v in x]}", flush=True)
    csv.writer(open(P.ROOT / "out" / "share" / "c34" / "d35_error_ABC_2005_2015.csv", "w")).writerows(L_); print("DESIGN ERROR DONE")


def judge(a):
    guard("overfitting check of Et", FIT, OUTY, "train"); assert not set(FIT) & set(OUTY); dv = "cuda"; seen = (1983, 1986, 1989, 1992, 1995, 1998); st = Wx(OUTY + seen); pl = box(12, torch.Generator(device=dv).manual_seed(34)); G = Grid(Plants(pl), 48, joint=True); d = torch.arange(12, device=dv).repeat_interleave(12); r = torch.arange(12, device=dv).repeat(12); w = torch.tensor([1., .02, .005], device=dv, dtype=torch.float64); R = {}; tic = time.time()
    def one(name):
        f = OUT / f"{name}.pt"
        while not f.exists(): time.sleep(15); assert time.time() - tic < 9 * 3600
        time.sleep(2); ck = torch.load(f, map_location=dv); n = V.VNet(G, ck["model"]["cmu"], ck["model"]["csd"]).to(dv).eval(); n.load_state_dict(ck["model"]); e = torch.cat([error(n, G, st, d[i], r[i]) for i in torch.arange(144, device=dv).split(48)]); x = (e @ w).view(12, 12).mean(0); tk = e[:, 0].view(12, 12).mean(0); R[name] = x.tolist(); print(f"{name}: total error, unseen 1999-2004 {x[:6].mean():.5f} (1999-2000 {x[:2].mean():.5f}, 2001-2004 {x[2:6].mean():.5f}) | six training years {x[6:].mean():.5f} | tank part {tk[:6].mean():.5f} / {tk[6:].mean():.5f} | by year {[round(v, 5) for v in x[:6].tolist()]} | {time.time() - tic:.0f} s", flush=True); return x[:6].mean().item()
    V.QTAG = f"Qt34{a.mix}_check"
    while not (FO / f"Qt34{a.mix}_check.pt").exists(): time.sleep(15)
    a.mix or (one("c2Ew_u3000"), one("c4Ew_u2500")); us = list(range(EV, UPD + 1, EV)) + [UPD]; E = {u: one(f"Et34{a.mix}check_u{u}") for u in us}; b = min(E, key=E.get); (P.ROOT / "out" / "c34" / f"steps{a.mix}.json").write_text(json.dumps(dict(updates=b, error=E, all=R))); print(f"JUDGE DONE best {b} updates, error {E[b]:.5f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--set", default="check"); ap.add_argument("--steps", type=int, default=0); ap.add_argument("--stop", type=int, default=0); ap.add_argument("--mix", default="", help="half of every batch generated years: g = 480 (Et2, B), h = 1,200 (C)"); a = ap.parse_args(); cal() if a.cmd == "cal" else dict(enc=enc, train=train, judge=judge, design=design)[a.cmd](a)
