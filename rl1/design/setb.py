"""Batch 27, set B: years after 2020 (real, b = 1) and written years (b = 0), each a series of its own behind the store's. An item is a label such as 2021 or 2021_07; its file (hour, day, cf, pv) is out/p15wh3_r100/wind_2021.pt or out/p15wh3_x000/wind_2021_07.pt.
Sun of the trajectories: days of 2001-2004 as in batch 24, the same for every fold, so that all methods read one file per year. Nothing here is trained or chosen.
python -m rl1.design.setb sun --items A,B      -> sun_{item}.pt beside the wind file
python -m rl1.design.setb out --items A,B      -> out/share/c16/courses16_w3_{b100|b000}_{item}.npz
P15=p15wh3_b100 python -m rl1.design.setb F|E|J --fold K --plants 128,143 --items A,B --tag _x   -> out/design/setb_{arm}_{fold}{tag}.pt   (only with --go, the order of batch 27)"""
import argparse, time
import torch
from . import plants as Q
Q.install()
from .. import fores, fuse as F, params as P
from ..common import KEYS, Own, start as start_state
from ..grid import Grid
from ..p15 import NC, Some, World
from .play import tables
from .world import Sel
R = P.ROOT / "out"; real = lambda q: "_" not in q or q.endswith(("_b0", "_an"))          # 2021_b0: real year, forecast without maps (batch 30)
path = lambda q, n="wind": R / "p15wh3_r100" / f"{n}_{q[:4]}.pt" if q.endswith("_an") else R / ("p15wh3_y000" if q.endswith("_b0") else "p15wh3_x000" if "_" in q else "p15wh3_r100") / f"{n}_{q}.pt"
label = lambda q: f"w3_b000_{q[:4]}" if q.endswith("_b0") else f"w3_{'b000' if '_' in q else 'b100'}_{q}"


def given(files, first, dv, scale=250):
    """batch 30, level C: the 16 trajectories of the plan come from files (48 h, own weights) in the place of rl1/fuse.py chosen; item i of the batch = year index first + i"""
    import numpy as np
    z = [np.load(f) for f in files]; assert all(o["wind"].shape == (8760, 1, 16, 48) and int(o["scale"]) == scale and (o["issue_hour"] == np.arange(8760)).all() for o in z); g = lambda n: torch.stack([torch.from_numpy(o[n][:, 0]) for o in z]).to(dv); w, s, p = g("wind"), g("sun"), g("weight").float(); assert (p.sum(-1) - 1).abs().max() < 1e-4
    return lambda W, y, t0, d, n: (w[y - first, t0].float() / scale, s[y - first, t0].float() / scale, p[y - first, t0])


class SetB(Sel):
    def __init__(self, k, items, courses=True, sun=True):
        super().__init__(k, courses=False); st, dv = self.st, self.dv; f = [torch.load(path(q), map_location="cpu") for q in items]; n0, m = len(self.years), len(items); like = int(self.row[0]); self.items = items; pad = lambda x: torch.cat([x, torch.zeros(m, st.T - 8760)], 1).to(dv); r0 = st.R
        st.cf_wind, st.cf_pv = [torch.cat([a, pad(torch.stack([o[q][:8760] for o in f]).float()).to(a.dtype)]) for a, q in ((st.cf_wind, "cf"), (st.cf_pv, "pv"))]; leap = int(torch.nonzero((st.source_year == 2020) & st.is_real)[0]); lk = torch.tensor([leap if real(q) and q[:4] == "2024" else like for q in items], device=dv); c = lambda x: torch.cat([x, x[lk.to(x.device)]])
        for q in ("month", "hod", "doy", "n", "is_real", "is_val"): setattr(st, q, c(getattr(st, q)))
        st.w_val = torch.cat([st.w_val, torch.zeros(m, dtype=st.w_val.dtype, device=dv)])
        ys = [int(q[:4]) for q in items]; st.source_year = torch.cat([st.source_year, torch.tensor(ys, device=dv, dtype=st.source_year.dtype)]); st.w_run = torch.cat([st.w_run, r0 + torch.arange(m, device=dv)]); st.wid = torch.cat([st.wid, st.W + torch.arange(m, device=dv)]); st.W += m; st.R += m
        self.row = torch.cat([self.row, r0 + torch.arange(m, device=dv)]); self.years = self.years + list(items); self.at0 = n0; self.have = list(range(n0, n0 + m)); N = n0 + m
        if courses: g = lambda q: Some(torch.stack([o[q] for o in f]).to(dv), self.have, N); self.Hw, self.Dw = g("hour"), g("day"); self.Sx = Some(torch.stack([torch.load(path(q, "sun")) for q in items]).to(dv), self.have, N) if sun else None

    def nets(self):
        from ..hist import OUT
        from ..p15 import STOP
        from ..vnet import VNet
        ck = torch.load(OUT / f"c{self.k}Ew_u{STOP[self.k]}.pt", map_location=self.dv); assert max(int(v) for v in ck["years"].split(",")) <= 2020; n = VNet(self.G6, ck["model"]["cmu"], ck["model"]["csd"], False, 0).to(self.dv).eval(); n.load_state_dict(ck["model"]); self.E = n.requires_grad_(False)

    @torch.no_grad()
    def sun(self, item):
        """as World.makesun, hourly starts"""
        y = self.years.index(item); T = torch.arange(8760, device=self.dv); u = torch.randint(12, (NC, 7), generator=torch.Generator().manual_seed(5)).to(self.dv); o = torch.zeros(8760, NC, 7, dtype=torch.int16); r = self.row[y]; m = torch.cat([self.Hw[y].float().view(8760, NC, 3, 24).mean(3), self.Dw[y].float()[:, :, 3:]], 2) / 255; ny = self.st.source_year[r][None]
        for i in T.split(128):
            prev = self.st.cf_pv[r][(T[i][:, None] - 23 + torch.arange(24, device=self.dv)) % 8760].mean(1)[:, None].expand(-1, NC)
            for b in range(7): t0 = T[i] + 1 + 24 * b; j = self.nearest(t0, m[i, :, b], prev, ny.expand(len(i))).gather(2, u[None, :, b:b + 1].expand(len(i), -1, -1))[..., 0]; o[i.cpu(), :, b] = j.short().cpu(); prev = self.cum[1][j // 31, (t0[:, None] + 24 * (j % 31 - 15)) % 8760 + 24]
        g = path(item, "sun"); torch.save(o, g.with_suffix(".tmp")); g.with_suffix(".tmp").rename(g)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("arm"); ap.add_argument("--fold", type=int, default=2); ap.add_argument("--plants", default="128"); ap.add_argument("--items", required=True); ap.add_argument("--part", type=int, default=25); ap.add_argument("--T", type=int, default=8760); ap.add_argument("--tag", default=""); ap.add_argument("--pre", default=""); ap.add_argument("--go", action="store_true"); a = ap.parse_args(); it = a.items.split(","); tic = time.time()
    if a.arm == "sun":
        it = [q for q in it if not path(q, "sun").exists()]
        for c in range(0, len(it), 5): W = SetB(2, it[c:c + 5], sun=False); [(W.sun(q), print("sun", q, f"{time.time() - tic:.0f} s", flush=True)) for q in it[c:c + 5]]; del W; torch.cuda.empty_cache()
        print("SUN DONE"); return
    if a.arm == "out":
        from .export16 import O, one
        for c in range(0, len(it), 5):
            W = SetB(2, it[c:c + 5])
            for q in it[c:c + 5]: x = one(W, W.years.index(q), f"courses16_{label(q)}.npz"); (O / f"sum_{q}.txt").write_text(x + "\n")
            del W; torch.cuda.empty_cache()
        print("OUT DONE"); return
    assert a.go or (a.T < 8760 and all(q[:4] == "2010" for q in it)), "set B is played once, after J's plant is frozen and the expected gaps are written"
    k = a.fold; ps = [int(p) for p in a.plants.split(",")]; f = Q.O / f"{a.pre}setb_{a.arm}_{k}{a.tag}.pt"; assert not f.exists(), "played once"; an = [q.endswith("_an") for q in it]; assert all(an) or not any(an); W = SetB(k, it, courses=a.arm == "J" and not an[0]); st, dv = W.st, W.dv; n, m = len(it), len(ps); y = torch.tensor([W.years.index(q) for q in it], device=dv).repeat(m); d = torch.tensor([Q.FIRST + p for p in ps], device=dv).repeat_interleave(n); r = W.row[y]; Grid.LOW = True; T = a.T; fores.FULLREC, fores.REC = True, None if a.arm == "F" else []
    if a.arm == "F":
        Z = [fores.foresight(W.G6, W.G.pl, d[i], st.cf_wind[r[i], :T], st.cf_pv[r[i], :T], start_state(W.G.pl.caps[d[i]])) for i in torch.arange(len(d), device=dv).split(72)]; o = {z: torch.cat([q[z] for q in Z]).cpu() for z in KEYS}
    else:
        W.nets(); F_, ys = tables(k, ps, dv); assert max(ys.tolist()) <= 2020; own = Own(F_, ys, torch.arange(m, device=dv).repeat_interleave(n), st.source_year[r]); me = F.Roll(W, torch.load(F.FAM / f"fuse_{k}.pt")["r"], nc=1016) if a.arm == "J" else None
        if me: me.hours = 48
        if me and an[0]: F.chosen = given([R / "share" / "an" / f"courses16_analogue_{q[:4]}.npz" for q in it], W.at0, dv); print("trajectories from the analogue files", flush=True)
        def pick(t, s):
            if t % 730 == 729: print(f"   {a.arm} fold {k} {a.tag} hour {t}, {time.time() - tic:.0f} s", flush=True)
            vt = P.C_SHORT * own(t // 24, (8800 - s["prod"]).float()); tt = torch.full((len(r),), t, device=dv); V = W.cbar(y, tt, d, vt) if a.arm == "E" else me.renew(y, tt, d, vt, part=a.part)[0]; return W.G.act(d, s, st.cf_wind[r, t], st.cf_pv[r, t], V[..., None], vt).double()
        o = {z: q.cpu() for z, q in fores.play(W.G.pl, d, st.cf_wind[r, :T], st.cf_pv[r, :T], start_state(W.G.pl.caps[d]), pick).items() if z in KEYS}
    torch.save(dict(res=o, x=torch.stack(fores.REC, 2) if fores.REC else None, plants=ps, caps=Q.table()[ps], items=it, arm=a.arm, fold=k), f); print(f"SAVED {f.name} | {time.time() - tic:.0f} s, peak {torch.cuda.max_memory_reserved() / 1e9:.1f} GB", flush=True)


if __name__ == "__main__": main()
