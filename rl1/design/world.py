"""Batch 24: weather and courses of the selection years 1981-2000 (without 1984, 1993). Real wind; courses of head w3, each year by a head that did not see it (files of p15wh3_b100); sun of the years and of the courses from days of 2001-2004 only.
P15=p15wh3_b100 python -m rl1.design.world  -> out/design/sun.pt"""
import torch
from .. import p15 as M, params as P
from ..p15 import OLD, PO, Grid, Plants, Some, Store, World, start
from .years import DONOR, SEL
import numpy as np
F = P.ROOT / "out" / "design" / "sun.pt"


class Sel(World):
    def __init__(self, k, only=SEL, courses=True):
        assert PO.name == "p15wh3_b100"; st = self.st = Store("cuda"); dv = self.dv = st.dev; self.k = k; self.G6 = Grid(Plants(M.Plants_caps(st)), 48, joint=True); self.G = Grid(self.G6.pl, 48, prices=(0.0,), joint=True); self.cap = self.G.pl.caps.float(); self.years = list(OLD); self.train = []; self.R0 = st.R
        self.wind = {y: torch.load(PO / f"wind_{y}.pt") for y in OLD}; new = torch.stack([self.wind[y]["cf"][:8760] for y in OLD]).to(dv); z = np.load(P.ROOT.parent / "maps" / "sun.npz")["cf"]; real = torch.stack([torch.from_numpy(z[start(y):start(y) + 8760]) for y in OLD]).to(dv); a = torch.tensor([y in DONOR for y in OLD], device=dv); assert not torch.isnan(real[a]).any()
        self.extend(new, torch.where(a[:, None], real, torch.zeros_like(real))); self.row = torch.tensor([self.R0 + i for i in range(len(OLD))], device=dv); self.isold = torch.ones(len(OLD), dtype=torch.bool, device=dv); self.tr = self.row[a]          # donors: real days of 2001-2004
        o = torch.zeros(1, dtype=torch.long, device=dv); self.nearest(o, torch.zeros(1, device=dv), torch.zeros(1, device=dv)); s = torch.load(F, map_location=dv) if F.exists() else None; st.cf_pv[self.row, :8760] = (s["old"] if s else self.oldsun(new)).to(st.cf_pv.dtype); assert (st.cf_pv[self.tr, :8760] - real[a]).abs().max() < 1e-6
        if courses: self.have = [OLD.index(y) for y in only]; f_ = lambda q: torch.stack([self.wind[y][q] for y in only]).to(dv); self.Hw, self.Dw = Some(f_("hour"), self.have, len(OLD)), Some(f_("day"), self.have, len(OLD)); self.Sx = s["idx"].to(dv) if s else None
        self.wind = None

    def nets(self, tag=None):
        from ..hist import OUT
        from ..vnet import VNet
        from .years import check, HALF
        tag = tag or f"c{self.k}Ew_u{M.STOP[self.k]}"; ck = torch.load(OUT / f"{tag}.pt", map_location=self.dv); check(self.k, HALF[self.k], {tag: ck["years"].split(",")}); n = VNet(self.G6, ck["model"]["cmu"], ck["model"]["csd"], False, 0).to(self.dv).eval(); n.load_state_dict(ck["model"]); self.E = n.requires_grad_(False)


if __name__ == "__main__":
    F.parent.mkdir(parents=True, exist_ok=True); W = Sel(2); M.PO = F.parent; W.makesun(); (F.parent / "sun_2.pt").rename(F); s = torch.load(F); i = [OLD.index(y) for y in SEL]; o = s["idx"][i]; print("sun file", tuple(s["idx"].shape), "donor years used:", sorted(set((o[::3, ::97] // 31).unique().tolist())), "of", DONOR, "| mean sun of the selection years", s["old"][i].mean().item(), "of 2001-2004", s["old"][-4:].mean().item(), flush=True)
    W = Sel(2); from ..fuse import chosen; T = torch.arange(5, 8760, 7, device=W.dv); w, x, _ = chosen(W, torch.full_like(T, 8), T, torch.zeros_like(T), 256); r = W.row[8]; h = (T[:, None] + 1 + torch.arange(24, device=W.dv)) % 8760; print("1989, first 24 h: mean wind of the courses / truth", w[..., :24].mean().item(), W.st.cf_wind[r, h].mean().item(), "sun", x[..., :24].mean().item(), W.st.cf_pv[r, h].mean().item(), "| error of the 24-h mean, wind", (w[..., :24].mean((1, 2)) - W.st.cf_wind[r, h].mean(1)).pow(2).mean().sqrt().item())
