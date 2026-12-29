"""test 1: all effects off, random actions, the same state every hour: RPlant.step against Sim.step. test 2: balances with all effects on. test 3: check values of the curve (kWh/kg at 10 % load and full load)"""
import torch
from .. import params as P
from ..common import PL, start
from ..p15 import World
from ..sim import Sim
from .plant import LEV, NX, RPlant, params, shape

with torch.no_grad():
    for l in LEV: q = params(l, (1,)); p = torch.tensor([.25, 1.25, 2.5], dtype=torch.float64); print(l, "kWh/kg at 10, 50, 100 % load:", (p / shape(p, q["a"], q["x0"], q["x1"]) * 1000).tolist(), "| present", (p / shape(p, 0., 0., 0.) * 1000).tolist())
    W = World(2, courses=False); st = W.st; dv = W.dv; te = [i for i, y in enumerate(W.train) if y in (1984, 1993, 2002, 2006, 2018)]; d = torch.tensor(PL, device=dv).repeat_interleave(5); r = W.row[torch.tensor(te, device=dv)].repeat(5); caps = W.G.pl.caps[d].double(); B = len(d); g = torch.Generator(device=dv).manual_seed(0); u = lambda: torch.rand(B, generator=g, device=dv, dtype=torch.float64); rank = torch.arange(NX, device=dv)[None].expand(B, -1)
    for nm, eff in (("effects off", ()), ("all effects, high", (1, 2, 3, 4))):
        R = RPlant(caps, params("high", eff), torch.arange(B)); sim = Sim(caps, hard=True); s = R.begin(start(caps)); er = {}; bal = []
        for t in range(800):
            w, p = st.cf_wind[r, t].double(), st.cf_pv[r, t].double(); sup = w * caps[:, 0] + p * caps[:, 1]; a0 = torch.where(u() < .5, (sup / (P.M_PEM * caps[:, 2]) * u() * 1.3).clamp(max=1), u() * (u() < .8)); m = 250 + 1000 * u() * (s["H"] / caps[:, 4]).clamp(.1, 1); b = 2 * u() - 1; sb = torch.round(u() * caps[:, 2] * (u() < .6)) / caps[:, 2]
            if t % 50 < 5: s["H"] = s["H"] * .01          # near empty often
            n1, i1 = R.step(s, dict(P=a0 * P.M_PEM * caps[:, 2], m=m, b=b * P.C_RATE * caps[:, 3], nsb=sb * caps[:, 2], n=None), rank, t, w, p)
            if not eff:
                o = dict(E=s["E"], H=s["H"], m=s["m"], n_on=s["warm"].sum(1).double(), n_sb=torch.zeros_like(m), prod=s["prod"]); n2, i2 = sim.step(o, torch.stack([a0, m, b, sb], -1), w, p)
                for k, x, y in (("H kg", n1["H"], n2["H"]), ("E MWh", n1["E"], n2["E"]), ("m kg/h", n1["m"], n2["m"]), ("P MW", i1["P"], i2["P_PEM"]), ("n", i1["n"], i2["n_on"]), ("standby", i1["nsb"], i2["n_sb"]), ("starts", i1["n_up"], i2["n_up"]), ("unserved MW", i1["uns"], i2["P_uns"]), ("cost USD", i1["c_run"] + i1["c_uns"] + i1["c_cold"], i2["c_run"] + i2["c_uns"] + i2["c_cold"])): er.setdefault(k, []).append((x - y).abs())
            y_i = i1["run"] * (i1["p"])[:, None]; bal.append(torch.stack([(y_i.sum(1) - i1["P"]).abs(), (n1["H"] - s["H"] - i1["h2"] + P.GAMMA * i1["m"] + i1["spill"]).abs(), (sup + i1["uns"] - i1["curt"] - i1["b"] - i1["P"] - P.F_SB * P.M_PEM * i1["nsb"] - P.SP_COMP * (i1["h2"] - P.GAMMA * i1["m"]).clamp(min=0) - P.SP_MEOH * i1["m"]).abs(), i1["spill"].abs()])); s = n1
        print(nm); [print(f"   {k:12s} mean {torch.stack(v).mean():.6f} max {torch.stack(v).max():.5f}") for k, v in er.items()]; print("   balances, largest: module power, tank kg, power MW, hydrogen that did not fit or was missing kg", torch.stack(bal).amax((0, 2)).tolist(), "| wear at the end", s["w"].max().item())
