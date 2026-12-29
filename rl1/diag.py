"""Batch 11, free checks: where E loses. E alone and S0 (true next 24 h, policy inside) replayed on the real left-out plant-years with an energy account of every hour.
usage: python -m rl1.diag --fold 1 --ck c1E_u3500 -> out/batch6/diag_{ck}.pt and a table"""
import argparse

import torch

from . import params as P
from . import s1
from .common import FOLD, KEYS, Own, PL, Plants_caps, series, start, table
from .fores import play
from .grid import Grid, Plants
from .hist import OUT
from .qpred import window_of
from .sim import Sim
from .store import Store

A = {}


def account(old):
    def step(self, s, a, w, p, **k):
        ns, i = old(self, s, a, w, p, **k); H = s["H"] / self.Ch; e = (s["E"] / self.Cb - P.SOC_MIN) / (P.SOC_MAX - P.SOC_MIN); u = i["P_uns"]; h = (u > 1e-3).double(); low = lambda x, v: (x < v).double(); sb = P.F_SB * P.M_PEM * i["n_sb"]
        v = dict(supply=i["supply"], unserved=u, unserved_tank_empty=u * low(H, 0.02), unserved_tank_below_10=u * low(H, 0.10), unserved_load_at_minimum=u * low(i["m_MeOH"], P.M_MIN + 1), hours_unserved=h, hours_unserved_tank_empty=h * low(H, 0.02), spilled=i["P_curt"], spilled_tank_full=i["P_curt"] * (H > 0.98).double(), keepwarm=sb, electrolyser=i["P_PEM"], compressor=i["P_comp"], methanol_power=P.SP_MEOH * i["m_MeOH"], battery_loss=s["E"] - ns["E"] - i["P_dis"] + i["P_ch"], hydrogen=i["m_H2"], methanol=i["m_MeOH"] / 1000, starts=i["n_up"], keepwarm_with_unserved=sb * h, battery_left_at_starts=e.clamp(0, 1) * i["n_up"])
        for q, x in v.items(): A[q] = A.get(q, 0) + x.double()
        return ns, i
    return step


@torch.no_grad()
def main():
    from .vnet import VNet
    ap = argparse.ArgumentParser(); ap.add_argument("--fold", type=int, required=True); ap.add_argument("--ck", required=True); a = ap.parse_args(); Sim.step = account(Sim.step); st = Store("cuda"); dv = st.dev; k = a.fold; G = Grid(Plants(Plants_caps(st)), 48, joint=True); ck = torch.load(OUT / f"{a.ck}.pt", map_location=dv); net = VNet(G, ck["model"]["cmu"], ck["model"]["csd"], False, 0).to(dv); net.load_state_dict(ck["model"]); net.eval()
    ys = [int(y) for y in ck["years"].split(",")]; assert not set(ys) & set(FOLD[k]); T = 8760; tr = torch.cat([series(st, y)[:11] for y in ys]); te = torch.cat([series(st, y)[:1] for y in FOLD[k]]); pt = torch.tensor(PL, device=dv); val = lambda r, d, t: net(window_of(*st.wx(r, torch.full_like(r, t), torch.arange(-47, 1, device=dv)), st.hod[r, t], st.doy[r, t]), G.pl.caps.float()[d]); F = table(st, G, val, pt, tr, a.ck, T)
    d = pt.repeat_interleave(len(te)); r = te.repeat(len(pt)); pos = torch.arange(len(pt), device=dv).repeat_interleave(len(te)); own = Own(F, st.source_year[tr], pos, st.source_year[r]); res = {}; W, S = st.cf_wind[r, :T], st.cf_pv[r, :T]
    A.clear(); o = play(G.pl, d, W, S, start(G.pl.caps[d]), lambda t, s: G.act(d, s, W[:, t], S[:, t], val(r, d, t), P.C_SHORT * own(t // 24, (T - s["prod"]).float())).double()); res["E"] = {**{q: v.cpu() for q, v in A.items()}, **{q: o[q].cpu() for q in KEYS}}
    A.clear(); o = s1.decide(st, G, net, d, r, own, T, None, None, 24); res["true 24 h"] = {**{q: v.cpu() for q, v in A.items()}, **{q: o[q].cpu() for q in KEYS}}; torch.save(dict(res=res, plant=d.cpu(), year=st.source_year[r].cpu()), OUT / f"diag_{a.ck}.pt")
    D = d.cpu(); print(f"fold {k}, {len(d)} real plant-years, sums per year; E | true 24 h | difference, by plant {PL} and mean")
    for q in res["E"]: x, y = [v[q] for v in res.values()]; f = lambda v: " ".join(f"{v[D == p].mean():9.1f}" for p in PL) + f" | {v.mean():9.1f}"; print(f"{q:26s} {f(x)}   ||  {f(y)}   ||  {f(y - x)}")


if __name__ == "__main__":
    main()
