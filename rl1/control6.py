"""Batch 6 control: who chooses the load, who the electrolyser. usage: python -m rl1.control6 <E tag>"""
import sys
import torch
from . import params as P
from .store import Store
from .grid import Grid, Plants
from .heads import dispatch
from .hist import OUT, line
from .qpred import window
from .vnet import VNet, VActor
from .closed import make_actor
from .critic import Year, COUT
from .eval2 import run


class Mix(VActor):
    """load of `other`, electrolyser and warm modules by the one-hour minimisation of the value network; or (back) load of the network with the fixed layer"""
    def __init__(self, *x, other=None, back=False):
        super().__init__(*x); self.other, self.back = other, back

    @torch.no_grad()
    def __call__(self, roll, k):
        if self.back:
            st, r = self.st, roll.rows; t = roll.t(k); return dispatch(roll.sim, roll.s, super().__call__(roll, k)[:, 1], st.cf_wind[r, t], st.cf_pv[r, t])
        st, rows = self.st, roll.rows; t = roll.t(k); self.other.minload = getattr(self, "minload", None); a0 = self.other(roll, k)
        vt = P.C_SHORT * self.yr.Pshort(st.caps[rows], t, self.yr.req[rows] - (roll.acc["m_MeOH"] / 1000.0).float())
        return self.G.act(self.dmap[st.design[rows]], roll.s, st.cf_wind[rows, t], st.cf_pv[rows, t], self.net(window(st, rows, t), st.caps[rows]), vt, fix=a0[:, 1]).double()


def parts(nm, o, m):
    g = lambda k: o[k].double()[m].mean().item(); return [g("cost_usd_t"), g("cold_usd_t"), P.C_SHORT * g("short_t") / 8760, g("uns_usd_t"), g("run_usd_t")]


def main():
    dev = "cuda"; st = Store(dev); tag = sys.argv[1]
    prof = torch.load(P.ROOT / "out" / "eval_annual" / "_profile.pt"); pr = (prof["share"].to(dev), prof["rlo"], prof["rhi"])
    yr = Year.from_state(st, torch.load(COUT / "year_F0_tb72_600.pt", map_location=dev)); va = torch.nonzero(st.is_val).flatten()
    alld = torch.unique(st.design); first = torch.stack([torch.nonzero(st.design == x).flatten()[0] for x in alld]); caps = st.caps64[first]
    dmap = torch.full((int(alld.max()) + 1,), -1, device=dev); dmap[alld] = torch.arange(len(alld), device=dev)
    ck = torch.load(OUT / f"{tag}.pt", map_location=dev); G = Grid(Plants(caps), 48, joint=True); net = VNet(G, ck["model"]["cmu"], ck["model"]["csd"]).to(dev); net.load_state_dict(ck["model"]); net.eval()
    print(f"{tag}, update {ck['u']}; val, 93 runs"); x = (st, G, net, yr, dmap); R = {}
    pl = lambda: make_actor(st, "Pload_s0", "none", dev)[0]
    for nm, act in (("P-load", pl()), ("E", VActor(*x)), ("load of P-load, electrolyser of E", Mix(*x, other=pl())), ("load of E, fixed layer", Mix(*x, back=True))):
        R[nm] = o = run(st, act, va, *pr); un = o["unseen"]; print(f"{nm:36s} {line(o)} | seen {o['cost_usd_t'][~un].mean():.1f} unseen {o['cost_usd_t'][un].mean():.1f}", flush=True)
    torch.save(R, OUT / f"control_{tag}.pt")
    from .tables import EOUT
    from .eval2 import ann
    sh = torch.tensor(ann(torch.load(EOUT / "label.pt", weights_only=False, map_location="cpu"))[1] > 1.0); sy = st.source_year[va].cpu()
    print("parts in USD/t: total = cold starts + shortage + unserved + running (water, CO2, tie-break); negative = cheaper than P-load")
    for g, m in [("all", torch.ones_like(sh))] + [(str(y), sy == y) for y in (2021, 2022, 2023)] + [("LP short too", sh), ("LP not short", ~sh)]:
        b = parts("", R["P-load"], m); print(f" {g:13s} n {int(m.sum()):2d} P-load " + " ".join(f"{z:7.1f}" for z in b))
        for nm in list(R)[1:]:
            print(f"      {nm:36s} minus P-load: " + " ".join(f"{z - y:+7.1f}" for z, y in zip(parts("", R[nm], m), b)))


if __name__ == "__main__":
    main()
