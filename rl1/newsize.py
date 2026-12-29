"""Does training on random sizes (G2) help on sizes that were never trained? 256 new plants (the search's candidates, seed 1) x left-out years 2008 / 2013 / 2019,
one pass, the SAME price table for every network (E snapshot's own years, the played year left out). usage: python -m rl1.newsize TAG TAG .. [--smoke]"""
import sys

import torch

from . import params as P
P.N_MAX = 16
from .store import Store, D0
from .grid import Grid, Plants
from .hist import OUT
from .vnet import VNet, new_plants
from .g2 import grid_run


def main():
    tags = [x for x in sys.argv[1:] if x[0] != "-"]; smoke = "--smoke" in sys.argv; dev = "cuda"; st = Store(dev); sy = st.source_year; first = torch.stack([torch.nonzero(st.design == x).flatten()[0] for x in torch.unique(st.design)])
    caps = torch.cat([st.caps64[first], new_plants(512, torch.Generator(device=dev).manual_seed(1), dev)]); G = Grid(Plants(caps), 48, joint=True); R = torch.load(OUT / "g2_E_joint_snap_E.pt"); assert (R["caps"] - caps.cpu()).abs().max() < 1e-9
    Y = R["years"].tolist(); yi = torch.tensor([Y.index(y) for y in (2008, 2013, 2019)], device=dev); real = torch.nonzero(st.is_real & ~st.is_val).flatten(); r = torch.stack([real[sy[real] == y][0] for y in (2008, 2013, 2019)]); p = torch.arange(31, 31 + (8 if smoke else 256), device=dev); res = {}
    for t in tags:
        ck = torch.load(OUT / f"{t}.pt", map_location=dev); net = VNet(G, ck["model"]["cmu"], ck["model"]["csd"]).to(dev); net.load_state_dict({k: v for k, v in ck["model"].items() if k in net.state_dict()}); net.eval(); print(t, "update", ck["u"], flush=True)
        res[t] = grid_run(st, G, net, p, r, R["own"]["F"][p.cpu()].to(dev), yi, T=720 if smoke else 8760)
    if smoke: return
    torch.save(dict(plants=p.cpu(), res={t: {k: v for k, v in o.items() if k != "F"} for t, o in res.items()}), OUT / f"newsize_{tags[-1]}.pt"); b = res[tags[0]]["settled"]; far = ((caps[p].cpu() / torch.tensor(D0, dtype=torch.float64)).log().abs().mean(1)).argsort()
    for t in tags:
        o = res[t]; x = o["settled"]; d = (x - b).mean(1); q = lambda k: o[k].mean().item(); print(f"{t}: settled {x.mean():.1f} by year {[round(v, 1) for v in x.mean(0).tolist()]} plain {q('plain'):.1f} shortage {q('short'):.1f} unserved {q('uns'):.1f} cold {q('cold'):.0f} | minus {tags[0]} {d.mean():+.2f} by year {[round(v, 1) for v in (x - b).mean(0).tolist()]}, cheaper on {(d < 0).double().mean():.0%} of plants; nearest / farthest third from design 0 {d[far[:85]].mean():+.2f} / {d[far[-85:]].mean():+.2f}")


if __name__ == "__main__":
    main()
