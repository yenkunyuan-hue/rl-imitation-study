"""Loads the three value networks and prints what one more kg of hydrogen is worth by tank level, for plant 614 after 48 calm and 48 windy hours in January.
From the root of the repository:  cp -r rl_network/weights/out . && python -m rl_network.load_example"""
import torch
from rl1.grid import Grid, Plants
from rl1.qpred import window_of
from rl1.vnet import VNet

NETS = {"A (real years only)": "Et34all_u1500", "B (main version, + 480 generated years)": "Et34gall_u2500", "C (+ 1,200 generated years)": "Et34hall_u2000"}
dv = "cuda" if torch.cuda.is_available() else "cpu"
plant = torch.tensor([[29.5, 19.5, 10., 1.0, 8000.]], dtype=torch.float64, device=dv)          # wind MW, PV MW, modules, battery MWh, tank kg
G = Grid(Plants(plant), 48, joint=True); caps = plant.float().expand(2, -1)
wind = torch.tensor([[.03], [.60]], device=dv).expand(2, 48); sun = torch.zeros(2, 48, device=dv); hour, day = torch.full((2,), 12., device=dv), torch.full((2,), 15., device=dv)
with torch.no_grad():
    for name, f in NETS.items():
        ck = torch.load(f"out/batch6/{f}.pt", map_location=dv); net = VNet(G, ck["model"]["cmu"], ck["model"]["csd"]).to(dv).eval(); net.load_state_dict(ck["model"])
        C = net(window_of(wind, sun, hour, day), caps)[:, :, 2, 2, -1]                          # cost to come, USD: load 625 kg/h, half of the modules warm, 5,000 USD per missing tonne
        worth = -(C[:, 1:] - C[:, :-1]) / ((G.f[1:] - G.f[:-1]) * plant[0, 4]).float(); k = [int((G.f[:-1] <= q).sum()) - 1 for q in (.1, .5, .9)]
        print(f"{name}: {ck['u']} updates, {sum(p.numel() for p in net.parameters()):,} numbers"); [print(f"   after {w} hours, USD per kg at a tank 10 / 50 / 90 % full:", [round(worth[i, j].item(), 1) for j in k]) for i, w in enumerate(("calm", "windy"))]
print("LOAD OK")
