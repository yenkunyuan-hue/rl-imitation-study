"""Two diagnoses of the design, no training. 1: long low-power spells of 2007 and 2008, E beside foresight. 2: spare production of the runs that reach the requirement."""
import torch
from . import fores as Fo, params as P
from .critic import Year, COUT
from .data import load
from .fair import virtual
from .fores import foresight, play, sweepq
from .grid import Grid, Plants
from .hist import HELD, OUT
from .store import Store
from .vnet import VNet, VActor, window

dev = "cuda"; pk = load(); st0 = Store(dev, pk); sy = pk["source_year"]; real = torch.nonzero(pk["is_real"] & ~pk["is_val"]).flatten().tolist(); first = [int(torch.nonzero(st0.design == x).flatten()[0]) for x in torch.unique(st0.design)]; seen = [r for r in first if int(pk["design_id"][r]) not in P.HELD_OUT]
ck = torch.load(OUT / "E_joint_snap.pt", map_location=dev)
def setup(kind):
    wr = [r for r in real if (int(sy[r]) in HELD) == (kind == "held") and int(sy[r]) not in (2014, 2015)]; v = virtual(pk, torch.tensor(wr), torch.tensor(seen if kind == "held" else seen[::3]))[0]; v["n_hours"] = v["n_hours"].clamp(max=8760); st = Store(dev, v)
    ds = torch.unique(st.design); caps = st.caps64[torch.stack([torch.nonzero(st.design == x).flatten()[0] for x in ds])]; dm = torch.full((int(ds.max()) + 1,), -1, device=dev); dm[ds] = torch.arange(len(ds), device=dev); return st, caps, dm
def s0of(st, x):
    l = lambda k: getattr(st, k)[x, st.n[x] - 1].double(); return dict(E=l("E_bess"), H=l("H_tank"), m=l("m_MeOH"), n_on=l("n_on"), n_sb=l("n_sb"), prod=torch.zeros(len(x), device=dev, dtype=torch.float64))
T = 8760
for kind, year in (("train", 2007), ("held", 2008)):
    st, caps, dm = setup(kind); pl = Plants(caps); G = Grid(pl, 48, joint=True); nine = torch.tensor([int(pk["design_id"][r]) for r in seen[::3]], device=dev); x = torch.nonzero((st.source_year == year) & torch.isin(st.design, nine)).flatten(); d = dm[st.design[x]]; W, S = st.cf_wind[x, :T], st.cf_pv[x, :T]
    net = VNet(G, ck["model"]["cmu"], ck["model"]["csd"]).to(dev); net.load_state_dict(ck["model"]); net.eval(); yr = Year.from_state(st, torch.load(COUT / "year_F0_tb72_600.pt", map_location=dev))
    def pick(t, s):
        tt = torch.full((len(x),), t, device=dev); vt = P.C_SHORT * yr.Pshort(st.caps[x], tt, yr.req[x] - s["prod"].float()); return G.act(d, s, W[:, t], S[:, t], net(window(st, x, tt), st.caps[x]), vt).double()
    Fo.REC = []; e = play(pl, d, W, S, s0of(st, x), pick); RE = torch.stack(Fo.REC, -1); Fo.REC = []
    f = foresight(G, pl, d, W, S, s0of(st, x)); RF = torch.stack(Fo.REC, -1); Fo.REC = None; RF = RF.view(4, len(x), 2, T)           # two candidates per run: take the one with the chosen production
    c = RF[1].sum(-1) / 1000; RF = torch.stack([RF[:, i, int((c[i] - f["made"][i].cpu()).abs().argmin())] for i in range(len(x))], 1)
    pw = (W * pl.caps[d, 0:1] + S * pl.caps[d, 1:2]).float().cpu(); mp = pw.mean(0); c24 = torch.nn.functional.avg_pool1d(mp[None, None], 25, 1, 12, count_include_pad=False)[0, 0]; low = (c24 < 5).int(); q = torch.nn.functional.pad(low, (1, 1)); a, b = torch.nonzero(q.diff() == 1).flatten(), torch.nonzero(q.diff() == -1).flatten(); L = b - a
    print(f"\n{year}: 9 plants, E settled {e['settled'].mean():.1f} foresight {f['settled'].mean():.1f} | spells with 25-h mean power below 5 MW (1 t/h needs about 10): {len(L)}, longer than 48 h {(L > 48).sum()}, longer than 96 h {(L > 96).sum()}, hours in them {int(L.sum())}")
    ue, uf = RE[2].mean(0), RF[2].mean(0); pe, pf = RE[1].mean(0) / 1000, RF[1].mean(0) / 1000; ins = low.bool()
    print(f"unserved MWh per plant: E {ue.sum():.1f}, foresight {uf.sum():.1f}; inside spells E {ue[ins].sum():.1f} foresight {uf[ins].sum():.1f}; in the spells > 96 h E {sum(ue[i:j].sum() for i, j in zip(a, b) if j - i > 96):.1f} | made t: E {pe.sum():.0f} foresight {pf.sum():.0f}")
    cg = (2000 * (ue - uf)); print("extra unserved cost of E by month, USD/t: " + " ".join(f"{cg[st.month[x[0], :T].cpu() == m].sum() / 8760:.1f}" for m in range(12)) + " | tonnes less than foresight by month: " + " ".join(f"{(pf - pe)[st.month[x[0], :T].cpu() == m].sum():.0f}" for m in range(12)))
    for k in L.argsort(descending=True)[:3].tolist() + [int((lambda z: z.argmax())(torch.stack([ue[i:j].sum() for i, j in zip(a, b)])))]:
        i, j = int(a[k]), int(b[k]); s_ = lambda R: f"tank at the start {(R[0][:, i - 1] / pl.caps[d, 4].cpu()).mean():.2f}, 72 h before {(R[0][:, max(i - 73, 0)] / pl.caps[d, 4].cpu()).mean():.2f}, end {(R[0][:, j - 1] / pl.caps[d, 4].cpu()).mean():.2f}, hours empty {(R[0][:, i:j] < 1).float().sum(1).mean():.0f}, load {R[1][:, i:j].mean():.0f} kg/h, unserved {R[2][:, i:j].sum(1).mean():.1f} MWh, cold starts {R[3][:, i:j].sum(1).mean():.0f}"
        print(f"  spell from hour {i} (day {i // 24 + 1}), {j - i} h, mean power {mp[i:j].mean():.1f} MW\n     E         {s_(RE)}\n     foresight {s_(RF)}")
print("\nruns whose requirement is within reach of foresight, by its spare production (made at 5000 USD/t, tank change included, over 8760 t)")
for kind in ("train", "held"):
    st, caps, dm = setup(kind); pl = Plants(caps); G = Grid(pl, 48, joint=True); D = torch.load(OUT / f"fores_{kind}_0of1.pt", weights_only=False); E = D["E"]; F = {k: torch.cat([z[k] for z in D["res"]]).double() for k in D["res"][0]}; m = torch.nonzero(F["q"] <= 4900).flatten(); mx = []
    G1 = Grid(pl, 48, prices=(0.0,), joint=True)
    for y in m.split(24):
        x = D["rows"][y].to(dev); d = dm[st.design[x]]; W, S = st.cf_wind[x, :T], st.cf_pv[x, :T]; s0 = s0of(st, x); q = torch.full((len(x), 1), 5000.0, device=dev); Vs, _, _ = sweepq(G, pl, d, W, S, s0["H"], q, True); o = play(pl, d, W, S, s0, lambda t, s: G1.act(d, s, W[:, t], S[:, t], Vs[t], q[:, 0]).double()); mx.append((o["made"] + o["dH"] / P.GAMMA / 1000).cpu()); del Vs; torch.cuda.empty_cache()
    sp = torch.cat(mx) / 8760 - 1; g = (E["settled"].cpu() - F["settled"])[m]; pt = lambda k: (E[k].cpu() - F[k])[m]; sh = E["made"].cpu()[m] < 8759
    for nm, c in (("0-2 %", sp <= 0.02), ("2-10 %", (sp > 0.02) & (sp <= 0.1)), ("above 10 %", sp > 0.1), ("all", sp > -9)):
        if c.any(): print(f"  {kind} {nm:10s}: {int(c.sum())} runs, gap {g[c].mean():.1f} (share of all {100 * g[c].sum() / g.sum():.0f} %), E short in {int((c & sh).sum())} of them, gap there {g[c & sh].mean():.1f}, else {g[c & ~sh].mean():.1f} | shortage {pt('short')[c].mean():+.1f} unserved {pt('uns')[c].mean():+.1f} cold {pt('coldc')[c].mean():+.1f} running {pt('run')[c].mean():+.1f}", flush=True)
