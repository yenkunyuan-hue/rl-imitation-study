"""Batch 22: whole withheld years of arms A and B, five plants, exactly as rl1/fuse.py score (aim 8800 t, N4's tonne table, rule B1), hands = arm J.
usage: P15=p15wh3_b100 python -m rl1.core.play --arm A|B|J --fold 2 [--name gameA] [--smoke]   -> out/DIR/held_J_{k}_r{name}.pt, hours_held_J_{k}_r{name}.pt"""
import argparse, time
import torch
from .. import fores, fuse as F, params as P
from ..common import KEYS, PL, Own, start as start_state
from ..grid import Grid
from ..hist import OUT
from ..common import FOLD
from ..p15 import EH, HELD15, NMIN, PO, STOP, World
from .game import ZS, feats, profile
from .lines import O


class Stance:
    """arm A: the stance z from the net, renewed at events only"""
    def __init__(self, W, y, d, off=False, bands=False):
        from .train import Lean as Net; self.W, self.y, self.d, self.c = W, y, d, W.cap[d]; self.nets = []; n = len(y); dv = W.dv; self.off = off; self.bands = torch.tensor(torch.load(O / f"gamenet_{PO.name}_{W.k}.pt")['bands'], device=dv) if bands else None
        if not off and not bands:
            for s in torch.load(O / f"gamenet_{PO.name}_{W.k}.pt", map_location=dv)["lean"]: q = Net().to(dv).eval(); q.load_state_dict(s); self.nets.append(q)
        self.z = torch.zeros(n, device=dv); self.m = torch.full((n,), -1., device=dv, dtype=torch.float64); self.age = torch.full((n,), 99, device=dv); self.thr = torch.zeros(n, device=dv); self.zr = torch.tensor(ZS, device=dv); self.log = []

    def __call__(self, t, s, vt):
        W, c, dv = self.W, self.c, self.W.dv
        if self.bands is not None: from .train import BANDS; self.z = self.bands[torch.bucketize((s["H"] / c[:, 4]).float().contiguous(), torch.tensor(BANDS, device=dv))]; self.log.append(torch.stack([self.z, torch.zeros_like(self.z)]).cpu()); return self.z          # control: no net, no events
        tt = torch.full((len(self.y),), t, device=dv); w, p, _ = F.chosen(W, self.y, tt, self.d, 256); need = ((NMIN - (w * c[:, :1, None] + p * c[:, 1:2, None])) / EH / c[:, 4:5, None]).cumsum(-1); lo = torch.cat([torch.zeros_like(need[..., :1]), need], -1).cummin(-1).values[..., 1:]; sev = (need - lo).amax(-1); r = (s["H"] / c[:, 4]).float(); m0 = self.m; a, b = (m0 - P.RAMP).clamp(min=P.M_MIN), (m0 + P.RAMP).clamp(max=P.M_MAX); sh = (sev > self.thr[:, None]).float().mean(1); e = (r < .003) | (r > .999) | ((s["m"] > a + 1) & (s["m"] < b - 1)) | (sh > 2 * 8 / 256) | (sh < 4 / 256) | (self.age >= 24)
        x = feats(W, self.y, tt, self.d, r, ((s["n_on"] + s["n_sb"]) / c[:, 2]).float(), s["m"].float(), vt, profile(w, p, c)); z = self.z if self.off else torch.stack([q(x) for q in self.nets]).mean(0); self.z = torch.where(e, z, self.z); self.thr = torch.where(e, sev.sort(1, descending=True).values[:, 7], self.thr); self.age = torch.where(e, torch.zeros_like(self.age), self.age) + 1; self.m = s["m"].clone(); self.log.append(torch.stack([self.z, e.float()]).cpu()); return self.z


@torch.no_grad()
def play(a):
    f = PO / f"{'exam' if a.exam else 'held'}_{'J'}_{a.fold}_r{a.name}.pt"; assert not (a.exam and f.exists()), 'the exam is played once'; W = World(a.fold, only=FOLD[a.fold] if a.exam else HELD15[a.fold]); W.nets(); st, dv, k = W.st, W.dv, a.fold; te = len(W.train) + torch.arange(len(W.years) - len(W.train), device=dv) if a.exam else F.pools(W)[1]; te = torch.tensor([i for i in te.tolist() if W.years[i] in (FOLD if a.exam else HELD15)[k]], device=dv); te = te[[int(v) for v in a.sub.split(",")]] if a.sub else te; n = len(te); Yn = [W.years[i] for i in te.tolist()]; o_ = torch.load(OUT / f"twotables_c{k}N4_u{STOP[k]}.pt", map_location=dv); d = torch.tensor(PL, device=dv).repeat_interleave(n); y = te.repeat(5); r = W.row[y]; own = Own(o_["now"], o_["years"], torch.arange(5, device=dv).repeat_interleave(n), st.source_year[r]); T = 240 if a.smoke else 8760; tic = time.time(); Grid.LOW = True; calm = None
    if a.arm == "B": from .fate import Fate; calm = Fate(W)
    me = F.Roll(W, torch.load(F.FAM / f"fuse_{k}.pt")["r"], nc=a.nc, calm=calm); calm is None or setattr(calm, "me", me); me.hours = a.hours; S = Stance(W, y, d, a.off, a.bands) if a.arm == "A" else None; part = a.part
    def pick(t, s):
        if t % 730 == 729 or t == 47: print(f"   {a.arm} {a.name} {PO.name} fold {k} hour {t}, {time.time() - tic:.0f} s" + (f", stance mean {torch.stack([l[0] for l in S.log]).mean():+.2f} spread {torch.stack([l[0] for l in S.log]).std():.2f}, events {torch.stack([l[1] for l in S.log]).mean():.2f} an hour" if S else ""), flush=True)
        vt = P.C_SHORT * own(t // 24, (8800 - s["prod"]).float()); tt = torch.full((len(r),), t, device=dv)
        if S: me.pay = S(t, s, vt).repeat_interleave(17).view(-1, 1, 1, 1)
        J = me.renew(y, tt, d, vt, part=part)[0]; return W.G.act(d, s, st.cf_wind[r, t], st.cf_pv[r, t], J[..., None], vt).double()
    fores.FULLREC, fores.REC = True, []; o = {z: v.cpu() for z, v in fores.play(W.G.pl, d, st.cf_wind[r, :T], st.cf_pv[r, :T], start_state(W.G.pl.caps[d]), pick).items() if z in KEYS}
    if a.exam:
        assert not set(Yn) & set(W.train), 'exam years in training'
        if a.smoke: print('exam path works', Yn, tuple(r.shape), f.name); return
    if not a.smoke: torch.save(dict(res=o, years=Yn, log=torch.stack(S.log) if S else None, arm="J", low=True, nc=a.nc, lam=1.0, r=me.r, pay=0.0, ref=None, by=a.arm, hours=a.hours), f); torch.save(dict(x=torch.stack(fores.REC, 2), what=("tank kg", "methanol kg", "unserved kWh", "cold starts", "battery kWh", "load", "warm modules"), years=Yn, plants=PL), PO / f"hours_{f.name}")
    else: torch.save(torch.stack(fores.REC, 2), O / f"smoke_{a.name}_{k}.pt")
    print(f"{PO.name} fold {k} {"exam" if a.exam else "held"} {Yn} arm {a.arm} {a.name}: settled {o['settled'].mean():.2f}, by plant {[round(v, 1) for v in o['settled'].view(5, n).mean(1).tolist()]}, shortage {o['short'].mean():.2f} unserved {o['uns'].mean():.2f} cold {o['coldc'].mean():.2f} | {time.time() - tic:.0f} s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--arm", required=True); ap.add_argument("--fold", type=int, default=2); ap.add_argument("--name", default=""); ap.add_argument("--part", type=int, default=25); ap.add_argument("--off", action="store_true"); ap.add_argument("--bands", action="store_true"); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--exam", action="store_true", help="left-out years of the fold, once"); ap.add_argument("--nc", type=int, default=17); ap.add_argument("--sub", default="", help="0,1,2: only these withheld years"); ap.add_argument("--hours", type=int, default=24, help="length of the courses before E closes them (arm J: 48 = control of arm B)"); a = ap.parse_args(); a.name = a.name or dict(A="gameA", B="fateB", J="J")[a.arm]; play(a)
