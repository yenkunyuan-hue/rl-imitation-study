"""Batch 20, calm module, the parts that do not depend on the final formulas (weather only, no plant play).
labels --fold k : for every start hour of every year (1981-2004, the fold's training years, its left-out years) and 45 plants (the 25 of the store, 20 drawn sizes):
   emp = largest tank level (part of the tank) that runs dry before the tank is full, plant at minimum load all the time -> P_empty(H) is the chance that emp >= H
   ful = smallest tank level that is full before it runs dry, plant at full load all the time                            -> P_full(H) is the chance that ful <= H
   With x the running sum of the hydrogen balance, m / M its running minimum / maximum: emp = max_t min(-m_t, cap - M_t), ful = min_t max(cap - M_t, -m_t). 90 days ahead at most; the end of the year runs on in the same year's January, as in the plays. No battery, no compressor limit, no ramp.
windows --fold k : calm windows of the five plants: need = deepest shortfall below a full tank at minimum load until it is full again, >= 10 % / 25 % of the tank; from 72 h before to 72 h after.
usage: P15=p15w2_b100 python -m rl1.calm labels --fold k | windows --fold k   -> out/calm/"""
import argparse, json, math, time
import torch
from . import params as P
from .grid import Plants
from .p15 import World
from .common import PL

O = P.ROOT / "out" / "calm"; HZ = 2160


def sizes(caps):
    """25 plants of the store + 20 drawn: a plant of the store times factors for wind, sun, electrolyser (.7 - 1.4), battery (.5 - 1.5), tank (.3 - 1.4)"""
    g = torch.Generator().manual_seed(20); n = 20; i = torch.randint(len(caps), (n,), generator=g); u = torch.rand(n, 5, generator=g).double(); lo, hi = torch.tensor([.7, .7, .7, .5, .3]).double(), torch.tensor([1.4, 1.4, 1.4, 1.5, 1.4]).double(); c = caps.cpu().double()[i] * torch.exp(lo.log() + u * (hi / lo).log()); c[:, 2] = c[:, 2].round().clamp(1, P.N_MAX); return torch.cat([caps.cpu().double(), c]).to(caps.device)


def balance(pl, d, w, s, load):
    """hydrogen kept per hour (kg) at the methanol load, all power left after the methanol plant into the electrolyser; w, s [T]"""
    c = pl.caps[d].to(w.device); sup = w.double() * c[0] + s.double() * c[1]; dd = torch.full_like(w, d, dtype=torch.long); need = P.GAMMA * load; bud = (sup - P.SP_MEOH * load).clamp(min=0); p = torch.minimum(bud, P.M_PEM * c[2])
    f = lambda p: pl.g(p, torch.minimum(c[2], torch.floor(p / P.P_MOD_MIN + 1e-3))) if G1 else pl.g(p[None], torch.minimum(c[2], torch.floor(p / P.P_MOD_MIN + 1e-3))[None])[0]
    for _ in range(3): p = torch.minimum((bud - P.SP_COMP * (f(p) - need).clamp(min=0)).clamp(min=0), P.M_PEM * c[2])
    return torch.where(p < P.P_MOD_MIN, torch.zeros_like(p), f(p)) - need


G1 = True


@torch.no_grad()
def nets(a, W, caps):
    pl = Plants(caps); r = W.row; w, s = W.st.cf_wind[r, :8760], W.st.cf_pv[r, :8760]; return torch.stack([torch.stack([balance(pl, d, w.flatten(), s.flatten(), load).view(len(r), 8760) for load in (P.M_MIN, P.M_MAX)]) for d in range(len(caps))])          # [plants, 2, years, 8760]


@torch.no_grad()
def labels(a):
    W = World(a.fold, courses=False); caps = sizes(W.G.pl.caps); tic = time.time(); X = nets(a, W, caps); E, F = [], []
    for d in range(len(caps)):
        for q, out in ((0, E), (1, F)):
            x = X[d, q].float() / caps[d, 4].float(); s = torch.zeros_like(x); m, M = s.clone(), s.clone(); thr = torch.zeros_like(x) if q == 0 else torch.full_like(x, 2.)
            for h in range(1, HZ + 1): s += x.roll(-h, 1); m = torch.minimum(m, s); M = torch.maximum(M, s); thr = torch.maximum(thr, torch.minimum(-m, 1 - M)) if q == 0 else torch.minimum(thr, torch.maximum(1 - M, -m))
            out.append(thr.half().cpu())
        if d % 10 == 0: print(f"fold {a.fold} plant {d}, {time.time() - tic:.0f} s", flush=True)
    E, F = torch.stack(E, 2), torch.stack(F, 2); O.mkdir(exist_ok=True); torch.save(dict(emp=E, ful=F, caps=caps.cpu(), years=W.years, train=len(W.train)), O / f"lab_{a.fold}.pt")
    for d in list(PL) + [25, 30, 35, 40]: e, f = E[:len(W.train), :, d].float(), F[:len(W.train), :, d].float(); top = e.amax(1); print(f"   plant {d:2d}, sizes {[round(v, 1) for v in caps[d].tolist()]}: chance that a tank of 5 10 25 50 % runs dry at minimum load, % of the hours {[round((e >= v).float().mean().item() * 100, 2) for v in (.05, .1, .25, .5)]}; largest need of a year, highest three {[round(v, 2) for v in top.sort(descending=True).values[:3].tolist()]}, years with need above 25 %: {int((top >= .25).sum())} of {len(top)} | full at full load from 25 50 75 90 %: {[round((f <= v).float().mean().item() * 100, 1) for v in (.25, .5, .75, .9)]}", flush=True)


@torch.no_grad()
def windows(a):
    W = World(a.fold, courses=False); caps = W.G.pl.caps[list(PL)]; X = nets(a, W, caps)[:, 0].double().cpu(); O.mkdir(exist_ok=True); L = []
    for i, p in enumerate(PL):
        c = caps[i, 4].item()
        for j, y in enumerate(W.years):
            x = X[i, j].tolist(); q = 0.; st = 0; top = 0.
            for h in range(8760):
                n = min(0., q + x[h])
                if q == 0. and n < 0: st, top = h, 0.
                top = min(top, n); 
                if n == 0. and q < 0 or (h == 8759 and n < 0):
                    if -top / c >= .1: L.append(dict(fold=a.fold, year=y, plant=p, need=round(-top / c, 4), start=st, end=h, a=max(0, st - 72), b=min(8760, h + 73), left_out=j >= len(W.train)))
                q = n
    json.dump(L, open(O / f"windows_{a.fold}.json", "w")); ex = [v for v in L if v["left_out"]]; from .p15 import HELD15; he = [v for v in L if v["year"] in HELD15[a.fold] and not v["left_out"]]
    for n, S, k in (("left-out years", ex, len(W.years) - len(W.train)), ("withheld years", he, 5)): print(f"fold {a.fold} {n}: " + "; ".join(f"plant {p}: {sum(v['plant'] == p for v in S)} windows, {sum(v['plant'] == p and v['need'] >= .25 for v in S)} above 25 %, {sum(v['b'] - v['a'] for v in S if v['plant'] == p) / (87.6 * k):.1f} % of the hours" for p in PL), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--fold", type=int, required=True); a = ap.parse_args(); dict(labels=labels, windows=windows)[a.cmd](a)
