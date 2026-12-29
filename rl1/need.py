"""Batch 12, A: "need and room". For a plant of any size and the next 24, 48, 72 h, as a share of its tank:
need = largest hydrogen drawdown if the load stays at 250 kg/h from now on; room = largest build-up at 1250 kg/h (not cut at the tank size). Battery left out, compressor and module curve of the simulator, all modules available.
Quantiles .5 .8 .9 .95. Encoder of the two-level module (start: its step that was best for day 2), new head on its features + sun of the last 72 h + the five plant sizes, trained on.
Weather 1984-2000 (no sun before 1984; the design says 1981), sizes drawn as in training, choice and one factor per number on 2001-2004, 2005-2020 only reported. Other cells: their own wind with the sun of Kasso.
usage: python -m rl1.need train [--steps 4000] | report | file"""
import argparse
import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn

from . import params as P
from .outlook import CHECK, OUT, SIDE, TEST, T0, Data, hour
from .outlook2 import Cells
from .outlook3 import NQ, NT, Net2, future, maps
from .sim import Sim
from .store import D0

HZ = (24, 48, 72); TAU = (0.5, 0.8, 0.9, 0.95); NO = len(HZ) * 2 * len(TAU); GRID = 0.05; NG = 1501; FIT = (hour("1984-01-08"), hour("2000-12-27"))


def sun(D):
    """sun of Kasso on the hours of the maps; 2005-2020 from our own series; missing hours (2014, 2015) nan -> second return: filled with the value 365 days earlier, for the past only"""
    from .common import ALL, series
    from .store import Store
    z = np.load(P.ROOT.parent / "maps" / "sun.npz")["cf"][:D.N]; x = torch.full((D.N,), float("nan"), device=D.dev); x[:len(z)] = torch.from_numpy(z).to(D.dev); st = Store(D.dev)
    for y in ALL: r = series(st, y)[0]; h = int((np.datetime64(f"{y}-01-01T00") - T0) / np.timedelta64(1, "h")); n = min(int(st.n[r]), D.N - h); q = torch.arange(200, 8000, 97, device=D.dev); assert (D.cf[h + q].float() - st.cf_wind[r, q]).abs().max() < 0.02; x[h:h + n] = st.cf_pv[r, :n].float()
    f = x.clone()
    for _ in range(3): i = torch.nonzero(torch.isnan(f)).flatten(); i = i[i >= 8760]; f[i] = f[i - 8760]
    return x, f, st


class Tank:
    """hydrogen into the tank per hour against plant power, for minimum and full load [2, plants, NG]"""
    def __init__(self, caps):
        self.caps = caps = caps.double(); n = len(caps); s = torch.arange(NG, device=caps.device, dtype=torch.float64) * GRID; assert (caps[:, 0] + caps[:, 1]).max() < s[-1]; o = []
        for m in (P.M_MIN, P.M_MAX):
            r = []
            for c in caps.split(256): k = c.repeat_interleave(NG, 0); M = Sim(k); A = k[:, 2]; b = (s.repeat(len(c)) - P.SP_MEOH * m).clamp(min=0); gm = torch.full_like(b, P.GAMMA * m); p = M._maxP_phi_le(b, P.M_PEM * A, gm, M._cand(A, None)); r.append((M.g(p, M.n_of(p, A)) - gm).view(-1, NG).float())
            o.append(torch.cat(r))
        self.t = torch.stack(o); self.c = caps.float(); self.z = (caps / torch.tensor(D0, device=caps.device, dtype=torch.float64)).log().float() * 2

    def __call__(self, d, w, s):
        """d plant [B], w, s cf [B,...,72] -> [B,...,3 horizons,2]"""
        sh = (len(d),) + (1,) * (w.dim() - 1); u = (w * self.c[d, 0].view(sh) + s * self.c[d, 1].view(sh)) / GRID; i = u.long().clamp(max=NG - 2); v = u - i; o = []
        for k, sg in ((0, -1), (1, 1)): t = self.t[k][d]; f = i.flatten(1); a, b = t.gather(1, f).view_as(u), t.gather(1, f + 1).view_as(u); c = (sg * (a + (b - a) * v)).cumsum(-1); o.append(torch.stack([c[..., :h].amax(-1) for h in HZ], -1).clamp(min=0) / self.c[d, 4].view(sh[:-1] + (1,)))
        return torch.stack(o, -1)


class Need(Net2):
    def __init__(self, D):
        super().__init__(D, NT + 2 * NQ); k = self.k; self.trunk = nn.Sequential(nn.LayerNorm(k + 27), nn.Dropout(0.3), nn.Linear(k + 27, 512), nn.GELU(), nn.Dropout(0.3)); self.out = nn.Sequential(nn.Linear(512 + 5, 384), nn.GELU(), nn.Linear(384, NO)); del self.head

    def forward(self, m, cal, ij, b, w, s, z):
        """z [Q,L,5] plant sizes -> [Q,L,3,2,4]"""
        f, sd = self.feat(m, cal, ij, b, w); h = self.trunk(torch.cat([f, s], 1)); o = self.out(torch.cat([h[:, None].expand(-1, z.shape[1], -1), z], 2)).float().view(len(z), z.shape[1], 3, 2, len(TAU)); return torch.cat([o[..., :1], o[..., :1] + nn.functional.softplus(o[..., 1:]).cumsum(-1)], -1), sd


def pin(q, y): t = torch.tensor(TAU, device=q.device); e = y[..., None] - q; return torch.maximum(t * e, (t - 1) * e)


class Set:
    def __init__(self):
        from .common import PL, Plants_caps
        from .vnet import new_plants
        self.D = D = Data(); self.S = Cells(D); self.x, self.f, self.st = sun(D); g = torch.Generator(device=D.dev).manual_seed(0); self.K = Tank(new_plants(4096, g, D.dev)); self.V = Tank(new_plants(24, g, D.dev)); self.A = Tank(Plants_caps(self.st)); self.five = torch.tensor(PL, device=D.dev); t = torch.arange(*FIT, 7, device=D.dev); y = self.truth(self.K, t, torch.zeros_like(t), torch.randint(4096, (len(t),), generator=g, device=D.dev)[:, None]); self.sd = y.std((0, 1)).clamp(min=1e-3)

    def ssun(self, t): return self.x[(t[:, None] + torch.arange(1, 73, device=t.device)[None]).clamp(max=self.D.N - 1)]

    def truth(self, K, t, k, d):
        """d [B,L] -> [B,L,3,2]"""
        w, s = future(self.S, t, k, 72), self.ssun(t); L = d.shape[1]; f = lambda v: v[:, None].expand(-1, L, -1).flatten(0, 1); return K(d.flatten(), f(w), f(s)).view(len(t), L, 3, 2)

    def inputs(self, t, k, b, T):
        o = torch.arange(-23, 1, device=t.device)[None]; h = self.f[T[:, None] + o]; dd = torch.stack([self.f[T[:, None] + o - 24 * j].mean(1) for j in range(3)], 1); return maps(self.D, t), self.D.cal[t], self.S.ij[k], b, self.S.past(T, k), torch.cat([h * 3 - 0.3, dd * 5 - 0.5], 1)


@torch.no_grad()
def predict(Q, net, K, t, d=None):
    """all plants of K (or those in d) for Kasso -> [N,plants,3,2,4], in shares of the tank"""
    z = (K.z if d is None else K.z[d])[None]; o = []
    for x in t.split(1024):
        k = torch.zeros_like(x); m, c, ij, b, w, s = Q.inputs(x, k, torch.arange(len(x), device=x.device), x)
        with torch.autocast("cuda", dtype=torch.bfloat16): p, _ = net(m, c, ij, b, w, s, z.expand(len(x), -1, -1))
        o.append(p * Q.sd[..., None])
    return torch.cat(o)


def loop(a, seed, Q):
    dev = "cuda"; D, S = Q.D, Q.S; torch.manual_seed(seed); net = Need(D).to(dev); o = torch.load(OUT / f"Two_s{seed}.pt", map_location=dev); w0 = o["nets"][int(o["which"][25])]; miss = net.load_state_dict({k: v for k, v in w0.items() if not k.startswith("head")}, strict=False); assert not miss.unexpected_keys and all(k.startswith(("trunk", "out")) for k in miss.missing_keys), miss
    new = list(net.trunk.parameters()) + list(net.out.parameters()); ids = {id(p) for p in new}; opt = torch.optim.AdamW([dict(params=[p for p in net.parameters() if id(p) not in ids], base=1.5e-4), dict(params=new, base=1e-3)], lr=1e-3, weight_decay=0.05); ema = copy.deepcopy(net).requires_grad_(False).eval(); g = torch.Generator(device=dev).manual_seed(seed); B, C, L = 256, 6, 4; b = torch.arange(B, device=dev).repeat(C + 1); t0 = torch.zeros(B, dtype=torch.long, device=dev); wt = torch.cat([torch.full((B,), 0.5 / B, device=dev), torch.full((B * C,), 0.5 / (B * C), device=dev)]); tc = torch.arange(*CHECK, 11, device=dev); al = torch.arange(24, device=dev)[None].expand(len(tc), -1); yc = Q.truth(Q.V, tc, torch.zeros_like(tc), al); best = torch.full((3, 2), 1e9, device=dev); wh = torch.zeros(3, 2, dtype=torch.long); keep = {}; tic = time.time()
    for s in range(1, a.steps + 1):
        for q in opt.param_groups: q["lr"] = q["base"] * min(1, s / 200) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * s / a.steps)))
        t = torch.randint(*FIT, (B,), generator=g, device=dev); k = torch.cat([t0, torch.randint(1, S.n, (B * C,), generator=g, device=dev)]); T = t[b]; d = torch.randint(4096, (len(T), L), generator=g, device=dev); y = Q.truth(Q.K, T, k, d) / Q.sd; m, c, ij, _, w, h = Q.inputs(t, k, b, T)
        with torch.autocast("cuda", dtype=torch.bfloat16): p, sd = net(m + 0.05 * torch.randn_like(m), c, ij, b, w, h, Q.K.z[d])
        l = (pin(p, y).mean((1, 2, 3, 4)) * wt).sum() * 4 + 0.2 * ((sd.float() - torch.cat([D.maps(t + v) for v in SIDE], 1)) ** 2).mean(); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        with torch.no_grad():
            for p_, r_ in zip(ema.parameters(), net.parameters()): p_.lerp_(r_, 1 - min(0.998, s / (s + 10)))
        if s % 250 == 0:
            e = pin(predict(Q, ema, Q.V, tc).clamp(min=0), yc).mean((0, 1, 4)) / Q.sd; u = e < best; best = torch.where(u, e, best); wh[u.cpu()] = s
            if u.any(): keep[s] = copy.deepcopy(ema.state_dict())
            keep = {k_: v for k_, v in keep.items() if (wh == k_).any()}; torch.save(dict(nets=keep, which=wh, step=s), OUT / f"need_s{seed}.pt"); print(f"seed {seed}: {s} loss {l.item():.4f} | 2001-2004 quantile loss, need / room for 24 48 72 h: {' '.join(f'{v:.4f}' for v in e[:, 0].tolist())} / {' '.join(f'{v:.4f}' for v in e[:, 1].tolist())} | {time.time() - tic:.0f} s", flush=True)
        del m, w, h, p, sd, y, l; yield s
    print(f"seed {seed} done, best steps {wh.tolist()}, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)


class Module:
    """best step per horizon and target, seeds averaged, one factor per number (quantile loss on 2001-2004, sizes drawn). -> [N,plants,3,2,4]"""
    def __init__(self, Q, seeds=(0, 1, 2)):
        self.Q = Q; dev = Q.D.dev; self.L = []; self.ns = len(seeds); self.f = torch.ones(3, 2, len(TAU), device=dev)
        for s in seeds:
            o = torch.load(OUT / f"need_s{s}.pt", map_location=dev)
            for k, w in o["nets"].items(): n = Need(Q.D).to(dev).eval(); n.load_state_dict(w); self.L.append((n, (o["which"] == k).to(dev).float()[..., None]))
        t = torch.arange(*CHECK, 11, device=dev); y = Q.truth(Q.V, t, torch.zeros_like(t), torch.arange(24, device=dev)[None].expand(len(t), -1)); p = self(Q.V, t); c = torch.linspace(0.6, 1.6, 101, device=dev); self.f = c[torch.stack([pin(p * v, y).mean((0, 1)) for v in c]).argmin(0)]

    def __call__(self, K, t, d=None): return (sum(predict(self.Q, n, K, t, d) * w for n, w in self.L) / self.ns).clamp(min=0) * self.f


@torch.no_grad()
def report(a):
    from .common import FOLD
    Q = Set(); D = Q.D; dv = D.dev; M = Module(Q); K = Q.A; five = Q.five; print("factors", M.f.flatten().round(decimals=2).tolist()); need = P.SP_MEOH * P.M_MIN + 0.052 * P.GAMMA * P.M_MIN; w = lambda t: future(Q.S, t, torch.zeros_like(t), 72); g3 = lambda v: " ".join(f"{x:6.3f}" for x in v.tolist())
    tr = torch.arange(*FIT, 1, device=dv); doy = ((T0 + tr.cpu().numpy().astype("timedelta64[h]")).astype("datetime64[D]")); doy = torch.tensor((doy - doy.astype("datetime64[Y]").astype("datetime64[D]")).astype(int), device=dv); hr = tr % 24; yt = torch.cat([Q.truth(K, x, torch.zeros_like(x), five[None].expand(len(x), -1)) for x in tr.split(4096)]); SQ = torch.zeros(12, 8, 5, 3, 2, len(TAU), device=dv); mo = (doy / 30.5).long().clamp(max=11); tau = torch.tensor(TAU, device=dv)
    for i in range(12):
        dm = (mo - i).abs(); near = torch.minimum(dm, 12 - dm) == 0
        for j in range(8): SQ[i, j] = torch.quantile(yt[near & (hr // 3 == j)][:, :].float(), tau, dim=0).permute(1, 2, 3, 0)
    C = {}; ts = []
    for k in FOLD:
        f = OUT / f"courses_GMcw_{k}.pt"
        if not f.exists(): continue
        Z = torch.load(f)
        for y in FOLD[k]:
            h = int((np.datetime64(f"{y}-01-01T00") - T0) / np.timedelta64(1, "h")); T = torch.arange(0, 8760 - 75, 3, device=dv); o = []
            for i in T.split(64): W, X = [Z[y][q][(i // 3).cpu()].to(dv).float() / 255 for q in (0, 1)]; n = len(i); r = K(five.repeat(n), W.repeat_interleave(5, 0), X.repeat_interleave(5, 0)).view(n, 5, -1, 3, 2); o.append(torch.quantile(r, tau, dim=2).permute(1, 2, 3, 4, 0))
            ts.append(h + T); C[y] = torch.cat(o)
    t = torch.cat(ts); G = torch.cat(list(C.values())); ok = (t + 73 < D.N) & ~torch.isnan(Q.ssun(t)).any(1); t, G = t[ok], G[ok]; y = Q.truth(K, t, torch.zeros_like(t), five[None].expand(len(t), -1)); p = torch.cat([M(K, x, five) for x in t.split(4096)]); dd = (T0 + t.cpu().numpy().astype("timedelta64[h]")).astype("datetime64[D]"); do = torch.tensor((dd - dd.astype("datetime64[Y]").astype("datetime64[D]")).astype(int), device=dv); s = SQ[(do / 30.5).long().clamp(max=11), t % 24 // 3]; yr = D.year[t]
    print(f"left-out years {sorted(C)}, {len(t)} hours x 5 plants; share of the seasonal quantile loss removed, quantiles {TAU}")
    for q, nm in enumerate(("need", "room")):
        for i, h in enumerate(HZ):
            L = {n: pin(v[:, :, i, q], y[:, :, i, q]) for n, v in (("season", s), ("head", p), ("GMcw", G))}; a_, b_ = [1 - L[n].mean((0, 1)) / L["season"].mean((0, 1)) for n in ("head", "GMcw")]; cv = lambda v: (y[:, :, i, q, None] <= v[:, :, i, q] + 1e-6).float().mean((0, 1)); by = torch.stack([(L["head"][yr == v].mean() - L["GMcw"][yr == v].mean()) / L["season"].mean() for v in torch.unique(yr)]); print(f"  {nm} {h} h: head {g3(a_)} | GMcw {g3(b_)} | head minus GMcw in seasonal losses {by.mean():+.3f} +- {by.std() / len(by) ** 0.5:.3f} | truth below: head {g3(cv(p))}, GMcw {g3(cv(G))}")
            hi = [v[:, :, i, q, 1] >= v[:, :, i, q, 1].quantile(0.9) for v in (p, G)]; print("      where the .8 quantile is in its highest tenth, truth below: " + ", ".join(f"{n} {g3((y[:, :, i, q, None] <= v[:, :, i, q])[z].float().mean(0))}" for n, v, z in (("head", p, hi[0]), ("GMcw", G, hi[1]))))
    e = torch.stack([(w(t)[:, 24:] * K.c[d, 0] + Q.ssun(t)[:, 24:] * K.c[d, 1]).mean(1) < need for d in five.tolist()], 1); print(f"calm = plant power of hours 25-72 ahead on average below the need at minimum load ({need:.2f} MW): {e.float().mean():.3f} of the hours, separate calms by plant {[int((torch.diff(t[e[:, j]]) > 24).sum()) + 1 for j in range(5)]}; alarm = largest values of (need 72 h minus need 24 h), as many as real calms, then twice as many")
    for n, v in (("season", s), ("head", p), ("GMcw", G)):
        for qi in (1, 2):
            z = v[:, :, 2, 0, qi] - v[:, :, 0, 0, qi]; z = z + 1e-3 * v[:, :, 2, 0, qi]; r = []
            for f in (1, 2):
                a_ = torch.stack([z[:, j] >= z[:, j].quantile(1 - f * e[:, j].float().mean()) for j in range(5)], 1); r.append(f"alarms x{f}: hits {(a_ & e).sum() / e.sum():.2f}, false among alarms {1 - (a_ & e).sum() / a_.sum():.2f}")
            print(f"   {n:7s} quantile {TAU[qi]}: " + "; ".join(r))
    from .whyE import calms
    B = torch.zeros(len(t), 5, dtype=torch.bool, device=dv); nc = 0; pos = torch.full((D.N,), -1, device=dv); pos[t] = torch.arange(len(t), device=dv)
    for v in sorted(C):
        h = int((np.datetime64(f"{v}-01-01T00") - T0) / np.timedelta64(1, "h")); q = torch.arange(h, min(h + 8760, D.N), device=dv)
        for j, d in enumerate(five.tolist()):
            for a0, lo, dp in calms(D.cf[q].float() * K.c[d, 0] + Q.f[q] * K.c[d, 1]): nc += 1; i = pos[(h + torch.arange(a0 - 24, a0 + 1, device=dv)).clamp(min=0)]; B[i[i >= 0], j] = True
    print(f"the 24 hours before the {nc} calms of 48 h or more (start = highest cumulated surplus over the need at minimum load), {int(B.sum())} hours; need as share of the tank")
    for i, h in enumerate(HZ):
        z = y[:, :, i, 0][B]; print(f"  {h} h: truth mean {z.mean():.3f}, its .9 / .95 quantile {z.quantile(0.9):.3f} / {z.quantile(0.95):.3f} | " + " | ".join(f"{n}: mean of the .9 / .95 number {v[:, :, i, 0, 2][B].mean():.3f} / {v[:, :, i, 0, 3][B].mean():.3f}, truth below {(z <= v[:, :, i, 0, 2][B]).float().mean():.2f} / {(z <= v[:, :, i, 0, 3][B]).float().mean():.2f}, slope of the truth on the .9 number {torch.cov(torch.stack([v[:, :, i, 0, 2][B], z]))[0, 1] / v[:, :, i, 0, 2][B].var():.2f}" for n, v in (("season", s), ("head", p), ("GMcw", G))))
    torch.save(dict(t=t.cpu(), y=y.cpu(), head=p.cpu(), GMcw=G.cpu(), season=s.cpu()), OUT / "need_report.pt")


@torch.no_grad()
def files(a):
    """need_table.pt: year -> [T, all designs, 24] for N7; need_room_14years.npz: 5 plants, for the rolling LP"""
    from .common import ALL, PL
    Q = Set(); D = Q.D; M = Module(Q); o = {}; hrs = []
    for y in ALL: h, e = [int((np.datetime64(f"{v}-01-01T00") - T0) / np.timedelta64(1, "h")) for v in (y, y + 1)]; t = torch.arange(h, e, device=D.dev).clamp(max=D.N - 1); o[y] = torch.cat([M(Q.A, x) for x in t.split(4096)]).half().cpu(); hrs.append(e - h); print(y, tuple(o[y].shape), flush=True)
    torch.save({y: v.flatten(2) for y, v in o.items()}, OUT / "need_table.pt"); T = max(hrs); z = np.full((14, T, 5, 3, 2, 4), 65535, np.uint16)
    for i, y in enumerate(ALL): z[i, :hrs[i]] = (o[y][:, list(PL)].float() * 10000).round().clamp(0, 65534).numpy().astype(np.uint16)
    np.savez_compressed(OUT / "need_room_14years.npz", x=z, scale=10000, axes=np.array(["year", "hour of issue (known up to and including it)", "plant", "horizon", "need, room", "quantile"]), years=np.array(ALL), hours=np.array(hrs), plants=np.array(PL), horizons=np.array(HZ), quantiles=np.array(TAU), tank_kg=Q.A.c[list(PL), 4].cpu().numpy()); print("written", (OUT / "need_room_14years.npz").stat().st_size)


@torch.no_grad()
def mix(a):
    """the 24 numbers used from here on: half head A, half the same numbers read from the fixed courses GMcf (all 256; renewed every 3 h, in between without the hours that have passed). need_table.pt (head alone) is kept as need_table_head.pt"""
    import shutil
    from .common import ALL, FOLD, PL, Plants_caps
    from .store import Store
    st = Store("cuda"); dv = st.dev; K = Tank(Plants_caps(st)); nd = len(K.c); h = OUT / "need_table_head.pt"; h.exists() or shutil.copy(OUT / "need_table.pt", h); A = torch.load(h); o = {}; tau = torch.tensor(TAU, device=dv)
    for k in FOLD:
        Z = torch.load(OUT / f"courses_GMcf_{k}.pt")
        for y in FOLD[k]:
            H = A[y].clone().float(); W, X = Z[y]; C = torch.full((len(W) * 3, nd, NO), float("nan"))
            for i in torch.arange(len(W)).split(16):
                w, x = [v[i].to(dv).float() / 255 for v in (W, X)]; n = len(i)
                for j in range(3):
                    for d in torch.arange(nd, device=dv).split(8): u = K(d.repeat(n), w[..., j:].repeat_interleave(len(d), 0), x[..., j:].repeat_interleave(len(d), 0)); C[(i * 3 + j)[:, None], d.cpu()[None]] = torch.quantile(u, tau, dim=1).permute(1, 2, 3, 0).reshape(n, len(d), NO).cpu()
            m = min(len(C), len(H)); H[:m] = (H[:m] + C[:m]) / 2; o[y] = H.half(); assert torch.isfinite(H).all(); print(y, tuple(H.shape), "mean need 48 h at .9:", round(H[:, 0, 10].mean().item(), 4), "courses", round(C[:m, 0, 10].mean().item(), 4), "head", round(A[y][:, 0, 10].float().mean().item(), 4), flush=True)
    torch.save(o, OUT / "need_table.pt"); T = max(len(o[y]) for y in ALL); z = np.full((14, T, 5, 3, 2, 4), 65535, np.uint16)
    for i, y in enumerate(ALL): v = o[y][:, list(PL)].float().view(-1, 5, 3, 2, 4); z[i, :len(v)] = (v * 10000).round().clamp(0, 65534).numpy().astype(np.uint16)
    np.savez_compressed(OUT / "need_room_14years.npz", x=z, scale=10000, axes=np.array(["year", "hour of issue (known up to and including it)", "plant", "horizon", "need, room", "quantile"]), years=np.array(ALL), hours=np.array([len(o[y]) for y in ALL]), plants=np.array(PL), horizons=np.array(HZ), quantiles=np.array(TAU), tank_kg=K.c[list(PL), 4].cpu().numpy()); print("written", (OUT / "need_room_14years.npz").stat().st_size)


def train(a):
    Q = Set(); print("tank shares, sd of need / room for 24 48 72 h", Q.sd.T.round(decimals=3).tolist(), flush=True); R = [loop(a, s, Q) for s in range(a.seeds)]
    for _ in range(a.steps + 1):
        for q in R: next(q, None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--steps", type=int, default=4000); ap.add_argument("--seeds", type=int, default=3); a = ap.parse_args(); {"train": train, "report": report, "file": files, "mix": mix}[a.cmd](a)
