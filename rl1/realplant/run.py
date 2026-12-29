"""Batch 21: planners with the true weather of the whole year, played hour by hour in plant R. Withheld years of folds 2 and 4 x five plants.
R0 present curve, n tied to the power (all modules on) | R1a average curve (a, x0, gain) refitted monthly from the last 30 days, n free | R1b also a gain per module (daily), n best | B true curve and true modules, n best, also knows the loss of a cold first hour.
Every month: newest curve held for the rest of the year, tonne price at which the rest of the requirement is just met (dual, as rl1/fores.py), tables to the end of the month from a sweep of the rest of the year. Two runs per plant-year (that price and 20 USD more), the better settled one counts, as in the present teacher.
Records: total hydrogen 1 % noise, every module's yield .5 % noise per hour; first hours after a cold start are left out. Before 1 January: an acceptance run of 720 h, all modules, p spread over .25-2.5 MW.
python -m rl1.realplant.run --who B --level middle --eff 1234 [--req FILE] [--off] [--smoke]   -> out/realplant/{level}_{eff}_{who}{tag}.pt"""
import argparse, time
import torch
from .. import params as P
from ..common import PL, start
from ..fores import LOW, endv, start_value
from ..grid import NA, NM, Grid, Plants
from ..p15 import HELD15, World
from ..settle import settle
from .plan import NY, Belief, Free, Tied
from .plant import NX, RPlant, g1, params, shape

OUT = P.ROOT / "out" / "realplant"; MON = [0]
for q in (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31): MON.append(MON[-1] + 24 * q)
KEEP = 720; GA = torch.arange(25) * .0025; GX = torch.arange(17) * .0005


def data(folds, dev="cuda"):
    X = []
    for k in folds:
        W = World(k, courses=False); te = [i for i, y in enumerate(W.train) if y in HELD15[k]]; n = len(te); r = W.row[torch.tensor(te, device=W.dv)].repeat(5); d = torch.tensor(PL, device=W.dv).repeat_interleave(n); X.append((W.st.cf_wind[r, :8760].cpu(), W.st.cf_pv[r, :8760].cpu(), d.cpu(), torch.tensor([W.years[i] for i in te]).repeat(5), torch.full((5 * n,), k))); caps = W.G.pl.caps.double().cpu(); del W; torch.cuda.empty_cache()
    return [torch.cat(v).to(dev) for v in zip(*X)] + [caps.to(dev)]


class Know:
    """what the planner believes of the modules"""
    def __init__(self, who, R, noise, gen):
        self.who, self.R, self.noise, self.g = who, R, noise, gen; dv = self.dv = R.dev; B = self.B = R.B; z = lambda *s: torch.zeros((KEEP, B) + s, device=dv); self.Pn, self.nn, self.h2, self.ok, self.r = z(), z(), z(), z().bool(), z(NX); self.on = z(NX).bool(); self.i = 0; self.k = torch.ones(B, NX, device=dv, dtype=torch.float64); self.a = torch.zeros(B, 1, device=dv, dtype=torch.float64); self.x0 = self.a.clone(); self.gain = torch.ones(B, device=dv, dtype=torch.float64); self.pg = torch.linspace(P.P_MOD_MIN, P.M_PEM, NY + 1, device=dv, dtype=torch.float64)[None]; self.x1 = R.q["x1"]; self.cs, self.cn = [torch.zeros(B, device=dv, dtype=torch.float64) for _ in range(2)]

    def note(self, i, k):
        """k [B,13] true gains of the hour"""
        run = i["run"] & ~i["first"]; j = self.i % KEEP; e = lambda *s: torch.randn(*s, generator=self.g, device=self.dv, dtype=torch.float64) * self.noise; y = self.R.c.of(i["p"].clamp(min=P.P_MOD_MIN)); self.Pn[j], self.nn[j], self.h2[j] = i["p"].float(), i["n"].float(), (i["h2"] * (1 + .01 * e(self.B))).float(); self.ok[j] = (i["n"] > 0) & ~i["first"].any(1); self.r[j] = (y[:, None] * k * (1 + .005 * e(self.B, NX)) * run).float(); self.on[j] = run; self.i += 1; F = i["run"] & i["first"]
        if F.any():          # loss of the first hour of a cold module: R1a from the total hydrogen, R1b from the modules that started; all starts of the year count the same
            p = i["p"].clamp(min=P.P_MOD_MIN)[:, None]; f = shape(p, self.a, self.x0, self.x1); nf = F.sum(1).double(); yes = nf > 0
            if self.who == "R1a": x = i["n"] - self.h2[j].double() / (f[:, 0] * self.gain).clamp(min=1e-6)
            else: x = (F * (1 - y[:, None] * k * i["heat"] * (1 + .005 * e(self.B, NX)) / (f * self.k).clamp(min=1e-6))).sum(1)
            self.cs += torch.where(yes, x, torch.zeros_like(x)); self.cn += nf

    def cold(self): return (self.cs / self.cn.clamp(min=1)).clamp(0, 1)

    def acceptance(self, k):
        for t in range(KEEP): p = P.P_MOD_MIN + (P.M_PEM - P.P_MOD_MIN) * ((t * .6180339887) % 1); n = self.R.N; p = torch.full((self.B,), p, device=self.dv, dtype=torch.float64); self.note(dict(p=p, n=n, h2=self.R.c.of(p) * (k * self.R.there).sum(1), run=self.R.there, first=torch.zeros_like(self.R.there)), k)

    def fit(self):
        """a, x0, gain of the average module from the total hydrogen of the last 30 days: least squares of the relative error"""
        best = torch.full((self.B,), 1e9, device=self.dv, dtype=torch.float64); w = self.ok.double(); c = w.sum(0).clamp(min=1); p = self.Pn.double().clamp(min=P.P_MOD_MIN); q = self.h2.double() / self.nn.double().clamp(min=1); enough = w.sum(0) >= 48
        for a in GA.tolist():
            for x in GX.tolist():
                u = q / shape(p, a, x, self.x1); m = (u * w).sum(0) / c; e = ((u / m.clamp(min=1e-6) - 1) ** 2 * w).sum(0) / c; b = (e < best) & enough; best = torch.where(b, e, best); self.a[b], self.x0[b], self.gain[b] = a, x, m[b]

    def modules(self):
        """gain of every module against the fitted average shape: day means of the last 30 days, weight .3 x .7^(age in days); a module without records keeps its gain"""
        o = (torch.arange(KEEP, device=self.dv) + self.i) % KEEP; f = shape(self.Pn[o].double().clamp(min=P.P_MOD_MIN), self.a.T, self.x0.T, self.x1); u = self.r[o].double() / f[..., None]; on = self.on[o].double(); day = lambda v: v.view(30, 24, self.B, NX).sum(1); s, c = day(u * on), day(on); m = s / c.clamp(min=1); wt = (.7 ** torch.arange(29, -1, -1, device=self.dv, dtype=torch.float64))[:, None, None] * (c > 0); W = wt.sum(0); self.k = torch.where(W > 0, (m * wt).sum(0) / W.clamp(min=1e-9), self.k)

    def view(self, true=None):
        """-> one-module curve [B,NY+1], gains best first, rank of every module"""
        there = self.R.there
        if self.who == "B": y = self.R.c.of(self.pg).expand(self.B, -1); k = true
        else: y = shape(self.pg.expand(self.B, -1), self.a, self.x0, self.x1); k = self.gain[:, None].expand(-1, NX) if self.who == "R1a" else self.k
        k = torch.where(there, k, torch.zeros_like(k)); o = (-k + torch.arange(NX, device=self.dv) * 1e-9).argsort(1); rank = torch.zeros_like(o).scatter_(1, o, torch.arange(NX, device=self.dv)[None].expand_as(o)); return y, k.gather(1, o), rank


@torch.no_grad()
def go(who, level, eff, req, noise=1., smoke=False, folds=(2, 4), sub=None, tied=False):
    """tied: test only, the planner may not choose n beyond the present rule"""
    Wd, Sd, d, yr, fo, caps25 = data(folds); 
    if sub: j = torch.isin(yr, torch.tensor(sub, device=yr.device)) & (fo == 2); Wd, Sd, d, yr, fo = [v[j] for v in (Wd, Sd, d, yr, fo)]          # tests
    n = len(d); two = lambda v: v.repeat_interleave(2, 0); Wd, Sd, d2 = two(Wd), two(Sd), two(d); caps = caps25[d2]; B = 2 * n; dv = caps.device; q_ = params(level, eff); Grid.LOW = True; pl = Plants(caps25); G = Grid(pl, 48, prices=(0.0,), joint=True); R = RPlant(caps, q_, two(d * 10000 + yr)); gen = torch.Generator(device=dv).manual_seed(5); K = Know(who, R, noise, gen); req = torch.full((n,), 8760., device=dv, dtype=torch.float64) if req is None else req.to(dv).double(); req = req * MON[1] / 8760 if smoke else req; rq = two(req); s = R.begin(start(caps)); H0 = s["H"].clone(); T = MON[1 if smoke else 12]; acc = {k: torch.zeros(B, device=dv, dtype=torch.float64) for k in ("c_run", "c_uns", "c_cold", "m", "n_up", "h2", "P", "n", "cold_loss")}; Q = []; LOGP = []; tic = time.time(); extra = torch.arange(B, device=dv) % 2 * 20.; br = None
    if who in ("R1a", "R1b"): K.acceptance(R.gains(s, 0))

    def planner():
        """planner of all runs, planner of every second run (the price search: the two runs of a plant-year share weather, the first one's belief is used)"""
        if who == "R0": return Tied(G, caps, d2), Tied(G, caps[::2], d), torch.arange(NX, device=dv)[None].expand(B, -1)
        y, k, rank = K.view(R.gains(s, min(t0, 8759))); f = lambda e: Free(G, caps[::e], Belief(y[::e], k[::e], R.N[::e], tied), (torch.full((B,), q_["cold"], device=dv, dtype=torch.float64) if who == "B" else K.cold())[::e]); return f(1), f(2), rank

    def sweep(M, qb, t0, t1=None):
        """from the end of the year to t0; with t1: tables of t0 .. t1 - 1 kept"""
        e = B // len(qb); V = endv(G, pl, d2[::e], H0[::e], qb); off = torch.zeros(len(qb), qb.shape[1], device=dv, dtype=torch.float64); keep = torch.empty((t1 - t0,) + V.shape, device=dv) if t1 else None
        for t in range(T - 1, t0 - 1, -1):
            if t1 and t < t1: keep[t - t0] = V
            V = M.backup(Wd[::e, t], Sd[::e, t], V, qb); r = V[:, 0, 0, 0].clone(); off += r.double(); V = V - r[:, None, None, None]
        return keep, V, off

    for mo in range(1 if smoke else 12):
        t0, t1 = MON[mo], min(MON[mo + 1], T)
        if who in ("R1a", "R1b"): K.fit(); K.modules()
        M, M1, rank = planner(); A = s["warm"].sum(1).double()
        if br is None: q = torch.linspace(0, 5000, 11, device=dv)[None].expand(n, -1); more = 2          # price per pair of runs
        else: q = torch.cat([(br.view(n, 2)[:, :, None] + torch.tensor([-1000., -300., -100., -40., -15., 0., 15., 40., 100., 300., 1000.], device=dv)).clamp(0, 5000).flatten(1), torch.tensor([[0., 5000.]], device=dv).expand(n, -1)], 1).sort(1).values; more = 0
        for it in range(more + 1):
            _, V, off = sweep(M1, q, t0); q2 = two(q); D = start_value(G, two(V), s["H"], s["m"], A, pl, d2) + two(off) + (rq - s["prod"])[:, None] * q2.double(); k = D.argmax(1); br = q2.gather(1, k[:, None])[:, 0]
            if it < more: k = k[::2]; lo, hi = q.gather(1, (k - 1).clamp(min=0)[:, None]), q.gather(1, (k + 1).clamp(max=10)[:, None]); q = lo + (hi - lo) * torch.linspace(0, 1, 11, device=dv)[None]
        pr = (br + extra).clamp(max=5000); qb = torch.stack([pr.clamp(max=LOW), pr], 1); Vs, _, _ = sweep(M, qb, t0, t1); Q.append(br.cpu()); tm = time.time()
        for t in range(t0, t1):
            if t % 24 == 0 and t > t0 and who in ("R1b", "B"):          # ranks and gains daily, the tables stay
                if who == "R1b": K.modules()
                y, k_, rank = K.view(R.gains(s, t)); M.bel = Belief(y, k_, R.N, tied)
            V = Vs[t - t0]; done = s["prod"] + (s["H"] - H0) / P.GAMMA / 1000 + P.M_MIN / 1000 * (T - t) >= rq; A = s["warm"].sum(1).double(); lost = None; V = torch.where(done.view(-1, 1, 1, 1), V[..., 0], V[..., 1])[..., None]; vt = torch.where(done, qb[:, 0], qb[:, 1])
            if who != "R0" and M.any:
                o = R.order(s, rank)
                if who == "B": x = R.gains(s, t) * (1 - R.heat(s))
                else: x = (K.k if who == "R1b" else K.gain[:, None]) * K.cold()[:, None] * ~s["warm"] * R.there
                lost = x.gather(1, o).cumsum(1); lost = torch.cat([torch.zeros_like(lost[:, :1]), lost], 1)
            a = M.act(s, A, Wd[:, t], Sd[:, t], V, vt, lost)
            if tied: a["n"] = None
            k_ = R.gains(s, t); ht = R.heat(s); s, i = R.step(s, a, rank, t, Wd[:, t].double(), Sd[:, t].double())
            for x in ("c_run", "c_uns", "c_cold", "m", "n_up", "h2", "P", "n"): acc[x] += i[x]
            acc["cold_loss"] += (R.c.of(i["p"].clamp(min=P.P_MOD_MIN))[:, None] * k_ * (1 - ht) * i["run"]).sum(1)
            if who in ("R1a", "R1b"): i["heat"] = ht; K.note(i, k_)
        del Vs; print(f"{level} {eff} {who} month {mo + 1}: price {br.mean():.0f}, made {s['prod'].mean():.0f} t, wear {s['w'].sum(1).div(R.N).mean() * 100:.2f} %" + (f", believed a {K.a.mean() * 100:.2f} % (true {q_['a'] * 100:.0f}), x0 {K.x0.mean() * 100:.2f} % ({q_['x0'] * 100:.2f}), gain {K.gain.mean():.4f}, module gains off by {((K.k - R.gains(s, t)) * R.there).abs().sum() / R.there.sum() * 100:.2f} %, believed loss of a cold hour {(K.cs.sum() / K.cn.sum().clamp(min=1)) * 100:.1f} % from {K.cn.mean():.0f} starts (fully cold {q_['cold'] * 100:.1f})" if who in ("R1a", "R1b") else "") + f" | {time.time() - tic:.0f} s, month played in {time.time() - tm:.0f} s, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
    made = acc["m"] / 1000; sh = (rq - made).clamp(min=0); plain = (acc["c_run"] + acc["c_uns"] + acc["c_cold"] + P.C_SHORT * sh) / rq; dH = s["H"] - H0; o = dict(settled=settle(plain, made, rq, dH), made=made, net=made + dH / P.GAMMA / 1000, short=P.C_SHORT * sh / rq, uns=acc["c_uns"] / rq, coldc=acc["c_cold"] / rq, cold=acc["n_up"], h2=acc["h2"], power=acc["P"], modh=acc["n"], cold_loss=acc["cold_loss"], dH=dH); b = o["settled"].view(n, 2).argmin(1); return {k: v.view(n, 2).gather(1, b[:, None])[:, 0].cpu() for k, v in o.items()} | dict(plant=d.cpu(), year=yr.cpu(), fold=fo.cpu(), req=req.cpu(), q=torch.stack(Q))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--who", required=True); ap.add_argument("--level", default="middle"); ap.add_argument("--eff", default="1234"); ap.add_argument("--req", default=""); ap.add_argument("--off", action="store_true"); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--tied", action="store_true"); ap.add_argument("--tag", default=""); ap.add_argument("--sub", default=""); a = ap.parse_args(); OUT.mkdir(exist_ok=True); eff = () if a.off else tuple(int(v) for v in a.eff); req = None
    if a.req: req = torch.load(OUT / a.req)["req_new"]
    o = go(a.who, a.level, eff, req, 0. if a.off else 1., a.smoke, sub=[int(v) for v in a.sub.split(",") if v], tied=a.tied); print(f"{a.level} effects {eff} {a.who}: settled {o['settled'].mean():.2f}, shortage {o['short'].mean():.2f}, unserved {o['uns'].mean():.2f}, cold {o['coldc'].mean():.2f}, made {o['made'].mean():.0f} t of {o['req'].mean():.0f}, by plant {[round(o['settled'][o['plant'] == p].mean().item(), 1) for p in PL]}", flush=True); None if a.smoke else torch.save(o, OUT / f"{a.level}_{'off' if a.off else a.eff}_{a.who}{a.tag}.pt")
