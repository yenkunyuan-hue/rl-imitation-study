"""DESIGN2 sections 1-3: critic data from 14-day continuations, value check, critic network, policy step with the critic (runs D and A).

A start state = (run, hour tau, plant state before acting at tau, r). Known weather: the hours before tau (the run's own weather).
Continuations: 336 hours taken from OTHER train weather (different source year), same hour of day, calendar day within +-15 days,
drawn with weights that prefer candidates whose 48 hours before the cut resemble the own last 48 hours. Ordinary continuations contain
no start of an extreme event; extreme ones are ordinary ones with an event of class L / S / B (rl1.extremes) written into them.
From every start state the policy is run closed loop in HARD mode over each continuation from 6 tank levels.
Cost of a run of 14 days (USD) = running + unserved at 10000 USD/MWh + cold starts + 5000 x growth of the deficit
(shortages settled at month ends inside the window + max(0, D) at the end - max(0, D) at the start) - 12.75 USD/kg x tank at the end.

usage: python -m rl1.critic data  --init F0_tb72_600 [--n 1920]          (critic data + value check, written to out/critic/data_<init>.pt)
       python -m rl1.critic train --init F0_tb72_600 --tag D_w1_s0 --w 1 --seed 0 [--A]
"""
import argparse
import json
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import params as P
from .data import load
from .sim import Sim
from .store import Store, D0
from .policy import Policy, PolicyA, PolicyE, PolicyM, Batcher, BatcherA, BatcherE, BatcherM, eq_feats, FUTM, futm_feats, state_feats, past_feats, fut_feats, imit_loss, pools, PLAN, OUT as POUT
from .fcst import ContFc
from .qpred import window_of, load_qpred, rand as q_rand, fut_of as q_fut, window as q_window, split as q_split
from .heads import dispatch, curve_wish, knot_prices
from .closed import Roll, PolicyActor, evaluate, sample_months, grad_vec, episode_loss, UNS_TRAIN, TANK_USD
from .extremes import CLS

COUT = P.ROOT / "out" / "critic"
LEVELS = [0.0, 0.05, 0.15, 0.35, 0.65, 1.0]
HOR, K_ORD, K_EXT, NCAND, TAIL = 336, 32, 8, 256, 168
PMAX = 120.0          # USD/kg, upper limit of the critic's price
VS, CS = 2.0e4, 1.0e5  # USD, scales of the value loss and of the network's cost output
NCTX = 19


# ---------------- continuations ----------------
class Futures:
    def __init__(self, st, pk):
        dev = st.dev
        ex = torch.load(COUT / "extremes.pt")
        self.st = st
        self.wr = ex["wr"].to(dev)
        self.year = ex["year"].to(dev)
        self.anystart = ex["anystart"].to(dev)
        nreal = torch.tensor([int(ex["events"][c][:, 3].sum()) for c in CLS])
        # p from the real train years; a class without a single real case (B) takes the p of the synthetic trajectories
        self.p = torch.where(nreal[:, None] > 0, ex["p_real"], ex["p_syn"]).to(dev)                      # [3,12]
        self.ev = [ex["events"][c].to(dev) for c in CLS]
        self.run_year = pk["source_year"].to(dev)
        assert not st.is_val[self.wr].any()
        self.po = torch.arange(-48, 0, device=dev)

    @torch.no_grad()
    def draw(self, rows, tau, gen, L):
        """-> wind, pv [S, K_ORD + 3*K_EXT, 48 + L] (own last 48 h, then the continuation), p [S,3], mean distance picked / all"""
        st, dev, S = self.st, self.st.dev, len(rows)
        ci = torch.randint(len(self.wr), (S, NCAND), generator=gen, device=dev)
        crow = self.wr[ci]
        dd = torch.randint(-15, 16, (S, NCAND), generator=gen, device=dev)
        n = st.n[crow]
        u = (tau[:, None] + 24 * dd) % n
        ow, op = st.wx(rows, tau, self.po)                                  # [S,48]
        idx = (u[:, :, None] + self.po) % n[:, :, None]
        blk = lambda x: x.reshape(*x.shape[:-1], 8, 6).mean(-1)
        d = ((blk(st.cf_wind[crow[:, :, None], idx]) - blk(ow)[:, None]) ** 2).mean(-1) + ((blk(st.cf_pv[crow[:, :, None], idx]) - blk(op)[:, None]) ** 2).mean(-1)
        ok = (self.year[ci] != self.run_year[rows][:, None]) & (st.wid[crow] != st.wid[rows][:, None])
        days = ((u // 24)[:, :, None] + torch.arange(15, device=dev)) % 365
        ok &= ~self.anystart[ci[:, :, None], days].any(-1)
        dq = torch.nanquantile(torch.where(ok, d, torch.full_like(d, float("nan"))), 0.25, dim=1, keepdim=True)
        dq = torch.nan_to_num(dq, nan=1.0).clamp(min=1e-6)
        wgt = torch.exp(-d / dq) * ok + 1e-20
        pick = torch.multinomial(wgt, K_ORD, replacement=False, generator=gen)
        crow, u, n = crow.gather(1, pick), u.gather(1, pick), n.gather(1, pick)
        dsel = (d.gather(1, pick).mean() / d[ok].mean()).item()
        offs = torch.arange(L, device=dev)
        idx = (u[:, :, None] + offs) % n[:, :, None]
        cw, cp = st.cf_wind[crow[:, :, None], idx], st.cf_pv[crow[:, :, None], idx]       # [S,32,L]
        outw, outp = [cw], [cp]
        doy = (tau // 24) % 365
        i0b = (24 - tau % 24) % 24
        for c in range(3):
            ev = self.ev[c]
            if len(ev) == 0:
                outw.append(cw[:, :K_EXT]); outp.append(cp[:, :K_EXT]); continue
            dist = (ev[None, :, 1] - doy[:, None]).abs(); dist = torch.minimum(dist, 365 - dist)                # [S,n]
            score = torch.rand(S, K_EXT, len(ev), generator=gen, device=dev) - (dist[:, None] > 45) * 10.0 - dist[:, None] * 1e-3 * (dist[:, None] > 45)
            e = score.argmax(-1)                                                                                # [S,Ke]
            erow, eh0, elen = ev[e, 0], ev[e, 1] * 24, ev[e, 2] * 24
            i0 = i0b[:, None] + 24 * torch.randint(0, 14, (S, K_EXT), generator=gen, device=dev)
            i = offs[None, None]
            inside = (i >= i0[..., None]) & (i < (i0 + elen)[..., None])
            src = (eh0[..., None] + i - i0[..., None]) % st.n[erow][..., None]
            outw.append(torch.where(inside, st.cf_wind[erow[..., None], src], cw[:, :K_EXT]))
            outp.append(torch.where(inside, st.cf_pv[erow[..., None], src], cp[:, :K_EXT]))
        cw, cp = torch.cat(outw, 1), torch.cat(outp, 1)
        C = cw.shape[1]
        Aw = torch.cat([ow[:, None].expand(S, C, 48), cw], 2); Ap = torch.cat([op[:, None].expand(S, C, 48), cp], 2)
        return Aw, Ap, self.p[:, st.month[rows, tau]].T, dsel


# ---------------- DESIGN3: value of a tonne from the yearly balance ----------------
class Year:
    """Closed-loop whole years of the present policy on ALL train runs (annual settlement, month targets by the seasonal shares).
    cum[run, day] = tonnes made before that day. P(plant, day, made so far) = weighted share of the train years in which the production
    from that day to the end of the year is smaller than what remains; weights = Gaussian kernel on the normalised capacities (smoothing over plants)."""

    def __init__(self, st, h=0.5, rows=None):
        dev = st.dev
        self.st = st
        prof = torch.load(P.ROOT / "out" / "eval_annual" / "_profile.pt")
        self.share = prof["share"].to(dev).float(); self.rlo, self.rhi = prof["rlo"], prof["rhi"]
        self.tail = torch.flip(torch.cumsum(torch.flip(self.share, [0]), 0), [0])
        self.tr = torch.nonzero(~st.is_val).flatten() if rows is None else rows
        self.idx = torch.full((st.R,), -1, dtype=torch.long, device=dev); self.idx[self.tr] = torch.arange(len(self.tr), device=dev)
        c = st.caps[self.tr]
        self.mu, self.sd = c.mean(0), c.std(0).clamp(min=1e-6)
        self.z = (c - self.mu) / self.sd
        self.h = h
        self.req = st.n.float() * P.D_MEOH / 1000.0

    @classmethod
    def from_state(cls, st, y):
        """year table saved in a checkpoint, usable on ANY store (also the reporting stores): the kernel uses the capacities of the train
        runs of the main pack (y["rows"] index the main pack), the rest only needs the store's own runs"""
        dev = st.dev
        self = cls.__new__(cls)
        self.st = st
        prof = torch.load(P.ROOT / "out" / "eval_annual" / "_profile.pt")
        self.share = prof["share"].to(dev).float(); self.rlo, self.rhi = prof["rlo"], prof["rhi"]
        self.tail = torch.flip(torch.cumsum(torch.flip(self.share, [0]), 0), [0])
        c = load()["caps"][y["rows"].cpu()].float().to(dev)
        self.tr = None; self.idx = None
        self.mu, self.sd = c.mean(0), c.std(0).clamp(min=1e-6)
        self.z = (c - self.mu) / self.sd
        self.h = 0.5
        self.req = st.n.float() * P.D_MEOH / 1000.0
        self.cum, self.F, self.tot = y["cum"].to(dev), y["F"].to(dev), y["tot"].to(dev)
        return self

    @torch.no_grad()
    def refresh(self, actor, quiet=False):
        st, rows = self.st, self.tr
        B, dev = len(rows), st.dev
        tic = time.time()
        roll = Roll(st, rows, torch.zeros_like(rows), st.n[rows], hard=True)
        req_y = self.req[rows].double()
        midx = torch.full((B,), -1, dtype=torch.long, device=dev)
        minload = torch.zeros(B, dtype=torch.bool, device=dev)
        cum = torch.zeros(B, 368, device=dev)
        if hasattr(actor, "reset"): actor.reset(roll)
        for k in range(roll.T):
            t = roll.t(k)
            if k % 24 == 0:
                cum[:, k // 24] = (roll.acc["m_MeOH"] / 1000.0).float()
            start = st.h_in_month[rows, t] == 0
            if start.any():
                midx = midx + start.long(); mi = midx.clamp(0, 11)
                raw = (req_y - roll.acc["m_MeOH"] / 1000.0) * self.share[mi] / self.tail[mi] / st.m_len[rows, t].double()
                roll.r = torch.where(start, raw.clamp(self.rlo, self.rhi).to(roll.dt), roll.r)
                minload = torch.where(start, raw <= 0, minload)
            actor.minload = minload
            a = actor(roll, k).clone()
            a[:, 1] = torch.where(minload, torch.full_like(a[:, 1], P.M_MIN), a[:, 1])
            roll.step(k, a)
        actor.minload = None
        tot = (roll.acc["m_MeOH"] / 1000.0).float()
        cum[:, roll.T // 24 + 1:] = tot[:, None]
        last = (st.n[rows] // 24)
        cum = torch.where(torch.arange(368, device=dev)[None] >= last[:, None], tot[:, None], cum)
        self.cum, self.F, self.tot = cum, tot[:, None] - cum, tot
        if not quiet:
            sh = (req_y.float() - tot).clamp(min=0)
            print(f"   yearly balance table: {B} train years closed loop in {time.time() - tic:.0f} s | production {tot.mean():.1f} t/y, shortage {sh.mean():.1f} t/y, share of years that end short {(sh > 0.5).float().mean():.3f}", flush=True)

    def day(self, t):
        return (t // 24).clamp(0, 367)

    def q0(self, rows, t):
        return self.cum[self.idx[rows], self.day(t)]

    def r(self, rows, mo, made, mlen):
        raw = (self.req[rows] - made) * self.share[mo] / self.tail[mo] / mlen
        return raw.clamp(self.rlo, self.rhi)

    def Pshort(self, caps, t, need):
        """caps [B,5], t [B] hour of the year, need [B] tonnes still owed -> P(year ends short) [B]"""
        zq = (caps - self.mu) / self.sd
        w = torch.exp(-torch.cdist(zq, self.z) ** 2 / (2 * self.h ** 2))                # [B,R]
        short = (self.F.T[self.day(t)] < need[:, None]).float()
        return torch.where(need > 0, (w * short).sum(1) / w.sum(1).clamp(min=1e-12), torch.zeros_like(need))

    vconst = False      # --vconst: a tonne is always worth 5000 in training (piece loss, critic targets and critic input)

    def P(self, rows, t, made):
        if self.vconst:
            return torch.ones_like(self.req[rows] - made)
        return self.Pshort(self.st.caps[rows], t, self.req[rows] - made)

    def table(self):
        st = self.st
        seen = torch.unique(st.caps[self.tr], dim=0)
        order = seen[:, 0].argsort(); k = len(order) // 3
        groups = [("small wind park", order[:k]), ("middle", order[k:2 * k]), ("large wind park", order[2 * k:])]
        bal = [-600.0, -300.0, -150.0, 0.0, 150.0, 300.0]
        print("   value of a tonne v = 5000 x P(year ends short), USD/t, by plant size, season and yearly balance (tonnes ahead (+) / behind (-) the pro-rata line of 1 t/h)")
        print("   " + " " * 30 + " | ".join(f"{b:+7.0f} t" for b in bal))
        for gname, gi in groups:
            for sname, dday in (("mid Jan", 15), ("mid Apr", 105), ("mid Jul", 196), ("mid Oct", 288)):
                t = torch.full((len(gi),), dday * 24, device=st.dev)
                vals = [5000.0 * self.Pshort(seen[gi], t, 8760.0 - (dday * 24.0 + b) + torch.zeros(len(gi), device=st.dev)).mean().item() for b in bal]
                print(f"   {gname:16s} {sname:10s}   " + " | ".join(f"{x:9.0f}" for x in vals))
        own = 5000.0 * self.Pshort(st.caps[self.tr], torch.full((len(self.tr),), 196 * 24, device=st.dev), self.req[self.tr] - self.cum[:, 196])
        print(f"   at the policy's own balance in mid July: v mean {own.mean():.0f} USD/t, share of the train years with v > 4500: {(own > 4500).float().mean():.3f}, with v < 500: {(own < 500).float().mean():.3f}", flush=True)


# ---------------- start states ----------------
@torch.no_grad()
def collect(st, actor, tr, n_ep, gen, per=2, yr=None):
    """months of the train runs rolled out in hard mode with the present policy (start = label state at the month start, as in the cost step);
    `per` random hours of each month give the start states. r = 1.0 in 60 % of the months, uniform 0.6-1.25 in the others."""
    dev = st.dev
    rows, t0, length = sample_months(st, tr, n_ep, gen)
    roll = Roll(st, rows, t0, length, hard=True)
    u = torch.rand(n_ep, generator=gen, device=dev); v = torch.rand(n_ep, generator=gen, device=dev)
    roll.r = torch.where(u < 0.6, torch.ones_like(u), 0.6 + 0.65 * v).to(roll.dt)
    q0 = torch.zeros(n_ep, device=dev)
    if yr is not None:      # yearly balance of the run's own closed-loop year at the month start, varied by +-300 t; r as in evaluation
        q0 = (yr.q0(rows, t0) + 600.0 * v - 300.0).clamp(min=0)
        roll.r = yr.r(rows, st.month[rows, t0], q0, length.float()).to(roll.dt)
    ks = (torch.rand(n_ep, per, generator=gen, device=dev) * length[:, None]).long() + 1          # 1 .. length
    Q = ["E", "H", "m", "n_on", "n_sb", "prod"]
    rec = {q: torch.zeros(n_ep, per, device=dev, dtype=roll.dt) for q in Q + ["made"]}
    if hasattr(actor, "reset"): actor.reset(roll)
    actor.q0 = q0 if yr is not None else None
    for k in range(roll.T):
        roll.step(k, actor(roll, k))
        hit = ks == k + 1
        if hit.any():
            for q in Q:
                rec[q] = torch.where(hit, roll.s[q][:, None], rec[q])
            rec["made"] = torch.where(hit, (q0.to(roll.dt) + roll.acc["m_MeOH"] / 1000.0)[:, None], rec["made"])
    actor.q0 = None
    fl = lambda x: x[:, None].expand(n_ep, per).reshape(-1)
    rows_f, r_f = fl(rows), fl(roll.r).float()
    tau = ((t0[:, None] + ks) % st.n[rows][:, None]).reshape(-1)
    s = {q: rec[q].reshape(-1) for q in Q}
    # D also varied over its usual range: in half of the states the production so far is redrawn
    him = st.h_in_month[rows_f, tau].double()
    D = r_f.double() * him - s["prod"]
    lo, hi = torch.quantile(D, 0.05), torch.quantile(D, 0.95)
    g1 = torch.rand(len(D), generator=gen, device=dev); g2 = torch.rand(len(D), generator=gen, device=dev)
    Dn = lo + (hi - lo) * g2.double()
    if yr is None:
        s["prod"] = torch.where((g1 < 0.5) & (him > 0), (r_f.double() * him - Dn).clamp(min=0), s["prod"])
    return dict(rows=rows_f, tau=tau, r=r_f, made=rec["made"].reshape(-1).float(), **s), (lo.item(), hi.item())


def mk_actor(pol, bt, yr=None, ckpt=False):
    """actor of a policy with its information (T24: the true next 24 h of the run) and its head (the curve head needs the year table)"""
    act = PolicyActor(pol, bt, ("fc" if pol.info == "F24" else "true") if pol.H else "none", ckpt=ckpt)
    act.yr = yr
    return act


def true_blocks(x, H):
    """x [n,H,2] hourly cf -> means of the hierarchical blocks [n,nb,2] (as Store.true_blocks)"""
    out, L = [], H
    while L >= 3:
        out.append(x.reshape(len(x), H // L, L, 2).mean(2))
        L //= 2
    return torch.cat(out, 1)


# ---------------- closed loop over the continuations ----------------
@torch.no_grad()
def rollout(st, pol, rows, tau, s0, r, Aw, Ap, futm=False, chunk=16384, py=None):
    # DESIGN4: a policy with the true next 24 h gets the future of THIS continuation; load / curve heads go through the dispatch layer;
    # the curve head's tonne price is the year price of the start state (py [S]), held over the 14 days
    """-> cost [S,C,6] (USD), unserved MWh [S,C,6], hours with an empty tank [S,C,6]"""
    dev = st.dev
    S, C, T = Aw.shape
    Lv = len(LEVELS)
    n = S * C * Lv
    iS = torch.arange(S, device=dev)[:, None, None].expand(S, C, Lv).reshape(n)
    iL = torch.arange(Lv, device=dev)[None, None].expand(S, C, Lv).reshape(n)
    Awf = Aw[:, :, None].expand(S, C, Lv, T).reshape(n, T); Apf = Ap[:, :, None].expand(S, C, Lv, T).reshape(n, T)
    caps64 = st.caps64[rows][iS]; caps = caps64.float()
    sim = Sim(caps64, hard=True)
    Ch = caps64[:, 4]
    s = {q: s0[q].double()[iS] for q in ("E", "m", "n_on", "n_sb", "prod")}
    s["H"] = torch.tensor(LEVELS, device=dev, dtype=torch.float64)[iL] * Ch
    r64 = r.double()[iS]; r32 = r64.float()
    nrow = st.n[rows]
    him0 = st.h_in_month[rows, tau].double()[iS]
    Ds = (r64 * him0 - s["prod"]).clamp(min=0)
    z = torch.zeros(n, device=dev, dtype=torch.float64)
    acc = dict(c_run=z.clone(), c_uns=z.clone(), c_cold=z.clone(), short_t=z.clone(), P_uns=z.clone(), empty=z.clone(), m_MeOH=z.clone())
    if futm:
        csw = torch.cat([torch.zeros(n, 1, device=dev), Awf.cumsum(1)], 1); csp = torch.cat([torch.zeros(n, 1, device=dev), Apf.cumsum(1)], 1)
    for i in range(HOR):
        t = (tau + i) % nrow
        cal = st.cal(rows, t)[iS]; him = st.h_in_month[rows, t][iS]; mlen = st.m_len[rows, t][iS]
        c = 48 + i
        cfw, cfp = Awf[:, c], Apf[:, c]
        sf = state_feats(caps, s["E"].float(), s["H"].float(), s["m"].float(), s["n_on"].float(), s["n_sb"].float(), r32, s["prod"].float(), him, mlen, cfw, cfp, cal)
        past = past_feats(caps, Awf[:, i + 1:i + 49], Apf[:, i + 1:i + 49])
        fm = None
        if futm:
            mw = torch.stack([(csw[:, c + 1 + b] - csw[:, c + 1 + a]) / (b - a) for a, b in FUTM], 1)
            mp = torch.stack([(csp[:, c + 1 + b] - csp[:, c + 1 + a]) / (b - a) for a, b in FUTM], 1)
            fm = futm_feats(caps, mw, mp)
        if isinstance(pol, PolicyM):            # own prediction module: it sees the past 48 h of THIS continuation only
            fm = window_of(Awf[:, i + 1:i + 49], Apf[:, i + 1:i + 49], st.hod[rows, t][iS], st.doy[rows, t][iS])
        elif isinstance(pol, PolicyE):            # equal-start cells: the next 24 h of THIS continuation, true or with a transplanted error course
            if pol.info == "F24":
                if i == 0:
                    cfc = ContFc(st, pol.fc_lib, Aw.reshape(S * C, T), Ap.reshape(S * C, T), gen=pol.fc_gen)
                    iSC = torch.arange(S * C, device=dev)[:, None].expand(S * C, Lv).reshape(n)
                b8, age = cfc.step(c, st.hod[rows, t].long()[:, None].expand(S, C).reshape(-1), st.month[rows, t][:, None].expand(S, C).reshape(-1))
                b8, age = b8[iSC], age[iSC]
            else:
                b8 = torch.stack([Awf[:, c + 1:c + 25], Apf[:, c + 1:c + 25]], -1).reshape(n, 8, 3, 2).mean(2); age = torch.zeros(n, device=dev)
            fm = eq_feats(caps, b8, age)
        elif pol.H and pol.info == "F24":         # forecast of THIS continuation: its own weather plus a transplanted error course
            from .fcst import hier
            if i == 0:
                cfc = ContFc(st, pol.fc_lib, Aw.reshape(S * C, T), Ap.reshape(S * C, T), gen=pol.fc_gen)
                iSC = torch.arange(S * C, device=dev)[:, None].expand(S * C, Lv).reshape(n)
            b8, age = cfc.step(c, st.hod[rows, t].long()[:, None].expand(S, C).reshape(-1), st.month[rows, t][:, None].expand(S, C).reshape(-1))
            fm = fut_feats(caps, hier(b8)[iSC][..., None].expand(-1, -1, -1, 9))
            fm = torch.cat([fm, (age[iSC] / 24.0)[:, None, None].expand(-1, fm.shape[1], 1)], -1)
        elif pol.H:
            fm = fut_feats(caps, true_blocks(torch.stack([Awf[:, c + 1:c + 1 + pol.H], Apf[:, c + 1:c + 1 + pol.H]], -1), pol.H)[..., None].expand(-1, -1, -1, 9))
        out = []
        kind = pol.headkind
        fpol = pol.packed if kind == "curve" else pol
        with torch.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
            for j in range(0, n, chunk):
                o = fpol(caps[j:j + chunk], sf[j:j + chunk], past[j:j + chunk], None if fm is None else fm[j:j + chunk]).float()
                out.append(o[:, 0] if kind == "old" else (o[:, 0, 1] if kind == "load" else o[:, PLAN * 4:]))
        a = torch.cat(out)
        if kind != "old":
            if kind == "load":
                wish = P.M_MIN + (P.M_MAX - P.M_MIN) * (1.05 * (a - P.M_MIN) / (P.M_MAX - P.M_MIN) - 0.025)
            else:
                wish = curve_wish(sim, s, knot_prices(a), cfw, cfp, (P.C_SHORT * py.double())[iS])[0]
            a = dispatch(sim, s, wish, cfw, cfp)
        end = him + 1 >= mlen
        s, info = sim.step(s, a.double(), cfw.double(), cfp.double(), end, r64 * mlen.double())
        for q in ("c_run", "c_uns", "c_cold", "short_t", "P_uns", "m_MeOH"):
            acc[q] += info[q]
        acc["empty"] += (info["H_tank"] <= 1e-6 * Ch).double()
    tE = (tau + HOR) % nrow
    Df = (r64 * st.h_in_month[rows, tE].double()[iS] - s["prod"]).clamp(min=0)
    cost = acc["c_run"] + UNS_TRAIN * acc["c_uns"] + acc["c_cold"] + P.C_SHORT * (acc["short_t"] + Df - Ds) - TANK_USD * s["H"]
    sh = lambda x: x.reshape(S, C, Lv).float()
    return sh(cost), sh(acc["P_uns"]), sh(acc["empty"]), sh(acc["m_MeOH"] / 1000.0), sh(acc["short_t"] + Df - Ds)


def make_data(st, fut, pol, bt, tr, n_states, gen, futm=False, sb=96, quiet=False, yr=None):
    actor = mk_actor(pol, bt, yr)
    states, drange = collect(st, actor, tr, math.ceil(n_states / 2), gen, yr=yr)
    pys = yr.P(states["rows"], states["tau"], states["made"]) if yr is not None else None
    S = len(states["rows"])
    out = {k: [] for k in ("C", "U", "Uc", "Mt", "Dg", "E0", "p")}
    tic, ds = time.time(), []
    for i0 in range(0, S, sb):
        sl = slice(i0, i0 + sb)
        rows, tau = states["rows"][sl], states["tau"][sl]
        Aw, Ap, p, dsel = fut.draw(rows, tau, gen, HOR + TAIL)
        cost, uns, emp, mt, dg = rollout(st, pol, rows, tau, {q: states[q][sl] for q in ("E", "m", "n_on", "n_sb", "prod")}, states["r"][sl], Aw, Ap, futm, py=None if pys is None else pys[sl])
        out["C"].append(cost); out["Uc"].append(uns); out["Mt"].append(mt); out["Dg"].append(dg); out["U"].append(uns.mean(1)); out["E0"].append(emp.mean(1)); out["p"].append(p); ds.append(dsel)
        if not quiet and (i0 == 0 or (i0 // sb) % 5 == 4):
            print(f"   critic data: {min(i0 + sb, S)} / {S} states, {(time.time() - tic) / (i0 // sb + 1):.1f} s per {sb} states ({sb * Aw.shape[1] * len(LEVELS)} runs of 14 days)", flush=True)
    C = torch.cat(out["C"])
    d = dict(states, Uc=torch.cat(out["Uc"]), Mt=torch.cat(out["Mt"]), Dg=torch.cat(out["Dg"]), C_ord=C[:, :K_ORD], C_ext=C[:, K_ORD:].reshape(S, 3, K_EXT, len(LEVELS)), p=torch.cat(out["p"]), uns=torch.cat(out["U"]), empty=torch.cat(out["E0"]),
             has=torch.tensor([len(e) > 0 for e in fut.ev], device=st.dev), drange=drange, dsel=sum(ds) / len(ds), sec=time.time() - tic)
    return d


def mix(d, w, um=UNS_TRAIN, year=False):
    """cost of a state [S,6] = (1 - sum w p) x mean of the ordinary continuations + sum w p x mean of the class; sum w p capped at 0.5.
    um: price of unserved energy as a multiple of 2000 USD/MWh (the stored costs use 5 = 10000; the closed-loop runs do not depend on the price,
    so another price only re-prices the stored unserved energy Uc)."""
    wp = w * d["p"] * d["has"][None].float()
    tot = wp.sum(1, keepdim=True)
    wp = wp * (0.5 / tot.clamp(min=1e-9)).clamp(max=1.0)
    Co, Ce = d["C_ord"], d["C_ext"]
    if um != UNS_TRAIN or year:
        Uc = d["Uc"] * (UNS_TRAIN - um) * P.C_UNS
        if year:        # DESIGN3: no deficit term; every tonne made in the 14 days is worth v = 5000 x P(year ends short) of the start state
            Uc = Uc + P.C_SHORT * d["Dg"] + P.C_SHORT * d["py"][:, None, None] * d["Mt"]
        Co = Co - Uc[:, :K_ORD]; Ce = Ce - Uc[:, K_ORD:].reshape(Ce.shape)
    y = (1 - wp.sum(1, keepdim=True)) * Co.mean(1) + (wp[:, :, None] * Ce.mean(2)).sum(1)
    return y, (tot > 0.5).float().mean().item()


def cat_data(a, b, keep):
    """append b, keep the newest `keep` states"""
    out = {}
    for k, v in a.items():
        out[k] = torch.cat([v, b[k]])[-keep:] if torch.is_tensor(v) and v.dim() >= 1 and k != "has" else v
    return out


# ---------------- value check ----------------
def prices(C, Ch):
    """C [...,6] cost (USD) at the 6 tank levels, Ch [S] -> USD per kg of extra hydrogen in the 5 intervals"""
    lev = torch.tensor(LEVELS, device=C.device)
    dH = (lev[1:] - lev[:-1]) * Ch.reshape(-1, *[1] * (C.dim() - 1))
    return -(C[..., 1:] - C[..., :-1]) / dH


def value_check(st, d, name):
    rows, tau = d["rows"], d["tau"]
    Ch = st.caps[rows, 4]
    INT = ["0-5 %", "5-15 %", "15-35 %", "35-65 %", "65-100 %"]
    y1, cap1 = mix(d, 1.0)
    pr = prices(d["C_ord"].mean(1), Ch)              # [S,5] ordinary continuations
    pm = prices(y1, Ch)                              # with the extremes at their natural weight
    pf = prices(d["C_ord"], Ch)                      # [S,32,5] single futures
    S = len(rows)
    print(f"\nVALUE CHECK ({name}): {S} start states x {K_ORD} ordinary + 3 x {K_EXT} extreme continuations of 14 days x 6 tank levels, hard mode, {d['sec']:.0f} s")
    print(f"  D redrawn in half of the states from its 5-95 % range [{d['drange'][0]:.1f}, {d['drange'][1]:.1f}] t; picked continuations: distance of the last 48 h = {d['dsel']:.2f} x the mean of all candidates")
    cst = d["C_ord"].mean(1) / HOR
    print(f"  cost of the 14 days (USD per tonne required, tank credit included): empty tank {cst[:, 0].mean():.1f}, full tank {cst[:, -1].mean():.1f}; "
          f"unserved in the 14 days: empty tank {d['uns'][:, 0].mean():.2f} MWh, full {d['uns'][:, -1].mean():.2f} MWh; hours with an empty tank: start empty {d['empty'][:, 0].mean():.1f}, start full {d['empty'][:, -1].mean():.1f}")
    print("\n  USD per kg of extra hydrogen (the fixed price it replaces: 12.75), by tank level")
    print("  tank level | mean | with extremes w=1 | median | 10 % | 90 % | spread between states (std) | spread between single futures (mean std) | share > 120 | share < 0")
    for j, nm in enumerate(INT):
        x = pr[:, j]
        print(f"  {nm:9s} | {x.mean():7.2f} | {pm[:, j].mean():7.2f} | {x.median():7.2f} | {x.quantile(0.1):7.2f} | {x.quantile(0.9):7.2f} | {x.std():7.2f} | {pf[:, :, j].std(1).mean():7.2f} | {(x > PMAX).float().mean():.3f} | {(x < 0).float().mean():.3f}")
    mon = st.month[rows, tau]
    season = torch.tensor([0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 0], device=mon.device)[mon]
    SN = ["Dec-Feb", "Mar-May", "Jun-Aug", "Sep-Nov"]
    w48, _ = st.wx(rows, tau, torch.arange(-48, 0, device=st.dev))
    wm = w48.mean(1)
    q1, q2 = wm.quantile(1 / 3), wm.quantile(2 / 3)
    wc = (wm > q1).long() + (wm > q2).long()
    WN = [f"calm (<{q1:.2f})", "normal", f"windy (>{q2:.2f})"]
    c1, c2 = Ch.quantile(1 / 3), Ch.quantile(2 / 3)
    tc = (Ch > c1).long() + (Ch > c2).long()
    TN = [f"small (<{c1:.0f} kg)", "middle", f"large (>{c2:.0f} kg)"]

    def table(lab, cls, names):
        print(f"\n  by tank level x {lab} (mean USD/kg, ordinary continuations; n = states)")
        print("  " + " " * 22 + " | ".join(f"{x:>9s}" for x in INT) + " |    n")
        for k, nm in enumerate(names):
            m = cls == k
            print(f"  {nm:22s}" + " | ".join(f"{pr[m, j].mean():9.2f}" for j in range(5)) + f" | {int(m.sum()):4d}")
    table("season", season, SN); table("wind of the last 48 h", wc, WN); table("tank size", tc, TN)
    Dd = d["r"] * st.h_in_month[rows, tau] - d["prod"].float()
    dq1, dq2 = Dd.quantile(1 / 3), Dd.quantile(2 / 3)
    table("deficit D", (Dd > dq1).long() + (Dd > dq2).long(), [f"ahead (D<{dq1:.0f} t)", "middle", f"behind (D>{dq2:.0f} t)"])
    print("\n  inside the extreme continuations (mean USD/kg) and their probability p")
    for c in range(3):
        pe = prices(d["C_ext"][:, c].mean(1), Ch)
        print(f"  {CLS[c]}: " + " | ".join(f"{pe[:, j].mean():9.2f}" for j in range(5)) + f" | p mean {d['p'][:, c].mean():.3f} max {d['p'][:, c].max():.3f} | 14-day cost at an empty tank {d['C_ext'][:, c, :, 0].mean() / HOR:.1f} USD/t (ordinary {cst[:, 0].mean():.1f})")
    print(f"  the cap on sum w p (0.5) acts in {cap1:.3f} of the states at w = 1, {mix(d, 3.0)[1]:.3f} at w = 3, {mix(d, 5.0)[1]:.3f} at w = 5, {mix(d, 10.0)[1]:.3f} at w = 10")
    # full crossing to a file
    lines = ["tank_level,season,wind_48h,tank_size,n,mean_usd_kg,std_usd_kg"]
    for j, nm in enumerate(INT):
        for a_ in range(4):
            for b_ in range(3):
                for c_ in range(3):
                    m = (season == a_) & (wc == b_) & (tc == c_)
                    if m.sum() > 0:
                        lines.append(f"{nm},{SN[a_]},{['calm', 'normal', 'windy'][b_]},{['small', 'middle', 'large'][c_]},{int(m.sum())},{pr[m, j].mean():.3f},{pr[m, j].std() if m.sum() > 1 else 0:.3f}")
    (COUT / f"value_check_{name}.csv").write_text("\n".join(lines) + "\n")
    print(f"  full crossing (tank level x season x wind x tank size): {COUT / f'value_check_{name}.csv'}", flush=True)


# ---------------- critic network ----------------
def critic_ctx(st, rows, tau, s, r):
    """inputs of the critic for the state before acting at hour tau. No future, no tank level (the tank enters through the price curve)."""
    caps = st.caps[rows]
    Cw, Cpv, N, Cb, Ch = caps.unbind(-1)
    him, mlen = st.h_in_month[rows, tau], st.m_len[rows, tau]
    left = (mlen - him).clamp(min=1.0)
    prod = s["prod"].float()
    rest = ((r * mlen - prod) / left).clamp(0.0, 3.0)
    D = ((r * him - prod) / 100.0).clamp(-3.0, 3.0)
    w, p = st.wx(rows, tau, torch.arange(-48, 0, device=st.dev))
    pmax = P.M_PEM * N
    py = s["py"].float() if "py" in s else torch.zeros_like(r)          # P(year ends short), runs of DESIGN3 only
    ctx = torch.cat([torch.stack([py, (s["E"].float() - P.SOC_MIN * Cb) / ((P.SOC_MAX - P.SOC_MIN) * Cb), s["m"].float() / 1000.0, s["n_on"].float() / N, s["n_sb"].float() / N,
                                  r, rest, D, left / 744.0, w.mean(1), p.mean(1), w[:, -6:].mean(1), p[:, -6:].mean(1), w.mean(1) * Cw / pmax, p.mean(1) * Cpv / pmax], -1), st.cal(rows, tau)], -1)
    return caps, ctx, past_feats(caps, w, p)


def integ(price, f, knots):
    """price [...,6] at the knots, f [...] tank fill -> integral of the piecewise-linear price from 0 to f"""
    x0, dx = knots[:-1], knots[1:] - knots[:-1]
    w = torch.minimum((f[..., None] - x0).clamp(min=0), dx)
    p0, p1 = price[..., :-1], price[..., 1:]
    return (p0 * w + (p1 - p0) * w * w / (2 * dx)).sum(-1)


class CriticNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.pe = nn.Sequential(nn.Linear(48 * 4, 128), nn.GELU(), nn.Linear(128, 32))
        self.net = nn.Sequential(nn.Linear(5 + NCTX + 32, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 1 + len(LEVELS)))
        self.register_buffer("d0", torch.tensor(D0)); self.register_buffer("knots", torch.tensor(LEVELS))
        with torch.no_grad():
            self.net[-1].bias[1:] = math.log(TANK_USD / (PMAX - TANK_USD))

    def forward(self, caps, ctx, past):
        """-> cost at an empty tank [B] (USD), price at the 6 knots [B,6] (USD/kg, 0..120)"""
        o = self.net(torch.cat([caps / self.d0 - 1.0, ctx, self.pe(past.flatten(1))], -1))
        return o[:, 0] * CS, PMAX * torch.sigmoid(o[:, 1:])


class Critic(nn.Module):
    def __init__(self, k=3):
        super().__init__()
        self.nets = nn.ModuleList([CriticNet() for _ in range(k)])

    def value(self, caps, ctx, past, H):
        """mean of the networks: cost of the next 14 days (USD) at tank content H, and the price at H (USD/kg)"""
        Ch = caps[:, 4]
        f = H / Ch
        lo, hi, wt = knot_pos(f.detach().clamp(0, 1), self.nets[0].knots)
        V, pr = 0.0, 0.0
        for net in self.nets:
            c0, price = net(caps, ctx, past)
            V = V + c0 - Ch * integ(price, f, net.knots)
            pr = pr + (price.gather(1, lo) * (1 - wt) + price.gather(1, hi) * wt).squeeze(1)
        return V / len(self.nets), pr / len(self.nets)

    def grid(self, caps, ctx, past):
        """value at the 6 levels [B,6], mean of the networks"""
        Ch = caps[:, 4]
        out = 0.0
        for net in self.nets:
            c0, price = net(caps, ctx, past)
            out = out + c0[:, None] - Ch[:, None] * integ(price[:, None, :], net.knots[None, :].expand(len(Ch), -1), net.knots)
        return out / len(self.nets)


def net_loss(net, caps, ctx, past, y):
    Ch = caps[:, 4]
    c0, price = net(caps, ctx, past)
    V = c0[:, None] - Ch[:, None] * integ(price[:, None, :], net.knots[None, :].expand(len(Ch), -1), net.knots)
    lv = F.smooth_l1_loss(V / VS, y / VS)
    lp = F.smooth_l1_loss(prices(V, Ch) / 10.0, prices(y, Ch) / 10.0)
    return lv + lp


def fit(critic, st, d, y, steps, lr, seed, idx=None, bs=256, boot=True):
    """train the networks on the states idx of d (targets y [S,6])"""
    dev = st.dev
    for p in critic.parameters(): p.requires_grad_(True)
    critic.train()
    caps, ctx, past = critic_ctx(st, d["rows"], d["tau"], d, d["r"])
    idx = torch.arange(len(y), device=dev) if idx is None else idx
    g = torch.Generator(device=dev).manual_seed(seed)
    for net in critic.nets:
        ix = idx[torch.randint(len(idx), (len(idx),), generator=g, device=dev)] if boot else idx
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        for _ in range(steps):
            b = ix[torch.randint(len(ix), (bs,), generator=g, device=dev)]
            loss = net_loss(net, caps[b], ctx[b], past[b], y[b])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
    for p in critic.parameters(): p.requires_grad_(False)
    critic.eval()


@torch.no_grad()
def check(critic, st, d, y, idx=None):
    """error of the critic on the states idx: value (USD per tonne required in 14 days), price per interval (USD/kg)"""
    caps, ctx, past = critic_ctx(st, d["rows"], d["tau"], d, d["r"])
    if idx is not None:
        caps, ctx, past, y = caps[idx], ctx[idx], past[idx], y[idx]
    V = critic.grid(caps, ctx, past)
    pp, pd = prices(V, caps[:, 4]), prices(y, caps[:, 4])
    r2 = lambda a, b: 1 - ((a - b) ** 2).mean() / ((b - b.mean()) ** 2).mean().clamp(min=1e-12)
    return dict(n=len(y), v_rmse=((V - y) / HOR).pow(2).mean().sqrt().item(), v_r2=r2(V, y).item(), v_std=(y / HOR).std().item(),
                p_rmse=[(pp[:, j] - pd[:, j]).pow(2).mean().sqrt().item() for j in range(5)], p_bias=[(pp[:, j] - pd[:, j]).mean().item() for j in range(5)],
                p_r2=[r2(pp[:, j], pd[:, j]).item() for j in range(5)], p_data=[pd[:, j].mean().item() for j in range(5)], p_pred=[pp[:, j].mean().item() for j in range(5)],
                at_limit=((pp > PMAX - 1.0).float().mean().item()))


def show(c, lab):
    f = lambda v: "[" + ", ".join(f"{x:.1f}" for x in v) + "]"
    print(f"   critic check, {lab} ({c['n']} states): value RMSE {c['v_rmse']:.1f} USD/t (std of the data {c['v_std']:.1f}, R2 {c['v_r2']:.3f}) | price by tank level 0-5, 5-15, 15-35, 35-65, 65-100 %: "
          f"data {f(c['p_data'])} critic {f(c['p_pred'])} RMSE {f(c['p_rmse'])} R2 {'[' + ', '.join(f'{x:.2f}' for x in c['p_r2']) + ']'} | near an empty tank: RMSE {c['p_rmse'][0]:.1f}, bias {c['p_bias'][0]:+.1f} USD/kg | "
          f"critic prices at the limit: {c['at_limit']:.3f}", flush=True)


# ---------------- policy step with the critic ----------------
def cost_update_critic(st, actor, critic, params, opt, tr, gen, a, imit_fn, yr=None):
    """closed.cost_update_tb with one change: the fixed tank price is replaced by the critic at the end of the piece.
    Piece loss per month = running + unserved (10000 USD/MWh) + cold starts + 5000 * [max(0, D_end) - max(0, D_start)]
    + critic(state at the end of the piece) - critic(state at its start, a constant), per required tonne of the month.
    The critic is frozen; the gradient enters through the tank content at the end of the piece (the other inputs of the critic are held)."""
    rows, t0, length = sample_months(st, tr, a.B, gen)
    opt.zero_grad(set_to_none=True)
    roll = Roll(st, rows, t0, length, hard=False)
    q0 = None
    if yr is not None:      # yearly balance of the run's own closed-loop year; r as in evaluation (seasonal share of what remains)
        q0 = yr.q0(rows, t0)
        roll.r = yr.r(rows, st.month[rows, t0], q0, length.float()).to(roll.dt)
    actor.reset(roll); actor.keep_mem = True
    actor.q0 = q0
    B = len(rows)
    req = roll.r * length.float()
    lenf = length.float()
    prev = {q: v.clone() for q, v in roll.acc.items()}

    def PY(k):
        tk = t0 + torch.minimum(torch.full_like(length, k), length)
        return yr.P(rows, tk, q0 + roll.acc["m_MeOH"].detach() / 1000.0)

    def V(k):                                        # state before acting at hour k of the month
        tk = (t0 + torch.minimum(torch.full_like(length, k), length)) % st.n[rows]
        if critic is None:                           # F0-year: no critic, the tank keeps its fixed price of 12.75 USD/kg
            return -TANK_USD * roll.s["H"], torch.full_like(req, TANK_USD)
        sd = {q: v.detach() for q, v in roll.s.items()}
        if yr is not None:
            sd["py"] = PY(k)
        caps, ctx, past = critic_ctx(st, rows, tk, sd, roll.r)
        return critic.value(caps, ctx, past, roll.s["H"])

    D0_ = torch.zeros_like(req)
    V0, _ = V(0); V0 = V0.detach()
    acts, norms, Jp, prs = [], [], torch.zeros_like(req), []
    vt = P.C_SHORT * PY(0) if yr is not None else None
    vlog = []
    for k in range(roll.T):
        act = actor(roll, k)
        acts.append(act)
        roll.step(k, act)
        if (k + 1) % a.tb == 0 or k == roll.T - 1:
            d = {q: roll.acc[q] - prev[q] for q in roll.acc}
            hours = torch.minimum(torch.full_like(lenf, k + 1.0), lenf)
            D1 = roll.r * hours - roll.acc["m_MeOH"] / 1000.0
            V1, pr = V(k + 1)
            shortterm = P.C_SHORT * (D1.clamp(min=0) - D0_.clamp(min=0)) if yr is None else -vt * d["m_MeOH"] / 1000.0
            piece = (d["c_run"] + a.uns_mult * d["c_uns"] + d["c_cold"] + shortterm
                     + V1 - V0) / req + a.lam_v * (d["v_clip"] + d["v_tank"] + d["v_bat"] + d["v_pow"] + d["v_state"]) / lenf
            delta = torch.autograd.grad(piece.sum(), acts, allow_unused=True)
            delta = [torch.zeros_like(acts[0]) if x is None else torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0) for x in delta]
            nrm = torch.sqrt(sum((x ** 2).sum(1) for x in delta))
            cap = a.ctraj if a.ctraj > 0 else nrm.median().clamp(min=1e-8)
            scale = (cap / nrm.clamp(min=1e-12)).clamp(max=1.0)
            for j, x in enumerate(delta):
                ((scale[:, None] * x).detach() * actor.replay(j)).sum().div(B).backward()
            norms.append(nrm.detach()); Jp += piece.detach()
            prs.append(pr.detach())
            roll.detach(); actor.detach(); acts = []
            prev = {q: v.clone() for q, v in roll.acc.items()}
            D0_, V0 = D1.detach(), V1.detach()
            if yr is not None:
                vlog.append(vt); vt = P.C_SHORT * PY(k + 1)
    actor.keep_mem = False; actor.q0 = None
    g_cost = grad_vec(params)
    opt.zero_grad(set_to_none=True)
    l_im = imit_fn()
    l_im.backward()
    g_im = grad_vec(params)
    nc, ni = g_cost.norm(), g_im.norm()
    ok = torch.isfinite(nc) & torch.isfinite(ni)
    wim = getattr(a, "wim", 1.0)
    g = g_cost + wim * g_im * (nc / ni.clamp(min=1e-12)) if ok else g_im
    g = g * (a.clip / g.norm().clamp(min=a.clip))
    off = 0
    for p in params:
        p.grad = g[off:off + p.numel()].view_as(p).clone(); off += p.numel()
    opt.step()
    with torch.no_grad():
        J, parts = episode_loss(roll, a.lam_v)
    nr, pr = torch.cat(norms), torch.cat(prs)
    extra = dict(v_mean=torch.cat(vlog).mean().item(), r_mean=roll.r.mean().item(), prod_rate=(roll.acc["m_MeOH"] / 1000.0 / lenf).mean().item()) if yr is not None else {}
    return dict(J=J.mean().item(), Jpieces=Jp.mean().item(), imit=l_im.item(), g_cost=nc.item(), g_imit=ni.item(), finite=bool(ok),
                traj_med=nr.median().item(), traj_q95=nr.quantile(0.95).item(), traj_max=nr.max().item(),
                price_mean=pr.mean().item(), price_q10=pr.quantile(0.1).item(), price_q90=pr.quantile(0.9).item(), price_hi=(pr > PMAX - 1.0).float().mean().item(), price_lo=(pr < 0.5).float().mean().item(),
                **{q: v.mean().item() for q, v in parts.items()}, minfill=roll.minfill.mean().item(), **extra)


def knot_pos(f, knots):
    """f [B] -> indices of the knots around f and the weight of the upper one"""
    hi = torch.searchsorted(knots, f.contiguous(), right=True).clamp(1, len(knots) - 1)
    lo = hi - 1
    wt = ((f - knots[lo]) / (knots[hi] - knots[lo])).clamp(0, 1)
    return lo[:, None], hi[:, None], wt[:, None]


def cmd_data(a):
    dev = a.dev
    torch.manual_seed(0)
    pk = load(); st = Store(dev, pk); fut = Futures(st, pk)
    ck = torch.load(POUT / f"{a.init}.pt", map_location=dev)
    pol = Policy(ck["H"]).to(dev); pol.load_state_dict(ck["model"]); pol.eval()
    assert pol.H == 0
    tr, _, _ = pools(st)
    gen = torch.Generator(device=dev).manual_seed(100 + a.seed)
    print(f"critic data with the policy {a.init} (update {ck.get('step')}, val {ck.get('val_cost')}): {a.n} start states", flush=True)
    d = make_data(st, fut, pol, Batcher(st, 0), tr, a.n, gen, sb=a.sb)
    COUT.mkdir(parents=True, exist_ok=True)
    torch.save(d, COUT / f"data_{a.init}{'_smoke' if a.smoke else ''}.pt")
    value_check(st, d, a.init)
    # how well the networks reproduce it (hold out 10 % of the start states)
    S = len(d["rows"]); perm = torch.randperm(S, generator=gen, device=dev); ho, trn = perm[:S // 10], perm[S // 10:]
    for w in (1.0, 10.0):
        y, _ = mix(d, w)
        cr = Critic().to(dev)
        tic = time.time(); fit(cr, st, d, y, a.fit_steps, 2e-3, 0, trn)
        print(f"\ncritic networks (3, mean), targets with w = {w:g}, {a.fit_steps} steps each, {time.time() - tic:.0f} s")
        show(check(cr, st, d, y, trn), "train states"); show(check(cr, st, d, y, ho), "held-out states")


def cmd_train(a):
    dev = a.dev
    torch.manual_seed(0)
    pk = load(); st = Store(dev, pk); fut = Futures(st, pk)
    tag = a.tag + ("_smoke" if a.smoke else "")
    ck = torch.load(POUT / f"{a.init}.pt", map_location=dev)
    H = ck["H"]
    assert H in (0, 24) and not (a.A and H)
    assert a.info in ("", "F24") and (a.info != "F24" or H == 24)
    assert a.eq in ("", "T24", "F24", "M") and not (a.eq and (H or a.A or a.info)) and not (a.joint and a.eq != "M")
    if a.eq == "T24":
        assert "ceiling" in tag, "a run with the TRUE next 24 h must be named as a ceiling"
    if H and a.info != "F24":
        assert "ceiling" in tag, "a run with the TRUE next 24 h must be named as a ceiling"
    if a.A:
        assert "ceiling" in tag, "the run with true future means must be named as a ceiling"
        pol = PolicyA().to(dev); miss = pol.load_state_dict(ck["model"], strict=False)
        assert set(miss.missing_keys) <= {"futm.weight", "futm.bias"} and not miss.unexpected_keys
        bt = BatcherA(st)
    else:
        pol = PolicyM() if a.eq == "M" else PolicyE() if a.eq else Policy(H)
        if a.head == "curve":
            pol.add_curve()
        if a.info == "F24":
            pol.add_age()
        miss = pol.load_state_dict(ck["model"], strict=False)
        assert not miss.unexpected_keys and all(k.startswith(("curve.", "age.", "futx.", "qp.")) for k in miss.missing_keys)
        if a.eq == "M":         # the own prediction module, trained on train weather only; frozen unless --joint
            pol.qp.load_state_dict(load_qpred("cpu").state_dict())
            for p_ in pol.qp.parameters():
                p_.requires_grad_(bool(a.joint))
        pol = pol.to(dev); bt = BatcherM(st) if a.eq == "M" else BatcherE(st, mode="fc" if a.eq == "F24" else "true") if a.eq else Batcher(st, H)
    pol.headkind, pol.info = a.head, (a.eq or a.info or ("T24" if H else "P"))
    if pol.info == "F24":       # artificial forecasts for every run (train: drawn anew every update); val runs: archived real forecasts
        from .fcst import Fc
        bt.fc = Fc(st, "art", seed=a.seed); bt.fc.prepare(torch.arange(st.n.shape[0], device=dev))
        bt.fc_real = Fc(st, "real")
        pol.fc_lib, pol.fc_gen = bt.fc, torch.Generator(device=dev).manual_seed(77 + a.seed)
    assert not a.vconst or (a.year and a.head != "curve")
    assert a.head == "old" or a.year, "load and curve heads are trained with the year price"
    cumy = torch.cumsum(st.m_MeOH / 1000.0 * (torch.arange(st.T, device=dev)[None] < st.n[:, None]), 1)      # label production of the year up to and including hour t
    pol.train()
    tr, va, _ = pools(st)
    if a.smoke:
        va = va[::10]
    if a.tiny:
        va = va[:2]; tr = tr[:8]
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    dgen = torch.Generator(device=dev).manual_seed(1000 + a.seed)
    ig = torch.Generator(device=dev).manual_seed(5 + a.seed)
    actor = mk_actor(pol, bt, None, ckpt=True)
    params = [p for p in pol.parameters() if p.requires_grad]
    cur = [p for n_, p in pol.named_parameters() if n_.startswith(("curve.", "age.", "futx."))]      # new, zero-started parts: their own step size
    opt = torch.optim.Adam([dict(params=[p for n_, p in pol.named_parameters() if p.requires_grad and not (n_.startswith(("curve.", "age.", "futx.")))], lr=a.lr), dict(params=cur, lr=a.lr_new)] if cur else params, lr=a.lr)
    anchor = None
    if a.joint:     # the module's own prediction loss keeps it a predictor: extra pinball steps on train weather; more of them if the held-out loss drifts up by > 5 %
        w_fit, w_ho, _ = q_split(st)
        qg = torch.Generator(device=dev).manual_seed(11 + a.seed)
        held_q = [q_rand(st, w_ho, 8192, torch.Generator(device=dev).manual_seed(1)) for _ in range(4)]
        def q_held():
            with torch.no_grad():
                return sum(pol.qp.loss(q_window(st, r_, t_), q_fut(st, r_, t_)).item() for r_, t_ in held_q) / len(held_q)
        anchor = dict(opt=torch.optim.Adam(pol.qp.parameters(), lr=a.lr), n=1, base=q_held())
        print(f"   joint training of the prediction module: step {a.lr:g}; prediction loss on held-out train weather at the start {anchor['base']:.5f}")
    if cur:
        print(f"   step size of the new parts (curve head / forecast age): {a.lr_new:g}; rest {a.lr:g}")
    print(f"{tag}: head = {a.head}; information = {'TRUE NEXT 24 h (3-hour block means of the run, CEILING, not deployable)' if H else 'past only'}; {a.updates} updates; imitation weight 1 until update {a.fade0}, 0 from update {a.fade1}" if a.fade else f"{tag}: head = {a.head}")
    print(f"{tag}: policy step with the critic from {a.init}; {'TRUE FUTURE MEANS, CEILING (policy sees the true means of day 1, 2, 3 and days 4-7); ' if a.A else 'the policy sees no future; '}"
          f"{'NO CRITIC, tank at the fixed 12.75 USD/kg; ' if a.nocritic else ''}{'value of a tonne from the yearly balance (D-year loss); ' if a.year else ''}{'imitation fades out between update 200 and 300; ' if a.fade else ''}extremes weight w = {a.w:g}; unserved energy at {a.uns_mult * P.C_UNS:.0f} USD/MWh in the piece loss and in the critic; B {a.B} months per update, {a.tb}-h pieces, lr {a.lr}, seed {a.seed}", flush=True)
    # --resume: state written after every refresh; the run goes on from there exactly (same numbers as without the break)
    rpath = P.ROOT / "out" / "resume" / f"{tag}.pt"; rs = None
    same = {k: v for k, v in vars(a).items() if k not in ("wim",)}
    if a.resume and rpath.exists():
        rs = torch.load(rpath, map_location=dev, weights_only=False)
        assert rs["args"] == same, "the saved state belongs to other switches"
    # critic data of the start policy
    yr = None
    if a.year:
        assert a.uns_mult in (1.0, 2.5, 5.0), "training price of unserved energy: 2000 (score), 5000 or 10000 USD/MWh"
        yr = Year(st, rows=tr); yr.vconst = a.vconst
        actor.yr = yr
        if a.head == "curve":       # the curve head needs a year table to act at all: first the table of the F0 start policy
            y0 = torch.load(COUT / "year_F0_tb72_600.pt", map_location=dev); yr.cum, yr.F, yr.tot = y0["cum"], y0["F"], y0["tot"]
            if a.tiny: yr.cum, yr.F, yr.tot = yr.cum[:len(tr)], yr.F[:len(tr)], yr.tot[:len(tr)]
        if rs is None:
            pol.eval(); yr.refresh(mk_actor(pol, bt, yr)); yr.table()
        else:
            yr.cum, yr.F, yr.tot = rs["yr"]
    critic, need_uc = None, False
    if not a.nocritic and rs is not None:
        need_uc = a.uns_mult != UNS_TRAIN or a.year
        d, keep = rs["d"], rs["keep"]
        critic = Critic().to(dev); critic.load_state_dict(rs["critic"]); critic.eval()
        for p_ in critic.parameters(): p_.requires_grad_(False)
    elif not a.nocritic:
        path = COUT / f"data_{a.init}.pt"
        need_uc = a.uns_mult != UNS_TRAIN or a.year
        if need_uc:
            path = COUT / (f"data_{a.init}{'' if a.head == 'old' else '_' + a.head}_year.pt" if a.year else f"data_{a.init}_uc.pt")       # with the components of every run kept for re-pricing
        pol.eval()
        if path.exists() and not a.smoke:
            d = torch.load(path, map_location=dev); print(f"   critic data read from {path} ({len(d['rows'])} states)", flush=True)
        else:
            d = make_data(st, fut, pol, bt, tr, a.n, dgen, futm=a.A, yr=yr)
            if need_uc and not a.smoke:
                torch.save(d, path)
        if not need_uc:
            d.pop("Uc", None)
        if not a.year:
            d.pop("Mt", None); d.pop("Dg", None)
        else:
            d["py"] = yr.P(d["rows"], d["tau"], d["made"])
            print(f"   start states: P(year ends short) mean {d['py'].mean():.3f}, share above 0.9: {(d['py'] > 0.9).float().mean():.3f}, below 0.1: {(d['py'] < 0.1).float().mean():.3f}")
        d = {k: v for k, v in d.items() if k not in ("uns", "empty")}
        keep = len(d["rows"])
        y, capsh = mix(d, a.w, a.uns_mult, a.year)
        critic = Critic().to(dev)
        S = len(y); perm = torch.randperm(S, generator=dgen, device=dev); ho, trn = perm[:S // 10], perm[S // 10:]
        fit(critic, st, d, y, a.fit_steps, 2e-3, a.seed, trn)
        print(f"   critic trained on {len(trn)} states; the cap on sum w p acts in {capsh:.3f} of the states")
        show(check(critic, st, d, y, ho), "held-out states, start policy")
        fit(critic, st, d, y, a.fit_steps // 2, 5e-4, a.seed + 1, None, boot=False)

    tctl = None
    if a.label == "table":
        assert a.head in ("load", "curve") and yr is not None
        from .vtable import TableCtl
        tctl = TableCtl(st, yr)
        print("   imitation label of the load (hour 1): value table at the teacher's state; the other outputs keep the teacher's labels")

    def imit_fn():
        rows, t = bt.rand(tr, 1024, ig)
        obs = [o for o in bt.obs(rows, t) if o is not None]
        if a.head != "curve":
            tg, keep = bt.target(rows, t), bt.keep1(rows, t)
            if a.label == "table":      # P-load-table: the load label of hour 1 is the value table's load at the teacher's state, not the teacher's load
                tm = (t - 1) % st.n[rows]
                s = dict(E=st.E_bess[rows, tm].double(), H=st.H_tank[rows, tm].double(), m=st.m_MeOH[rows, tm].double())
                made = torch.where(t > 0, cumy[rows, tm], torch.zeros_like(cumy[rows, tm]))
                with torch.no_grad():
                    wl = tctl.wish(Sim(st.caps64[rows], hard=True), s, rows, t, st.cf_wind[rows, t], st.cf_pv[rows, t], P.C_SHORT * yr.P(rows, t, made))
                x = ((wl - P.M_MIN) / (P.M_MAX - P.M_MIN) + 0.025) / 1.05          # the head stretches its output by 5 %: label for the raw output
                tg = tg.clone(); tg[:, 0, 1] = (P.M_MIN + (P.M_MAX - P.M_MIN) * x).to(tg.dtype)
                keep = torch.ones_like(keep)
            return imit_loss(pol(*obs), tg, keep)[0]
        # curve head: the old plan loss (keeps the trunk) + the load that the curve gives at the teacher's state against the teacher's load
        out = pol.packed(*obs)
        l1 = imit_loss(out[:, :PLAN * 4].reshape(-1, PLAN, 4), bt.target(rows, t), bt.keep1(rows, t))[0]
        tm = (t - 1) % st.n[rows]
        s = dict(E=st.E_bess[rows, tm], H=st.H_tank[rows, tm], m=st.m_MeOH[rows, tm], n_on=st.n_on[rows, tm], n_sb=st.n_sb[rows, tm])
        made = torch.where(t > 0, cumy[rows, tm], torch.zeros_like(cumy[rows, tm]))
        vt = P.C_SHORT * yr.P(rows, t, made)
        wish = curve_wish(Sim(st.caps[rows], hard=False), s, knot_prices(out[:, PLAN * 4:]), st.cf_wind[rows, t], st.cf_pv[rows, t], vt, actor.tau or a.tau1)[0]
        if a.label == "table":      # P-curve-table: the curve's load follows the value table's load at the teacher's state; the plan loss l1 keeps the teacher's labels
            sd = dict(E=st.E_bess[rows, tm].double(), H=st.H_tank[rows, tm].double(), m=st.m_MeOH[rows, tm].double())
            with torch.no_grad():
                wl = tctl.wish(Sim(st.caps64[rows], hard=True), sd, rows, t, st.cf_wind[rows, t], st.cf_pv[rows, t], vt)
            return l1 + (((wish - wl.to(wish.dtype)) / (P.M_MAX - P.M_MIN)) ** 2).mean()
        l2 = ((((wish - st.m_MeOH[rows, t]) / (P.M_MAX - P.M_MIN)) ** 2) * bt.keep1(rows, t)).mean()
        return l1 + l2

    def save_fn(u, v, suf=""):
        ys = dict(cum=yr.cum.cpu(), F=yr.F.cpu(), tot=yr.tot.cpu(), rows=tr.cpu()) if (yr is not None and a.head == "curve") else None
        torch.save(dict(model=pol.state_dict(), H=H, step=u, val_cost=v, init=a.init, futm=bool(a.A), eq=bool(a.eq), pm=(a.eq == "M"), w=a.w, headkind=a.head, info=pol.info, yr=ys), POUT / f"{tag}{suf}.pt")
        if critic is not None:
            torch.save(critic.state_dict(), COUT / f"{tag}{suf}_critic.pt")

    c10 = lambda v: v[0] + v[2] * 4.0 * P.C_UNS / 8760.0       # the same val cost with unserved priced at 10000 USD/MWh (as in the training loss)

    def val():
        pol.eval(); actor.ckpt = False
        tau_keep, actor.tau = actor.tau, None       # evaluation: hard minimum
        o = evaluate(st, actor, va)
        out = (o["cost_usd_t"].mean().item(), o["short_t"].mean().item(), o["uns_mwh"].mean().item(), o["cold"].mean().item())
        if a.year:      # selection by the ANNUAL score (seasonal month targets); the monthly numbers are printed for comparison
            from .eval2 import run as annual_run
            q = annual_run(st, actor, va, yr.share.double(), yr.rlo, yr.rhi)
            out = (q["cost_usd_t"].mean().item(), q["short_t"].mean().item(), q["uns_mwh"].mean().item(), q["cold"].mean().item(), q["empty_h"].mean().item(), out[0])
            print(f"   ANNUAL val seen designs: cost {out[0]:.2f} USD/t, shortage {out[1]:.1f} t/y, unserved {out[2]:.1f} MWh, cold starts {out[3]:.1f}, hours with an empty tank {out[4]:.1f} (monthly settlement: {out[5]:.2f} USD/t)"
                  f" | hours per year at the lowest load {q['bal_m_min_h'].mean():.0f}, at the highest {q['bal_m_max_h'].mean():.0f} | simulator corrections per year: power {q['bal_vpow'].mean():.2f}, tank {q['bal_vtank'].mean():.2f}", flush=True)
        actor.ckpt = True; pol.train(); actor.tau = tau_keep
        return out

    pol.train()
    log, t0, u0 = [], time.time(), 0
    gens = dict(gen=gen, dgen=dgen, ig=ig, **(dict(qg=qg) if a.joint else {}))

    def save_resume(u):
        rpath.parent.mkdir(exist_ok=True)
        o = dict(args=same, u=u, pol=pol.state_dict(), opt=opt.state_dict(), gens={k: g.get_state() for k, g in gens.items()}, cpu=torch.get_rng_state(),
                 cuda=torch.cuda.get_rng_state() if dev == "cuda" else None, log=log, best=best, best10=best10, yr=(yr.cum, yr.F, yr.tot) if yr is not None else None)
        if critic is not None:
            o.update(critic=critic.state_dict(), d=d, keep=keep)
        if anchor is not None:
            o.update(aopt=anchor["opt"].state_dict(), an=anchor["n"], abase=anchor["base"])
        torch.save(o, str(rpath) + ".tmp"); (rpath.parent / (rpath.name + ".tmp")).replace(rpath)

    if rs is not None:
        pol.load_state_dict(rs["pol"]); opt.load_state_dict(rs["opt"])
        for k, g in gens.items():
            g.set_state(rs["gens"][k].cpu())
        torch.set_rng_state(rs["cpu"].cpu())
        if dev == "cuda":
            torch.cuda.set_rng_state(rs["cuda"].cpu())
        if anchor is not None:
            anchor["opt"].load_state_dict(rs["aopt"]); anchor["n"], anchor["base"] = rs["an"], rs["abase"]
        log, best, best10, u0 = rs["log"], rs["best"], rs["best10"], rs["u"]
        pol.train(); print(f"{tag}: RESUMED after update {u0}, best val cost so far {best:.2f} USD/t", flush=True)
    else:
        v = val(); best = v[0]; save_fn(0, v[0]); best10 = c10(v); save_fn(0, v[0], "_b10k")
        print(f"{tag}: before, val seen designs, hard mode, monthly settlement: cost {v[0]:.2f} USD/t (unserved at 10000: {c10(v):.2f}), shortage {v[1]:.1f} t/y, unserved {v[2]:.1f} MWh, cold starts {v[3]:.1f}", flush=True)
    for u in range(u0 + 1, a.updates + 1):
        tic = time.time()
        if getattr(bt, "fc", None) is not None:
            bt.fc.draw()
        a.wim = 1.0 if not a.fade else min(1.0, max(0.0, (a.fade1 - u) / float(a.fade1 - a.fade0)))       # imitation weight: 1 until update 200, linearly to 0 at 300
        if a.head == "curve":       # soft minimum over the 41 loads, temperature lowered geometrically over the run
            actor.tau = a.tau0 * (a.tau1 / a.tau0) ** ((u - 1) / max(1, a.updates - 1))
        m = cost_update_critic(st, actor, critic, params, opt, tr, gen, a, imit_fn, yr)
        if a.head == "curve":
            m["g_curve"] = float(torch.sqrt(sum((p_.grad ** 2).sum() for p_ in pol.curve.parameters())))
            m["g_all"] = float(torch.sqrt(sum((p_.grad ** 2).sum() for p_ in params))); m["tau"] = actor.tau
        m["sec"] = time.time() - tic; m["u"] = u
        log.append(m)
        if u % a.print_every == 0 or u == 1:
            print(f"u {u} J {m['J']:.2f} USD/t (run {m['run']:.2f} uns {m['uns']:.2f} cold {m['cold']:.2f} short {m['short']:.2f}) sum of pieces {m['Jpieces']:.2f} imit {m['imit']:.5f} |g_cost| {m['g_cost']:.3g} |g_imit| {m['g_imit']:.3g} "
                  f"finite {m['finite']} traj norm median {m['traj_med']:.3g} max {m['traj_max']:.3g} | critic price at the piece ends: mean {m['price_mean']:.1f} 10 % {m['price_q10']:.1f} 90 % {m['price_q90']:.1f} USD/kg, at the upper limit {m['price_hi']:.3f}, near 0 {m['price_lo']:.3f} "
                  f"| mean lowest tank fill {m['minfill']:.3f} | "
                  + (f"v mean {m['v_mean']:.0f} USD/t, r mean {m['r_mean']:.3f}, production {m['prod_rate']:.3f} t/h, imitation weight {a.wim:.2f} | " if a.year else "")
                  + (f"curve head: share of the update's gradient {m['g_curve'] / max(m['g_all'], 1e-12):.3f}, soft-minimum temperature {m['tau']:.1f} USD | " if a.head == "curve" else "") + f"{m['sec']:.1f} s/update", flush=True)
        if anchor is not None:
            for _ in range(anchor["n"]):
                r_, t_ = q_rand(st, w_fit, 1024, qg)
                lq = pol.qp.loss(q_window(st, r_, t_), q_fut(st, r_, t_))
                anchor["opt"].zero_grad(set_to_none=True); lq.backward(); anchor["opt"].step()
            if u % 25 == 0:
                hq = q_held()
                if hq > 1.05 * anchor["base"] and anchor["n"] < 32:
                    anchor["n"] *= 2
                elif hq < 1.02 * anchor["base"] and anchor["n"] > 1:
                    anchor["n"] //= 2
                if u % a.eval_every == 0:
                    print(f"   prediction module: held-out loss {hq:.5f} ({hq / anchor['base'] - 1:+.1%} against the start), own-loss steps per update now {anchor['n']}", flush=True)
        if (u % a.eval_every == 0 or u == a.updates) and (pol.H or isinstance(pol, PolicyE)):
            with torch.no_grad():       # is the future input used? the same states with the future of ANOTHER sample
                rows_, t_ = bt.rand(tr, 2048, ig)
                o_ = [x for x in bt.obs(rows_, t_) if x is not None]
                pm = torch.randperm(len(rows_), device=dev)
                f_ = pol.packed if a.head == "curve" else pol
                y0, y1 = f_(*o_).float(), f_(*o_[:3], o_[3][pm]).float()
                if a.head == "curve":
                    k0, k1 = knot_prices(y0[:, PLAN * 4:]), knot_prices(y1[:, PLAN * 4:])
                    print(f"   future input shuffled between samples: curve prices change by {(k0 - k1).abs().mean().item():.3f} USD/kg on average (mean price {k0.mean().item():.1f})", flush=True)
                else:
                    print(f"   future input shuffled between samples: load of hour 1 changes by {(y0[:, 0, 1] - y1[:, 0, 1]).abs().mean().item():.1f} kg/h on average, electrolyser set point by {(y0[:, 0, 0] - y1[:, 0, 0]).abs().mean().item():.4f}", flush=True)
        if u % a.eval_every == 0 or u == a.updates:
            v = val(); log[-1]["val"] = v
            print(f"   val seen designs, hard mode, after {u} updates: cost {v[0]:.2f} USD/t (unserved at 10000: {c10(v):.2f}), shortage {v[1]:.1f} t/y, unserved {v[2]:.1f} MWh, cold starts {v[3]:.1f}" + ("  <- best" if v[0] < best else "") + ("  <- best at 10000" if c10(v) < best10 else ""), flush=True)
            if v[0] < best:
                best = v[0]; save_fn(u, v[0])
            if c10(v) < best10:
                best10 = c10(v); save_fn(u, v[0], "_b10k")
            save_fn(u, v[0], "_last")
            if a.year:
                save_fn(u, v[0], f"_u{u}")
        if u % a.refresh == 0 and u < a.updates and critic is None:
            pol.eval(); yr.refresh(mk_actor(pol, bt, yr)); pol.train()
        if u % a.refresh == 0 and u < a.updates and critic is not None:
            tic = time.time()
            pol.eval(); actor.ckpt = False
            if a.year:
                yr.refresh(mk_actor(pol, bt, yr))
            dn = make_data(st, fut, pol, bt, tr, a.n_new, dgen, futm=a.A, quiet=True, yr=yr)
            actor.ckpt = True; pol.train()
            dn = {k: v for k, v in dn.items() if k not in ("uns", "empty") and (need_uc or k != "Uc")}
            if a.year:
                dn["py"] = yr.P(dn["rows"], dn["tau"], dn["made"])
            yn, _ = mix(dn, a.w, a.uns_mult, a.year)
            cn = check(critic, st, dn, yn); log[-1]["critic_new"] = cn
            show(cn, f"new states of the policy after {u} updates, before the refresh")
            d = cat_data(d, dn, keep)
            if a.year:
                d["py"] = yr.P(d["rows"], d["tau"], d["made"])
            y, _ = mix(d, a.w, a.uns_mult, a.year)
            fit(critic, st, d, y, a.fit_steps // 3, 5e-4, a.seed + u, None, boot=False)
            print(f"   critic refreshed with {len(yn)} new states (warm start, {a.fit_steps // 3} steps), {time.time() - tic:.0f} s", flush=True)
        if a.resume and u % a.refresh == 0 and u < a.updates:
            save_resume(u)
    json.dump(log, open(POUT / f"{tag}_log.json", "w"))
    print(f"done {tag}: best val cost {best:.2f} USD/t, {time.time() - t0:.0f} s, mean {sum(x['sec'] for x in log) / len(log):.1f} s/update")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("--init", default="F0_tb72_600"); ap.add_argument("--tag", default=""); ap.add_argument("--w", type=float, default=1.0)
    ap.add_argument("--head", default="old", choices=["old", "load", "curve"]); ap.add_argument("--info", default=""); ap.add_argument("--eq", default=""); ap.add_argument("--joint", action="store_true"); ap.add_argument("--lr_new", type=float, default=3e-4); ap.add_argument("--label", default="teacher", choices=["teacher", "table"]); ap.add_argument("--fade0", type=int, default=200); ap.add_argument("--fade1", type=int, default=300)
    ap.add_argument("--tau0", type=float, default=40.0); ap.add_argument("--tau1", type=float, default=4.0)
    ap.add_argument("--A", action="store_true"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--n", type=int, default=1920); ap.add_argument("--n_new", type=int, default=384)
    ap.add_argument("--sb", type=int, default=96); ap.add_argument("--fit_steps", type=int, default=3000); ap.add_argument("--refresh", type=int, default=50)
    ap.add_argument("--updates", type=int, default=400); ap.add_argument("--B", type=int, default=64); ap.add_argument("--tb", type=int, default=72); ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--lam_v", type=float, default=100.0); ap.add_argument("--clip", type=float, default=1.0); ap.add_argument("--ctraj", type=float, default=0.0)
    ap.add_argument("--uns_mult", type=float, default=UNS_TRAIN); ap.add_argument("--eval_every", type=int, default=50); ap.add_argument("--print_every", type=int, default=5); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--tiny", action="store_true"); ap.add_argument("--year", action="store_true"); ap.add_argument("--fade", action="store_true"); ap.add_argument("--nocritic", action="store_true"); ap.add_argument("--vconst", action="store_true"); ap.add_argument("--resume", action="store_true"); ap.add_argument("--dev", default="cuda")
    a = ap.parse_args()
    if a.smoke:
        a.n, a.n_new, a.fit_steps, a.updates, a.refresh, a.eval_every, a.print_every, a.B = 96, 96, 300, min(a.updates, 5), 3, 5, 1, 32
    if a.tiny:      # code-path test on a CPU, a few states only; numbers mean nothing
        K_ORD, K_EXT, NCAND = 4, 2, 32
        a.smoke = True
        a.n, a.n_new, a.sb, a.fit_steps, a.updates, a.refresh, a.eval_every, a.print_every, a.B, a.dev = 4, 4, 4, 30, 2, 1, 2, 1, 4, "cpu"
    if a.cmd == "data":
        cmd_data(a)
    else:
        cmd_train(a)
