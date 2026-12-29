"""Closed loop: evaluation in hard mode (val, whole years, monthly settlement, r = 1.0) and the cost step in soft mode.

usage: python -m rl1.closed eval  --what rule|label|label_free|TAG [--fut pred|true|median|none] [--name NAME]
       python -m rl1.closed train --init TAG --tag TAG [--updates N] [--B 64] [--tb 0]
"""
import argparse
import json
import time

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from . import params as P
from .sim import Sim
from .store import Store
from .policy import Batcher, Policy, load_policy, imit_loss, pools, PLAN, OUT as POUT

EOUT = P.ROOT / "out" / "eval"
SUMS = ["c_run", "c_uns", "c_cold", "short_t", "P_uns", "n_up", "P_curt", "supply", "v_clip", "v_tank", "v_bat", "v_pow", "v_state", "m_MeOH", "P_PEM"]
H2_USD = P.C_SHORT / 1000.0 / P.GAMMA      # 25.5 USD per kg of hydrogen, priced as lost methanol
UNS_TRAIN = 10000.0 / P.C_UNS               # unserved power is charged at 10000 USD/MWh in the TRAINING loss only (reports keep 2000)


class Roll:
    """a batch of episodes: run rows, start hours t0, lengths (hours). Start state = label state of the hour before t0."""

    def __init__(self, st, rows, t0, length, hard, r=1.0, uns_free=False, n_rule="formula"):
        self.st, self.rows, self.t0, self.length, self.uns_free = st, rows, t0, length, uns_free
        caps = st.caps64[rows] if hard else st.caps[rows]
        self.dt = caps.dtype
        self.sim = Sim(caps, hard=hard, n_rule=n_rule)
        self.n = st.n[rows]
        tm = (t0 - 1) % self.n
        f = lambda x: x[rows, tm].to(self.dt)
        self.s = dict(E=f(st.E_bess), H=f(st.H_tank), m=f(st.m_MeOH), n_on=f(st.n_on), n_sb=f(st.n_sb), prod=torch.zeros(len(rows), device=st.dev, dtype=self.dt))
        self.H0 = self.s["H"]
        self.r = torch.full((len(rows),), r, device=st.dev, dtype=self.dt)
        z = torch.zeros(len(rows), device=st.dev, dtype=self.dt)
        self.acc = {k: z.clone() for k in SUMS}
        self.acc["short_months"] = z.clone()
        self.minfill = torch.ones_like(z)
        self.T = int(length.max())

    def t(self, k):
        return (self.t0 + k) % self.n

    def step(self, k, a):
        st, rows = self.st, self.rows
        t = self.t(k)
        active = k < self.length
        end = active & ((st.h_in_month[rows, t] + 1 >= st.m_len[rows, t]) | (k == self.length - 1))
        req = self.r * st.m_len[rows, t].to(self.dt)
        s2, i = self.sim.step(self.s, a.to(self.dt), st.cf_wind[rows, t].to(self.dt), st.cf_pv[rows, t].to(self.dt), end, req, uns_free=self.uns_free)
        self.s = {q: torch.where(active, s2[q], self.s[q]) for q in s2}
        w = active.to(self.dt)
        for q in SUMS:
            self.acc[q] = self.acc[q] + i[q] * w
        self.acc["short_months"] = self.acc["short_months"] + (i["short_t"] > 0.5).to(self.dt) * w
        self.minfill = torch.where(active, torch.minimum(self.minfill, (i["H_tank"] / self.sim.Ch).detach()), self.minfill)
        return i, active

    def detach(self):
        self.s = {q: v.detach() for q, v in self.s.items()}
        self.acc = {q: v.detach() for q, v in self.acc.items()}


# ---------------- actors ----------------
class LabelActor:
    def __init__(self, st):
        self.st = st

    def __call__(self, roll, k):
        return self.st.act[roll.rows, roll.t(k)]


class RuleActor:
    """Simple rule (written down in DECISIONS.md):
    m_MeOH = 250 + 1000 * tank fill; P_PEM = all power left after methanol synthesis; battery takes what is left / gives what is missing;
    every module that is not running is kept on standby. Tank-full curtailment and power shortage are handled by the hard mode."""

    def __init__(self, st):
        self.st = st

    def __call__(self, roll, k):
        st, rows, s = self.st, roll.rows, roll.s
        t = roll.t(k)
        Cw, Cpv, N, Cb, Ch = st.caps[rows].unbind(1)
        m = (P.M_MIN + (P.M_MAX - P.M_MIN) * (s["H"].float() / Ch)).clamp(s["m"].float() - P.RAMP, s["m"].float() + P.RAMP).clamp(P.M_MIN, P.M_MAX)
        left = st.cf_wind[rows, t] * Cw + st.cf_pv[rows, t] * Cpv - P.SP_MEOH * m
        pem = left.clamp(min=0).clamp(max=P.M_PEM * N)
        bat = ((left - pem) / (P.C_RATE * Cb)).clamp(-1, 1)
        return torch.stack([pem / (P.M_PEM * N), m, bat, torch.ones_like(m)], -1)


FC_REAL = True      # F24 policies on val runs: archived real forecasts (False: artificial ones, for the second column)


class PolicyActor:
    def __init__(self, policy, bt, fut="pred", ckpt=False):
        self.policy, self.bt, self.fut, self.ckpt = policy, bt, fut, ckpt
        self.mem, self.keep_mem = [], False       # detached inputs of every call (tb cost step)
        self.clip, self.stat = None, None         # optional: clip the state token to a range, count how often it is outside
        # DESIGN4 heads: yearly balance table (tonne price for the curve head), tonnes made before the roll started, soft-minimum
        # temperature (None = hard minimum), mask "the year's requirement is made: minimum load"
        self.yr, self.q0, self.tau, self.minload = None, None, None, None

    def _fn(self, obs):
        f = self.policy.packed if self.policy.headkind == "curve" else self.policy
        return f, (obs if obs[3] is not None else obs[:3])

    def _ctx(self, roll, k):
        if self.policy.headkind == "old":
            return None
        st, rows = self.bt.st, roll.rows
        t = roll.t(k)
        vt = None
        if self.policy.headkind == "curve":
            made = (roll.acc["m_MeOH"].detach() / 1000.0).float() + (0.0 if self.q0 is None else self.q0.float())
            vt = P.C_SHORT * self.yr.Pshort(st.caps[rows], roll.t0 + k, self.yr.req[rows] - made)
        return (roll.sim, roll.s, st.cf_wind[rows, t], st.cf_pv[rows, t], vt, self.minload)

    def _act(self, out, ctx):
        kind = self.policy.headkind
        if kind == "old":
            return out[:, 0]
        from .heads import dispatch, curve_wish, knot_prices
        sim, s, cfw, cfp, vt, ml = ctx
        if kind == "load":         # the policy's own load output, stretched by 5 % so that 250 and 1250 can be reached exactly
            x = (out[:, 0, 1] - P.M_MIN) / (P.M_MAX - P.M_MIN)
            wish = P.M_MIN + (P.M_MAX - P.M_MIN) * (1.05 * x - 0.025)
        else:
            wish = curve_wish(sim, s, knot_prices(out[:, PLAN * 4:]), cfw, cfp, vt, self.tau)[0]
        if ml is not None:
            wish = torch.where(ml, torch.full_like(wish, P.M_MIN), wish)
        return dispatch(sim, s, wish, cfw, cfp)

    def reset(self, roll):
        self.mem = []

    def detach(self):
        self.mem = []

    def replay(self, j):
        """first-hour action of call j again, from the stored inputs, with gradient to the parameters only"""
        obs, ctx = self.mem[j]
        f, args = self._fn(obs)
        return self._act(f(*args).float(), ctx)

    def __call__(self, roll, k):
        s = {q: v.float() for q, v in roll.s.items()}
        obs = self.bt.obs(roll.rows, roll.t(k), state=s, r=roll.r.float(), prod=s["prod"], fut=self.fut)
        if self.stat is not None:
            lo, hi = self.stat["lo"], self.stat["hi"]
            self.stat["below"] += (obs[1] < lo).float().sum(0); self.stat["above"] += (obs[1] > hi).float().sum(0); self.stat["n"] += obs[1].shape[0]
        if self.clip is not None:
            obs = (obs[0], torch.minimum(torch.maximum(obs[1], self.clip[0]), self.clip[1]), obs[2], obs[3])
        ctx = self._ctx(roll, k)
        if self.keep_mem:
            cd = None if ctx is None else (ctx[0], {q: v.detach() for q, v in ctx[1].items()}, ctx[2], ctx[3], ctx[4], ctx[5])
            self.mem.append((tuple(None if o is None else o.detach() for o in obs), cd))
        f, args = self._fn(obs)
        if self.ckpt:
            plan = checkpoint(lambda *q: f(*q), *args, use_reentrant=False)
        else:
            with torch.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
                plan = f(*args).float()
        self.plan = plan
        return self._act(plan, ctx)


# ---------------- evaluation ----------------
@torch.no_grad()
def evaluate(st, actor, rows, uns_free=False, series=False, n_rule="formula", chunk=0):
    """whole years, hard mode, r = 1.0, monthly settlement. Returns per-run metrics (and hourly series)."""
    t0 = torch.zeros_like(rows)
    roll = Roll(st, rows, t0, st.n[rows], hard=True, uns_free=uns_free, n_rule=n_rule)
    ser = {q: [] for q in ("m_MeOH", "H_tank", "P_PEM", "P_uns", "P_curt", "E_bess", "n_on", "n_sb", "n_up", "supply")} if series else None
    tic = time.time()
    for k in range(roll.T):
        i, _ = roll.step(k, actor(roll, k))
        if series:
            for q in ser:
                ser[q].append(i[q].float().cpu())
    sec = time.time() - tic
    a, n = roll.acc, st.n[rows].double()
    req_t = n * P.D_MEOH / 1000.0
    out = dict(rows=rows.cpu(), design=st.design[rows].cpu(), unseen=st.unseen[rows].cpu(), year_hours=n.cpu(),
               cost_usd_t=((a["c_run"] + a["c_uns"] + a["c_cold"] + P.C_SHORT * a["short_t"]) / req_t).cpu(),
               run_usd_t=(a["c_run"] / req_t).cpu(), uns_usd_t=(a["c_uns"] / req_t).cpu(), cold_usd_t=(a["c_cold"] / req_t).cpu(),
               short_usd_t=(P.C_SHORT * a["short_t"] / req_t).cpu(),
               short_t=(a["short_t"] * 8760.0 / n).cpu(), short_months=a["short_months"].cpu(), uns_mwh=(a["P_uns"] * 8760.0 / n).cpu(),
               cold=(a["n_up"] * 8760.0 / n).cpu(), curt_share=(a["P_curt"] / a["supply"]).cpu(), minfill=roll.minfill.cpu(),
               meoh_t=(a["m_MeOH"] / 1000.0).cpu(), fixed_usd_t=(st.fixed[rows] / 8760.0).cpu(),
               corr_tank=a["v_tank"].cpu(), corr_pow=a["v_pow"].cpu(), sec_per_year=sec / len(rows))
    if series:
        out["series"] = {q: torch.stack(v, 1) for q, v in ser.items()}
    return out


def summary(o, name=""):
    def line(msk, lab):
        f = lambda k: o[k][msk].double().mean().item()
        return (f"{name:28s} {lab:7s} cost {f('cost_usd_t'):8.2f} USD/t (running {f('run_usd_t'):.2f}, unserved {f('uns_usd_t'):.2f}, cold {f('cold_usd_t'):.2f}, shortage {f('short_usd_t'):.2f}) | "
                f"shortage {f('short_t'):7.1f} t/y, short months {f('short_months'):.2f} | unserved {f('uns_mwh'):6.1f} MWh | cold starts {f('cold'):6.1f} | "
                f"curtailed {f('curt_share'):.3f} | lowest tank fill {o['minfill'][msk].min().item():.3f}")
    un = o["unseen"]
    return "\n".join([line(~un, "seen25"), line(un, "unseen6"), line(un | ~un, "all31")]) + f"\n{'':28s} {o['sec_per_year']:.2f} s per simulated year"


def make_actor(st, what, fut, dev, smoke=False):
    if what in ("label", "label_free"):
        return LabelActor(st), None
    if what == "rule":
        return RuleActor(st), None
    if what.startswith("F2"):
        from .selector import load_selector
        return load_selector(st, what, dev, smoke), None
    pol = load_policy(what, dev).eval()
    pred = None
    if pol.H and fut in ("pred", "median"):
        from .forecast import Pred
        pred = Pred(st, pol.H, smoke)
    from .policy import PolicyA, BatcherA, PolicyE, BatcherE, PolicyM, BatcherM
    if pol.info == "T24":                       # DESIGN4 ceiling cells: the TRUE next 24 h of the run
        fut = "true"
    if pol.info == "F24":                       # forecast cells: archived real forecasts on val runs, artificial ones elsewhere
        fut = "fc"
    if isinstance(pol, PolicyM):
        act = PolicyActor(pol, BatcherM(st), "none")
    elif isinstance(pol, PolicyE):
        act = PolicyActor(pol, BatcherE(st, mode="fc" if pol.info == "F24" else "true"), "none")
    else:
        act = PolicyActor(pol, (BatcherA if isinstance(pol, PolicyA) else Batcher)(st, pol.H, pred), fut if pol.H else "none")
    if pol.info == "F24":
        from .fcst import Fc
        act.bt.fc = Fc(st, "art", seed=123); act.bt.fc.prepare(torch.arange(st.n.shape[0], device=st.dev))
        if FC_REAL:
            act.bt.fc_real = Fc(st, "real")
    if getattr(pol, "yr_state", None) is not None:
        from .critic import Year
        y = pol.yr_state
        act.yr = Year.from_state(st, y)
    return act, pol


def cmd_eval(a):
    dev = "cuda"
    st = Store(dev)
    rows = torch.nonzero(st.is_val).flatten()
    if a.smoke:
        rows = rows[::8]
    actor, _ = make_actor(st, a.what, a.fut, dev, a.smoke)
    o = evaluate(st, actor, rows, uns_free=(a.what == "label_free"), series=True)
    name = a.name or (a.what + ("" if a.what in ("label", "label_free", "rule") or a.what.startswith("F2") else "__" + a.fut))
    EOUT.mkdir(parents=True, exist_ok=True)
    torch.save(o, EOUT / f"{name}.pt")
    print(summary(o, name), flush=True)


# ---------------- cost step (soft mode) ----------------
def episode_loss(roll, lam_v):
    """USD per required tonne, per episode [B], and its parts"""
    a = roll.acc
    req = roll.r * roll.length.to(roll.dt)
    tank = H2_USD * (roll.H0 - roll.s["H"]).clamp(min=0)
    parts = dict(run=a["c_run"] / req, uns=UNS_TRAIN * a["c_uns"] / req, cold=a["c_cold"] / req, short=P.C_SHORT * a["short_t"] / req, tank=tank / req,
                 viol=lam_v * (a["v_clip"] + a["v_tank"] + a["v_bat"] + a["v_pow"] + a["v_state"]) / roll.length.to(roll.dt))
    return sum(parts.values()), parts


def sample_months(st, pool, B, gen):
    rows = pool[torch.randint(len(pool), (B,), generator=gen, device=st.dev)]
    mo = torch.randint(12, (B,), generator=gen, device=st.dev)
    return rows, st.m_start[rows, mo], st.m_hours[rows, mo].long()


def grad_vec(params):
    return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten() for p in params])


def cost_update(st, actor, params, opt, tr, gen, a, imit_fn):
    """one update: gradient of the closed-loop cost + imitation gradient scaled to the same norm"""
    rows, t0, length = sample_months(st, tr, a.B, gen)
    opt.zero_grad(set_to_none=True)
    if a.tb:
        with torch.no_grad():                         # which episodes end short (for the per-hour shortage charge in the pieces)
            r0 = Roll(st, rows, t0, length, hard=False)
            if hasattr(actor, "reset"): actor.reset(r0)
            for k in range(r0.T):
                r0.step(k, actor(r0, k))
            z = (r0.acc["short_t"] > 0).float()
    roll = Roll(st, rows, t0, length, hard=False)
    if hasattr(actor, "reset"): actor.reset(roll)
    if not a.tb:
        for k in range(roll.T):
            roll.step(k, actor(roll, k))
        J, parts = episode_loss(roll, a.lam_v)
        J.mean().backward()
    else:
        req = roll.r * length.float()
        prev = {q: torch.zeros_like(v) for q, v in roll.acc.items()}
        for k in range(roll.T):
            roll.step(k, actor(roll, k))
            if (k + 1) % a.tb == 0 or k == roll.T - 1:
                d = {q: roll.acc[q] - prev[q] for q in roll.acc}
                piece = (d["c_run"] + UNS_TRAIN * d["c_uns"] + d["c_cold"] - z * P.C_SHORT * d["m_MeOH"] / 1000.0) / req \
                    + a.lam_v * (d["v_clip"] + d["v_tank"] + d["v_bat"] + d["v_pow"] + d["v_state"]) / length.float()
                if k == roll.T - 1:
                    piece = piece + H2_USD * (roll.H0 - roll.s["H"]).clamp(min=0) / req
                piece.mean().backward()
                roll.detach()
                if hasattr(actor, "detach"): actor.detach()
                prev = {q: v.clone() for q, v in roll.acc.items()}
        with torch.no_grad():
            J, parts = episode_loss(roll, a.lam_v)
    g_cost = grad_vec(params)
    opt.zero_grad(set_to_none=True)
    l_im = imit_fn()
    l_im.backward()
    g_im = grad_vec(params)
    nc, ni = g_cost.norm(), g_im.norm()
    ok = torch.isfinite(nc) & torch.isfinite(ni)
    g = g_cost + g_im * (nc / ni.clamp(min=1e-12)) if ok else g_im
    g = g * (a.clip / g.norm().clamp(min=a.clip))
    off = 0
    for p in params:
        p.grad = g[off:off + p.numel()].view_as(p).clone(); off += p.numel()
    opt.step()
    return dict(J=J.mean().item(), imit=l_im.item(), g_cost=nc.item(), g_imit=ni.item(), finite=bool(ok),
                **{q: v.mean().item() for q, v in parts.items()}, minfill=roll.minfill.mean().item())


TANK_USD = 0.5 * H2_USD                    # 12.75 USD/kg inside a piece (tb cost step)


def cost_update_tb(st, actor, params, opt, tr, gen, a, imit_fn):
    """Cost step with back-propagation through a.tb-hour pieces of a month that is rolled out in full (state detached between pieces).
    Piece loss per month = running + unserved (10000 USD/MWh) + cold starts + 5000 * [max(0, D_end) - max(0, D_start)]
    + 12.75 USD/kg * (tank at start - tank at end), per required tonne of the month; D = pro-rata requirement so far - production so far.
    Clipping per trajectory: the gradient of a month's piece loss with respect to its own executed actions (total derivative through the
    simulator and the later policy calls) is clipped to a common maximum norm; the parameter gradient is then built from the clipped
    action gradients (second, short pass). Then the usual merge with the imitation gradient and the global clip."""
    rows, t0, length = sample_months(st, tr, a.B, gen)
    opt.zero_grad(set_to_none=True)
    roll = Roll(st, rows, t0, length, hard=False)
    actor.reset(roll); actor.keep_mem = True
    B = len(rows)
    req = roll.r * length.float()
    lenf = length.float()
    prev = {q: v.clone() for q, v in roll.acc.items()}
    D0, H0 = torch.zeros_like(req), roll.s["H"]
    acts, norms, Jp = [], [], torch.zeros_like(req)
    for k in range(roll.T):
        act = actor(roll, k)
        acts.append(act)
        roll.step(k, act)
        if (k + 1) % a.tb == 0 or k == roll.T - 1:
            d = {q: roll.acc[q] - prev[q] for q in roll.acc}
            hours = torch.minimum(torch.full_like(lenf, k + 1.0), lenf)
            D1 = roll.r * hours - roll.acc["m_MeOH"] / 1000.0
            piece = (d["c_run"] + a.uns_mult * d["c_uns"] + d["c_cold"] + P.C_SHORT * (D1.clamp(min=0) - D0.clamp(min=0))
                     + TANK_USD * (H0 - roll.s["H"])) / req + a.lam_v * (d["v_clip"] + d["v_tank"] + d["v_bat"] + d["v_pow"] + d["v_state"]) / lenf
            delta = torch.autograd.grad(piece.sum(), acts, allow_unused=True)
            delta = [torch.zeros_like(acts[0]) if x is None else torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0) for x in delta]
            nrm = torch.sqrt(sum((x ** 2).sum(1) for x in delta))                       # [B] per trajectory
            cap = a.ctraj if a.ctraj > 0 else nrm.median().clamp(min=1e-8)
            scale = (cap / nrm.clamp(min=1e-12)).clamp(max=1.0)
            for j, x in enumerate(delta):
                ((scale[:, None] * x).detach() * actor.replay(j)).sum().div(B).backward()
            norms.append(nrm.detach()); Jp += piece.detach()
            roll.detach(); actor.detach(); acts = []
            prev = {q: v.clone() for q, v in roll.acc.items()}
            D0, H0 = D1.detach(), roll.s["H"]
    actor.keep_mem = False
    g_cost = grad_vec(params)
    opt.zero_grad(set_to_none=True)
    l_im = imit_fn()
    l_im.backward()
    g_im = grad_vec(params)
    nc, ni = g_cost.norm(), g_im.norm()
    ok = torch.isfinite(nc) & torch.isfinite(ni)
    if a.no_imit:                                   # cost gradient alone; the imitation loss is only logged
        g = g_cost if torch.isfinite(nc) else torch.zeros_like(g_cost)
    else:
        g = g_cost + g_im * (nc / ni.clamp(min=1e-12)) if ok else g_im
    g = g * (a.clip / g.norm().clamp(min=a.clip))
    off = 0
    for p in params:
        p.grad = g[off:off + p.numel()].view_as(p).clone(); off += p.numel()
    opt.step()
    with torch.no_grad():
        J, parts = episode_loss(roll, a.lam_v)
    nr = torch.cat(norms)
    return dict(J=J.mean().item(), Jpieces=Jp.mean().item(), imit=l_im.item(), g_cost=nc.item(), g_imit=ni.item(), finite=bool(ok),
                traj_med=nr.median().item(), traj_q95=nr.quantile(0.95).item(), traj_max=nr.max().item(),
                **{q: v.mean().item() for q, v in parts.items()}, minfill=roll.minfill.mean().item())


def cost_loop(st, actor, module, params, tr, va, a, tag, imit_fn, save_fn):
    """shared by F1 / F0 (policy trained) and F2 (selector trained)"""
    dev = st.dev
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    opt = torch.optim.Adam(params, lr=a.lr)
    log, best, t0 = [], 1e18, time.time()

    def val():
        module.eval()
        if hasattr(actor, "ckpt"): actor.ckpt = False
        o = evaluate(st, actor, va)
        if hasattr(actor, "ckpt"): actor.ckpt = True
        module.train()
        return o["cost_usd_t"].mean().item(), o["short_t"].mean().item(), o["uns_mwh"].mean().item(), o["cold"].mean().item()

    v = val(); best = v[0]; save_fn(0, v[0]); best10 = v[0] + v[2] * 4.0 * P.C_UNS / 8760.0
    if getattr(a, "keep_last", False): save_fn(0, v[0], "_b10k")
    print(f"{tag}: before the cost step, val seen designs, hard mode: cost {v[0]:.2f} USD/t, shortage {v[1]:.1f} t/y, unserved {v[2]:.1f} MWh, cold starts {v[3]:.1f}", flush=True)
    for u in range(1, a.updates + 1):
        tic = time.time()
        m = (cost_update_tb if a.tb else cost_update)(st, actor, params, opt, tr, gen, a, imit_fn)
        m["sec"] = time.time() - tic; m["u"] = u
        log.append(m)
        if u % a.print_every == 0 or u == 1:
            print(f"u {u} J {m['J']:.2f} USD/t (run {m['run']:.2f} uns {m['uns']:.2f} cold {m['cold']:.2f} short {m['short']:.2f} tank {m['tank']:.2f} viol {m['viol']:.2f}) "
                  f"imit {m['imit']:.5f} |g_cost| {m['g_cost']:.3g} |g_imit| {m['g_imit']:.3g} finite {m['finite']} "
                  + (f"per-trajectory norm median {m['traj_med']:.3g} q95 {m['traj_q95']:.3g} max {m['traj_max']:.3g} sum of pieces {m['Jpieces']:.2f} " if 'traj_med' in m else "")
                  + f"{m['sec']:.1f} s/update", flush=True)
        if u % a.eval_every == 0 or u == a.updates:
            v = val()
            log[-1]["val"] = v
            print(f"   val seen designs, hard mode, after {u} updates: cost {v[0]:.2f} USD/t, shortage {v[1]:.1f} t/y, unserved {v[2]:.1f} MWh, cold starts {v[3]:.1f}"
                  + ("  <- best" if v[0] < best else ""), flush=True)
            if v[0] < best:
                best = v[0]; save_fn(u, v[0])
            if getattr(a, "keep_last", False):         # extra checkpoints: the latest, and the best with unserved priced at 10000 USD/MWh
                c10 = v[0] + v[2] * 4.0 * P.C_UNS / 8760.0
                save_fn(u, v[0], "_last")
                if c10 < best10:
                    best10 = c10; save_fn(u, v[0], "_b10k")
    json.dump(log, open(POUT / f"{tag}_log.json", "w"))
    print(f"done {tag}: best val cost {best:.2f} USD/t, {time.time() - t0:.0f} s, mean {sum(x['sec'] for x in log) / len(log):.1f} s/update")


def cmd_train(a):
    dev = "cuda"
    torch.manual_seed(0)
    st = Store(dev)
    init = a.init + ("_smoke" if a.smoke else "")
    tag = a.tag + ("_smoke" if a.smoke else "")
    pol = load_policy(init, dev).train()
    pred = None
    if pol.H:
        from .forecast import Pred
        pred = Pred(st, pol.H, a.smoke)
    bt = Batcher(st, pol.H, pred)
    tr, va_seen, _ = pools(st, pred)
    if a.smoke:
        va_seen = va_seen[::10]
    if a.cost_fut == "true":
        assert "truefuture_reference" in tag, "the cost step may see the true future only in a run named as a reference"
    actor = PolicyActor(pol, bt, a.cost_fut if pol.H else "none", ckpt=True)      # cost batch and validation: predicted quantiles unless --cost_fut true (reference run only)
    params = [p for p in pol.parameters()]
    ig = torch.Generator(device=dev).manual_seed(5 + a.seed)

    def imit_fn():
        rows, t = bt.rand(tr, 1024, ig)
        return imit_loss(pol(*bt.obs(rows, t, fut=a.imit_fut)), bt.target(rows, t), bt.keep1(rows, t))[0]    # label states; future: auto = predicted quantiles if the policy has a future, true = true future

    def save_fn(u, v, suf=""):
        torch.save(dict(model=pol.state_dict(), H=pol.H, step=u, val_cost=v, init=init), POUT / f"{tag}{suf}.pt")

    print(f"{tag}: cost step from {init}; B {a.B} months per update, back-propagation through {'the whole month' if not a.tb else str(a.tb) + '-h pieces'}", flush=True)
    cost_loop(st, actor, pol, params, tr, va_seen, a, tag, imit_fn, save_fn)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("--what", default="rule"); ap.add_argument("--fut", default="pred"); ap.add_argument("--name", default="")
    ap.add_argument("--init", default=""); ap.add_argument("--tag", default=""); ap.add_argument("--updates", type=int, default=300)
    ap.add_argument("--B", type=int, default=64); ap.add_argument("--tb", type=int, default=0); ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--lam_v", type=float, default=100.0); ap.add_argument("--clip", type=float, default=1.0); ap.add_argument("--ctraj", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--imit_fut", default="auto"); ap.add_argument("--cost_fut", default="pred"); ap.add_argument("--no_imit", action="store_true"); ap.add_argument("--keep_last", action="store_true"); ap.add_argument("--uns_mult", type=float, default=UNS_TRAIN); ap.add_argument("--eval_every", type=int, default=50); ap.add_argument("--print_every", type=int, default=5); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.cmd == "eval":
        cmd_eval(a)
    else:
        if a.smoke:
            a.updates, a.eval_every, a.print_every, a.B = min(a.updates, 4), 4, 1, min(a.B, 32)
        cmd_train(a)
