"""Group "standard RL": PPO, SAC, TD3+BC in the hard-mode simulator. Train weather years and the 25 seen designs only.
Episode = one calendar month, start state from the label of the hour before, r = 1.0.
Hourly reward (USD) = -(running + 2000*unserved MWh + cold starts) - 5000 * change of max(0, D), D = pro-rata requirement so far - production so far;
at the month end + 12.75 USD/kg * (tank at end - tank at start). Rewards are divided by 1000 inside the learners. Discount 0.998 per hour.
Actor = the same network, inputs and 4 actions as the imitation policies (first hour of the plan head). Model selection: closed-loop hard-mode
cost on val, seen designs.

usage: python -m rl1.rlstd --algo ppo|sac|td3bc --ver B0|B24 [--init TAG] --tag TAG [--hours 3] [--lr X] [--smoke]
"""
import argparse, copy, json, math, time
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import params as P
from .sim import Sim
from .store import Store, PAST, D0
from .policy import Batcher, Policy, load_policy, pools, squash, norm_act, HOR, SF, OUT as POUT
from .closed import PolicyActor, evaluate, TANK_USD

RS = 1e-3          # reward scale
GAMMA = 0.998


class MonthEnv:
    def __init__(self, st, bt, pool, N, gen, fut):
        self.st, self.bt, self.pool, self.N, self.gen, self.fut = st, bt, pool, N, gen, fut
        dev = st.dev
        self.rows = torch.zeros(N, dtype=torch.long, device=dev); self.t0 = self.rows.clone(); self.length = self.rows.clone(); self.k = self.rows.clone()
        z = torch.zeros(N, device=dev, dtype=torch.double)
        self.s = dict(E=z.clone(), H=z.clone(), m=z.clone(), n_on=z.clone(), n_sb=z.clone(), prod=z.clone())
        self.H0, self.Dp, self.cost = z.clone(), z.clone(), z.clone()
        self.ep_cost, self.steps = [], 0
        self.reset(torch.ones(N, dtype=torch.bool, device=dev))

    def reset(self, m):
        st, n = self.st, int(m.sum())
        if n == 0:
            return
        rows = self.pool[torch.randint(len(self.pool), (n,), generator=self.gen, device=st.dev)]
        mo = torch.randint(12, (n,), generator=self.gen, device=st.dev)
        t0 = st.m_start[rows, mo]
        self.rows[m], self.t0[m], self.length[m], self.k[m] = rows, t0, st.m_hours[rows, mo].long(), 0
        tm = (t0 - 1) % st.n[rows]
        for q, src in (("E", st.E_bess), ("H", st.H_tank), ("m", st.m_MeOH), ("n_on", st.n_on), ("n_sb", st.n_sb)):
            self.s[q][m] = src[rows, tm].double()
        self.s["prod"][m] = 0; self.H0[m] = self.s["H"][m]; self.Dp[m] = 0; self.cost[m] = 0
        self.sim = Sim(st.caps64[self.rows], hard=True)

    def t(self):
        return (self.t0 + self.k) % self.st.n[self.rows]

    def obs(self):
        s = {q: v.float() for q, v in self.s.items()}
        return self.bt.obs(self.rows, self.t(), state=s, r=torch.ones(self.N, device=self.st.dev), prod=s["prod"], fut=self.fut)

    def step(self, a):
        st, t = self.st, self.t()
        self.s, i = self.sim.step(self.s, a.double(), st.cf_wind[self.rows, t].double(), st.cf_pv[self.rows, t].double())
        self.k = self.k + 1
        D = self.k.double() - self.s["prod"]
        c = i["c_run"] + i["c_uns"] + i["c_cold"] + P.C_SHORT * (D.clamp(min=0) - self.Dp.clamp(min=0))
        self.cost += c; self.Dp = D
        done = self.k >= self.length
        rew = -c + done * TANK_USD * (self.s["H"] - self.H0)
        if done.any():
            self.ep_cost += (self.cost[done] / self.length[done]).tolist()      # true monthly cost, USD per required tonne
            self.reset(done)
        self.steps += self.N
        return (rew * RS).float(), done


def flat(obs, d0):
    caps, sf, past, fut = obs
    x = [caps / d0 - 1, sf, past.flatten(1)]
    if fut is not None:
        x.append(fut.flatten(1))
    return torch.cat(x, -1)


def mlp(i, o, h=512):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


def to_env(an):
    """actions in 0..1 -> simulator units"""
    return torch.stack([an[..., 0], P.M_MIN + (P.M_MAX - P.M_MIN) * an[..., 1], 2 * an[..., 2] - 1, an[..., 3]], -1)


class Run:
    """shared: data, env, actor network, val selection, logging"""

    def __init__(self, a):
        self.a, dev = a, "cuda"
        torch.manual_seed(a.seed)
        self.st = st = Store(dev)
        H = HOR[a.ver]
        self.pred = None
        if H:
            from .forecast import Pred
            self.pred = Pred(st, H, a.smoke)
        self.bt = Batcher(st, H, self.pred)
        self.tr, va_seen, _ = pools(st, self.pred)
        self.va = va_seen[::10] if a.smoke else va_seen
        self.fut = "pred" if H else "none"
        self.gen = torch.Generator(device=dev).manual_seed(a.seed)
        self.env = MonthEnv(st, self.bt, self.tr, a.N, self.gen, self.fut)
        self.pol = Policy(H).to(dev)
        if a.init:
            self.pol.load_state_dict(torch.load(POUT / f"{a.init}.pt", map_location=dev)["model"])
        self.d0 = self.pol.d0
        self.fdim = 5 + SF + PAST * 4 + (self.pol.nb * 36 if H else 0)
        self.tag = a.tag + ("_smoke" if a.smoke else "")
        self.log, self.best, self.t0, self.next_eval = [], 1e18, time.time(), 0.0
        print(f"{self.tag}: {a.algo} ver {a.ver} init {a.init or 'scratch'} lr {a.lr} envs {a.N} budget {a.hours} h | train runs {len(self.tr)} val runs {len(self.va)}", flush=True)

    def wall(self):
        return time.time() - self.t0

    def maybe_eval(self, extra, force=False):
        if not force and self.wall() < self.next_eval:
            return
        tic = time.time()
        self.pol.eval()
        o = evaluate(self.st, PolicyActor(self.pol, self.bt, self.fut), self.va)
        self.pol.train()
        v = o["cost_usd_t"].mean().item()
        ep = self.env.ep_cost[-2000:]
        rec = dict(env_steps=self.env.steps, wall_h=self.wall() / 3600, val_cost=v, val_short=o["short_t"].mean().item(), val_uns=o["uns_mwh"].mean().item(),
                   val_cold=o["cold"].mean().item(), train_month_cost=sum(ep) / max(1, len(ep)), **extra)
        self.log.append(rec)
        best = v < self.best
        if best:
            self.best = v
            torch.save(dict(model=self.pol.state_dict(), H=self.pol.H, step=self.env.steps, val_cost=v, init=self.a.init, algo=self.a.algo), POUT / f"{self.tag}.pt")
        print(f"steps {self.env.steps / 1e6:.2f} M  {self.wall() / 3600:.2f} h | val seen, hard: cost {v:.2f} USD/t shortage {rec['val_short']:.1f} t/y unserved {rec['val_uns']:.1f} MWh cold {rec['val_cold']:.1f}"
              f" | train months (with exploration) {rec['train_month_cost']:.1f} USD/t | " + " ".join(f"{k} {x:.4g}" for k, x in extra.items()) + ("  <- best" if best else ""), flush=True)
        json.dump(self.log, open(POUT / f"{self.tag}_log.json", "w"))
        self.t0 += time.time() - tic                       # evaluation time is not counted as training time
        self.next_eval = self.wall() + self.a.eval_min * 60

    def over(self):
        return self.wall() > self.a.hours * 3600


def ppo(a):
    R = Run(a); env, pol, dev = R.env, R.pol, "cuda"
    critic = mlp(R.fdim, 1).to(dev)
    logstd = nn.Parameter(torch.full((4,), math.log(0.2 if a.init else 0.5), device=dev))
    opt = torch.optim.Adam([dict(params=pol.parameters(), lr=a.lr), dict(params=[logstd], lr=3e-4), dict(params=critic.parameters(), lr=1e-3)])
    T, N, it = a.T, a.N, 0
    R.maybe_eval({}, force=True)
    while not R.over():
        it += 1
        buf = dict(obs=[], u=[], logp=[], v=[], rew=[], done=[])
        for _ in range(T):
            obs = env.obs()
            with torch.no_grad():
                mu = pol.raw(*obs)[:, 0]; v = critic(flat(obs, R.d0))[:, 0]
                u = mu + logstd.exp() * torch.randn_like(mu)
                logp = (-0.5 * ((u - mu) / logstd.exp()) ** 2 - logstd).sum(-1)
            rew, done = env.step(squash(u))
            for k, x in zip(buf, (obs, u, logp, v, rew, done)): buf[k].append(x)
        with torch.no_grad():
            last = critic(flat(env.obs(), R.d0))[:, 0]
            adv, g = torch.zeros(T, N, device=dev), torch.zeros(N, device=dev)
            vs = torch.stack(buf["v"]); rw = torch.stack(buf["rew"]); dn = torch.stack(buf["done"]).float()
            for t in reversed(range(T)):
                nv = last if t == T - 1 else vs[t + 1]
                delta = rw[t] + GAMMA * nv * (1 - dn[t]) - vs[t]
                g = delta + GAMMA * 0.95 * (1 - dn[t]) * g
                adv[t] = g
            ret = (adv + vs).flatten(); adv = adv.flatten()
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        cat = lambda j: None if buf["obs"][0][j] is None else torch.cat([o[j] for o in buf["obs"]])
        O = [cat(j) for j in range(4)]
        U, LP = torch.cat(buf["u"]), torch.cat(buf["logp"])
        warm = bool(a.init) and it <= a.warm                # value function first when starting from imitation weights
        for _ in range(a.epochs):
            perm = torch.randperm(T * N, device=dev)
            for mb in perm.split(a.mb):
                ob = tuple(None if x is None else x[mb] for x in O)
                v = critic(flat(ob, R.d0))[:, 0]
                lv = F.smooth_l1_loss(v, ret[mb])
                if warm:
                    loss = lv
                else:
                    mu = pol.raw(*ob)[:, 0]
                    lp = (-0.5 * ((U[mb] - mu) / logstd.exp()) ** 2 - logstd).sum(-1)
                    ratio = (lp - LP[mb]).exp()
                    lpi = -torch.minimum(ratio * adv[mb], ratio.clamp(1 - 0.2, 1 + 0.2) * adv[mb]).mean()
                    loss = lpi + 0.5 * lv
                opt.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(list(pol.parameters()) + list(critic.parameters()), 0.5); opt.step()
        R.maybe_eval(dict(iter=it, v_loss=lv.item(), std=logstd.exp().mean().item(), reward_per_h=rw.mean().item() / RS))
    R.maybe_eval(dict(iter=it), force=True)
    print(f"done {R.tag}: best val cost {R.best:.2f} USD/t, {env.steps / 1e6:.1f} M env steps, {R.wall() / 3600:.2f} h training")


class Buffer:
    def __init__(self, cap, fdim, dev):
        self.o = torch.zeros(cap, fdim, device=dev); self.o2 = torch.zeros(cap, fdim, device=dev)
        self.a = torch.zeros(cap, 4, device=dev); self.r = torch.zeros(cap, device=dev); self.d = torch.zeros(cap, device=dev)
        self.cap, self.n, self.i = cap, 0, 0

    def add(self, o, a, r, d, o2):
        idx = (self.i + torch.arange(len(r), device=r.device)) % self.cap
        self.o[idx], self.a[idx], self.r[idx], self.d[idx], self.o2[idx] = o, a, r, d.float(), o2
        self.i = (self.i + len(r)) % self.cap; self.n = min(self.cap, self.n + len(r))

    def sample(self, B):
        idx = torch.randint(self.n, (B,), device=self.r.device)
        return self.o[idx], self.a[idx], self.r[idx], self.d[idx], self.o2[idx]


def raw_obs(obs):
    """policy inputs as one flat tensor (caps not normalised), and back"""
    caps, sf, past, fut = obs
    return torch.cat([caps, sf, past.flatten(1)] + ([] if fut is None else [fut.flatten(1)]), -1)


def unflat(x, nb):
    caps, sf, past = x[:, :5], x[:, 5:5 + SF], x[:, 5 + SF:5 + SF + PAST * 4].reshape(-1, PAST, 4)
    fut = x[:, 5 + SF + PAST * 4:].reshape(-1, nb, 36) if nb else None
    return caps, sf, past, fut


def offpolicy(a):
    """SAC and TD3+BC. Critics are MLPs on the flattened inputs; actions for the critics are scaled to 0..1."""
    R = Run(a); env, pol, dev, sac = R.env, R.pol, "cuda", a.algo == "sac"
    nb = pol.nb
    qf = lambda x, an: torch.cat([flat(unflat(x, nb), R.d0), an], -1)
    q1, q2 = mlp(R.fdim + 4, 1).to(dev), mlp(R.fdim + 4, 1).to(dev)
    q1t, q2t = copy.deepcopy(q1), copy.deepcopy(q2)
    qopt = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=3e-4)
    popt = torch.optim.Adam(pol.parameters(), lr=a.lr)
    buf = Buffer(a.buffer, R.fdim, dev)
    sc = torch.tensor([0.5, 0.5, 1.0, 0.5], device=dev)        # sigmoid(u) = (tanh(u/2)+1)/2: keeps the imitation weights' meaning
    if sac:
        stdnet = mlp(R.fdim, 4, 256).to(dev)
        nn.init.zeros_(stdnet[-1].weight); nn.init.constant_(stdnet[-1].bias, -2.0 if a.init else -0.7)
        sopt = torch.optim.Adam(stdnet.parameters(), lr=3e-4)
        log_alpha = torch.tensor(math.log(0.01 if a.init else 0.1), device=dev, requires_grad=True)
        aopt = torch.optim.Adam([log_alpha], lr=3e-4)

        def act(x, det=False):
            ob = unflat(x, nb)
            z = pol.raw(*ob)[:, 0] * sc
            ls = stdnet(flat(ob, R.d0)).clamp(-5, 1)
            e = z if det else z + ls.exp() * torch.randn_like(z)
            t = torch.tanh(e)
            lp = (-0.5 * ((e - z) / ls.exp()) ** 2 - ls - 0.5 * math.log(2 * math.pi)).sum(-1) - torch.log(1 - t ** 2 + 1e-6).sum(-1)
            an = torch.stack([(t[:, 0] + 1) / 2, (t[:, 1] + 1) / 2, (t[:, 2] + 1) / 2, (t[:, 3] + 1) / 2], -1)
            return an, lp
    else:
        polt = copy.deepcopy(pol)
        ig = torch.Generator(device=dev).manual_seed(7)
        act = lambda x, net=None: norm_act((net or pol)(*unflat(x, nb))[:, 0])
    upd, info = 0, {}
    R.maybe_eval({}, force=True)
    o = raw_obs(env.obs())
    while not R.over():
        with torch.no_grad():
            if buf.n < a.start and not a.init:
                an = torch.rand(a.N, 4, device=dev)
            elif sac:
                an, _ = act(o)
            else:
                an = (act(o) + 0.1 * torch.randn(a.N, 4, device=dev)).clamp(0, 1)
        rew, done = env.step(to_env(an))
        o2 = raw_obs(env.obs())
        buf.add(o, an, rew, done, o2)       # after a month end o2 is the first hour of a new month; it is masked by `done`
        o = o2
        if buf.n < a.start:
            continue
        upd += 1
        x, ab, r, d, x2 = buf.sample(a.bs)
        with torch.no_grad():
            if sac:
                a2, lp2 = act(x2)
                tq = torch.minimum(q1t(qf(x2, a2)), q2t(qf(x2, a2)))[:, 0] - log_alpha.exp() * lp2
            else:
                a2 = (act(x2, polt) + (0.1 * torch.randn_like(ab)).clamp(-0.25, 0.25)).clamp(0, 1)
                tq = torch.minimum(q1t(qf(x2, a2)), q2t(qf(x2, a2)))[:, 0]
            y = r + GAMMA * (1 - d) * tq
        lq = F.mse_loss(q1(qf(x, ab))[:, 0], y) + F.mse_loss(q2(qf(x, ab))[:, 0], y)
        qopt.zero_grad(set_to_none=True); lq.backward(); qopt.step()
        if upd > a.warm_updates and (sac or upd % 2 == 0):
            if sac:
                an_pi, lp = act(x)
                qpi = torch.minimum(q1(qf(x, an_pi)), q2(qf(x, an_pi)))[:, 0]
                lpi = (log_alpha.exp().detach() * lp - qpi).mean()
                popt.zero_grad(set_to_none=True); sopt.zero_grad(set_to_none=True); lpi.backward()
                nn.utils.clip_grad_norm_(pol.parameters(), 1.0); popt.step(); sopt.step()
                la = -(log_alpha * (lp.detach().mean() + (-4.0)))
                aopt.zero_grad(set_to_none=True); la.backward(); aopt.step()
                info = dict(alpha=log_alpha.exp().item(), entropy=-lp.mean().item())
            else:
                qpi = q1(qf(x, act(x)))[:, 0]
                rows, t = R.bt.rand(R.tr, a.bs, ig)
                bc = F.mse_loss(norm_act(pol(*R.bt.obs(rows, t))[:, 0]), norm_act(R.bt.target(rows, t)[:, 0]), reduction="none").mean(-1)
                bc = (bc * R.bt.keep1(rows, t)).mean()
                lam = 2.5 / qpi.abs().mean().detach().clamp(min=1e-6)
                lpi = -lam * qpi.mean() + bc
                popt.zero_grad(set_to_none=True); lpi.backward(); nn.utils.clip_grad_norm_(pol.parameters(), 1.0); popt.step()
                info = dict(bc=bc.item())
                with torch.no_grad():
                    for pt, p in zip(polt.parameters(), pol.parameters()): pt.mul_(0.995).add_(0.005 * p)
            with torch.no_grad():
                for tn, n in ((q1t, q1), (q2t, q2)):
                    for pt, p in zip(tn.parameters(), n.parameters()): pt.mul_(0.995).add_(0.005 * p)
        elif upd <= a.warm_updates:
            with torch.no_grad():
                for tn, n in ((q1t, q1), (q2t, q2)):
                    for pt, p in zip(tn.parameters(), n.parameters()): pt.mul_(0.995).add_(0.005 * p)
        if upd % 50 == 0:
            R.maybe_eval(dict(updates=upd, q_loss=lq.item(), q_mean=y.mean().item(), **info))
    R.maybe_eval(dict(updates=upd), force=True)
    print(f"done {R.tag}: best val cost {R.best:.2f} USD/t, {env.steps / 1e6:.1f} M env steps, {upd} updates, {R.wall() / 3600:.2f} h training")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", default="ppo"); ap.add_argument("--ver", default="B0"); ap.add_argument("--init", default=""); ap.add_argument("--tag", default="")
    ap.add_argument("--hours", type=float, default=3.0); ap.add_argument("--lr", type=float, default=0.0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--N", type=int, default=0); ap.add_argument("--T", type=int, default=128); ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--mb", type=int, default=8192); ap.add_argument("--warm", type=int, default=5); ap.add_argument("--eval_min", type=float, default=20.0)
    ap.add_argument("--buffer", type=int, default=1_500_000); ap.add_argument("--start", type=int, default=50_000); ap.add_argument("--bs", type=int, default=2048)
    ap.add_argument("--warm_updates", type=int, default=2000); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    a.tag = a.tag or f"{a.algo}_{a.ver}_{'imit' if a.init else 'scratch'}"
    a.N = a.N or (512 if a.algo == "ppo" else 256)
    a.lr = a.lr or ((3e-5 if a.init else 3e-4) if a.algo == "ppo" else (3e-5 if a.init else 3e-4))
    if a.smoke:
        a.hours, a.eval_min, a.start, a.warm_updates, a.warm, a.T, a.buffer = 0.05, 1.5, 4000, 100, 1, 32, 200_000
        a.init = ""  if not a.init else a.init
    (ppo if a.algo == "ppo" else offpolicy)(a)
