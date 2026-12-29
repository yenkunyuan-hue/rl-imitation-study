"""F2-24: B24 frozen. 8 sampled 3-h paths -> 8 plans; candidate 9 = "keep last hour's plan" (shifted by one hour).
Every candidate plan is simulated 24 h ahead (soft simulator, no gradient) on the lowest and on the middle of the 8 paths.
A small selector network gives weights over the 9 candidates; the executed action is the weighted first-hour action.
Only the selector is trained. This file: training on the imitation loss, and the closed-loop actor.

usage: python -m rl1.selector [--base B24] [--tag F2-24_im] [--steps N] [--smoke]
"""
import argparse
import json
import time

import torch
import torch.nn as nn

from . import params as P
from .sim import Sim
from .store import Store, PLAN, D0
from .policy import Batcher, load_policy, imit_loss, norm_act, state_feats, pools, SF, OUT
from .forecast import Pred, all_blocks, NPATH

NC = NPATH + 1
CF = 19


class Selector(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.cand = nn.Linear(CF, d)
        self.ctx = nn.Linear(SF + 5, d)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, 0.0, "gelu", batch_first=True, norm_first=True), 2)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.register_buffer("d0", torch.tensor(D0))

    def forward(self, cf, sf, caps):
        x = torch.cat([self.ctx(torch.cat([sf, caps / self.d0 - 1], -1))[:, None], self.cand(cf)], 1)
        return self.out(self.enc(x))[:, 1:, 0]                      # logits [B,9]


class F2:
    """candidates, look-ahead and selection. Used with label states (imitation) and with simulator states (closed loop)."""

    def __init__(self, st, pol, pred, sel):
        self.st, self.pol, self.pred, self.sel = st, pol.eval(), pred, sel
        self.bt = Batcher(st, pol.H, pred)
        for p in self.pol.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def plans(self, rows, t, state=None, r=None, prod=None):
        """-> plans [B,8,24,4], paths [B,8,8,2]"""
        B = len(rows)
        paths = self.pred.paths(rows, t)
        q = all_blocks(paths).reshape(B * NPATH, -1, 2)[..., None].expand(-1, -1, -1, 9)
        rep = lambda x: None if x is None else x.repeat_interleave(NPATH, 0)
        st8 = None if state is None else {k: rep(v) for k, v in state.items()}
        obs = self.bt.obs(rep(rows), rep(t), state=st8, r=rep(r), prod=rep(prod), fut=q)
        with torch.autocast("cuda", dtype=torch.float16):
            plan = self.pol(*obs).float()
        return plan.reshape(B, NPATH, PLAN, 4), paths

    @torch.no_grad()
    def lookahead(self, rows, t, state, plans, paths):
        """plans [B,C,24,4] simulated open loop from `state` on the lowest and the middle path -> [B,C,14]"""
        st = self.st
        B, C = plans.shape[:2]
        caps = st.caps[rows]
        power = (paths * caps[:, None, None, :2]).sum(-1).mean(-1)                 # [B,8] mean available MW
        order = power.argsort(1)
        pick = torch.stack([order[:, 0], order[:, NPATH // 2 - 1]], 1)             # lowest, middle
        two = paths[torch.arange(B, device=st.dev)[:, None], pick]                 # [B,2,8,2]
        hourly = two.repeat_interleave(3, 2)                                       # [B,2,24,2], hours t+1..t+24
        now = torch.stack([st.cf_wind[rows, t], st.cf_pv[rows, t]], -1)[:, None, None, :].expand(-1, 2, 1, -1)
        wx = torch.cat([now, hourly[:, :, :PLAN - 1]], 2)                          # hours t..t+23
        n = B * C * 2
        ex = lambda x: x[:, None, None].expand(B, C, 2, *x.shape[1:]).reshape(n, *x.shape[1:])
        sim = Sim(ex(caps), hard=False)
        s = {k: ex(v.float()) for k, v in state.items()}
        act = plans[:, :, None].expand(B, C, 2, PLAN, 4).reshape(n, PLAN, 4)
        wxe = wx[:, None].expand(B, C, 2, PLAN, 2).reshape(n, PLAN, 2)
        z = torch.zeros(n, device=st.dev)
        cost, meoh, uns, corr, curt, sup, minf = z.clone(), z.clone(), z.clone(), z.clone(), z.clone(), z.clone(), z + 1
        for h in range(PLAN):
            s, i = sim.step(s, act[:, h], wxe[:, h, 0], wxe[:, h, 1])
            cost += i["c_run"] + i["c_uns"] + i["c_cold"]; meoh += i["m_MeOH"]; uns += i["P_uns"]
            corr += i["v_tank"] + i["v_pow"]; curt += i["P_curt"]; sup += i["supply"]
            minf = torch.minimum(minf, i["H_tank"] / sim.Ch)
        f = torch.stack([cost / PLAN / 100.0, meoh / PLAN / 1000.0, uns, s["H"] / sim.Ch, minf, corr, curt / sup.clamp(min=1e-6)], -1)
        return f.reshape(B, C, 14)

    def select(self, rows, t, state, r, prod, keep):
        """keep [B,24,4] or None -> weights [B,9], plans [B,9,24,4]"""
        st = self.st
        plans, paths = self.plans(rows, t, state, r, prod)
        if keep is None:
            keep = plans.mean(1)
        plans = torch.cat([plans, keep[:, None]], 1)
        look = self.lookahead(rows, t, state, plans, paths)
        flag = torch.zeros(len(rows), NC, 1, device=st.dev); flag[:, -1] = 1
        cf = torch.cat([look, norm_act(plans[:, :, 0]), flag], -1)
        sf = state_feats(st.caps[rows], state["E"], state["H"], state["m"], state["n_on"], state["n_sb"], r, prod,
                         st.h_in_month[rows, t], st.m_len[rows, t], st.cf_wind[rows, t], st.cf_pv[rows, t], st.cal(rows, t))
        w = torch.softmax(self.sel(cf, sf, st.caps[rows]), -1)
        self.last_in = (cf.detach(), sf.detach(), st.caps[rows], plans[:, :, 0].detach())
        return w, plans

    def label_state(self, rows, t):
        st = self.st
        tm = (t - 1) % st.n[rows]
        return dict(E=st.E_bess[rows, tm], H=st.H_tank[rows, tm], m=st.m_MeOH[rows, tm], n_on=st.n_on[rows, tm], n_sb=st.n_sb[rows, tm],
                    prod=st.prod_before[rows, t])

    def imit(self, rows, t):
        """imitation loss at label states; 'keep' = mean of last hour's 8 plans (label state of that hour), shifted"""
        st = self.st
        tp = (t - 1) % st.n[rows]
        prev, _ = self.plans(rows, tp)
        keep = prev.mean(1)
        keep = torch.cat([keep[:, 1:], keep[:, -1:]], 1)
        s = self.label_state(rows, t)
        w, plans = self.select(rows, t, s, st.r_hour[rows, t], s["prod"], keep)
        target = self.bt.target(rows, t)
        loss, h1 = imit_loss((w[:, :, None, None] * plans).sum(1), target, self.bt.keep1(rows, t))
        with torch.no_grad():
            base = imit_loss(plans[:, :NPATH].mean(1), target, self.bt.keep1(rows, t))[0]
        return loss, h1, base, w


class SelectorActor:
    def __init__(self, f2):
        self.f2, self.keep = f2, None
        self.mem, self.keep_mem = [], False

    def reset(self, roll):
        self.keep, self.mem = None, []

    def detach(self):
        self.keep = None if self.keep is None else self.keep.detach()
        self.mem = []

    def replay(self, j):
        cf, sf, caps, first = self.mem[j]
        w = torch.softmax(self.f2.sel(cf, sf, caps), -1)
        return (w[:, :, None] * first).sum(1)

    def __call__(self, roll, k):
        if k == 0:
            self.keep = None
        s = {q: v.float() for q, v in roll.s.items()}
        w, plans = self.f2.select(roll.rows, roll.t(k), s, roll.r.float(), s["prod"], self.keep)
        plan = (w[:, :, None, None] * plans).sum(1)
        self.keep = torch.cat([plan[:, 1:], plan[:, -1:]], 1)
        if self.keep_mem:
            self.mem.append(self.f2.last_in)
        self.w = w
        return plan[:, 0]


def load_selector(st, tag, dev, smoke=False):
    ck = torch.load(OUT / f"{tag}.pt", map_location=dev)
    sel = Selector().to(dev)
    sel.load_state_dict(ck["model"])
    pol = load_policy(ck["base"], dev)
    return SelectorActor(F2(st, pol, Pred(st, pol.H, smoke, paths=True), sel.eval()))


def train(a):
    dev = "cuda"
    torch.manual_seed(0)
    st = Store(dev)
    base = a.base + ("_smoke" if a.smoke else "")
    tag = a.tag + ("_smoke" if a.smoke else "")
    pol = load_policy(base, dev)
    pred = Pred(st, pol.H, a.smoke, paths=True)
    sel = Selector().to(dev)
    f2 = F2(st, pol, pred, sel)
    tr, va_seen, va_un = pools(st, pred)
    gen = torch.Generator(device=dev).manual_seed(0)
    vg = torch.Generator(device=dev).manual_seed(1)
    va = torch.cat([va_seen, va_un])
    val = [f2.bt.rand(va, 1024, vg) for _ in range(4)]
    opt = torch.optim.AdamW(sel.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    print(f"{tag}: selector on frozen {base}; selector params {sum(p.numel() for p in sel.parameters()) / 1e3:.0f} k; train runs {len(tr)}", flush=True)
    best, bad, t0, log = 1e9, 0, time.time(), []
    for step in range(1, a.steps + 1):
        rows, t = f2.bt.rand(tr, a.bs, gen)
        loss, _, _, _ = f2.imit(rows, t)
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(sel.parameters(), 1.0); opt.step(); sched.step()
        if step % a.eval_every == 0 or step == a.steps:
            sel.eval()
            with torch.no_grad():
                r = [f2.imit(rr, tt) for rr, tt in val]
            sel.train()
            vl, vb = sum(x[0].item() for x in r) / len(r), sum(x[2].item() for x in r) / len(r)
            wk = torch.cat([x[3] for x in r]).mean(0)
            el = time.time() - t0
            log.append(dict(step=step, train=loss.item(), val=vl, val_uniform=vb, sec=el))
            print(f"step {step} train {loss.item():.5f} val {vl:.5f} (plain mean of the 8 plans: {vb:.5f}) weight on 'keep' {wk[-1].item():.3f} "
                  f"largest path weight {wk[:-1].max().item():.3f}  {step / el:.2f} it/s", flush=True)
            if vl < best - 1e-6:
                best, bad = vl, 0
                torch.save(dict(model=sel.state_dict(), base=base, step=step, val=vl), OUT / f"{tag}.pt")
            else:
                bad += 1
                if bad >= a.patience:
                    print("early stop"); break
    json.dump(log, open(OUT / f"{tag}_log.json", "w"))
    print(f"done {tag}: best val {best:.5f}, {time.time() - t0:.0f} s, {step / (time.time() - t0):.2f} it/s")


def train_cost(a):
    """cost step for F2: closed-loop month in soft mode; only the selector gets gradients"""
    from .closed import cost_loop
    dev = "cuda"
    torch.manual_seed(0)
    st = Store(dev)
    init = a.init + ("_smoke" if a.smoke else "")
    tag = a.tag + ("_smoke" if a.smoke else "")
    ck = torch.load(OUT / f"{init}.pt", map_location=dev)
    sel = Selector().to(dev)
    sel.load_state_dict(ck["model"])
    pol = load_policy(ck["base"], dev)
    f2 = F2(st, pol, Pred(st, pol.H, a.smoke, paths=True), sel)
    actor = SelectorActor(f2)
    tr, va_seen, _ = pools(st, f2.pred)
    if a.smoke:
        va_seen = va_seen[::10]
    ig = torch.Generator(device=dev).manual_seed(5)

    def imit_fn():
        rows, t = f2.bt.rand(tr, 256, ig)
        return f2.imit(rows, t)[0]

    def save_fn(u, v):
        torch.save(dict(model=sel.state_dict(), base=ck["base"], step=u, val_cost=v, init=init), OUT / f"{tag}.pt")

    print(f"{tag}: cost step for the selector from {init}; B {a.B} months per update, {'whole month' if not a.tb else str(a.tb) + '-h pieces'}", flush=True)
    cost_loop(st, actor, sel, list(sel.parameters()), tr, va_seen, a, tag, imit_fn, save_fn)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "cost":
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd"); ap.add_argument("--init", default="F2-24_im"); ap.add_argument("--tag", default="F2-24_cost")
        ap.add_argument("--updates", type=int, default=100); ap.add_argument("--B", type=int, default=64); ap.add_argument("--tb", type=int, default=0)
        ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--lam_v", type=float, default=100.0); ap.add_argument("--clip", type=float, default=1.0); ap.add_argument("--ctraj", type=float, default=0.0)
        ap.add_argument("--seed", type=int, default=0); ap.add_argument("--no_imit", action="store_true"); ap.add_argument("--uns_mult", type=float, default=5.0); ap.add_argument("--eval_every", type=int, default=25); ap.add_argument("--print_every", type=int, default=5); ap.add_argument("--smoke", action="store_true")
        a = ap.parse_args()
        if a.smoke:
            a.updates, a.eval_every, a.print_every, a.B = 2, 2, 1, 16
        train_cost(a)
        sys.exit(0)
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="B24"); ap.add_argument("--tag", default="F2-24_im"); ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=256); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--patience", type=int, default=5); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.steps, a.eval_every = min(a.steps, 60), 20
    train(a)
