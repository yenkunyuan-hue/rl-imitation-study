"""Policy network and imitation training (line B, and the "imitation only" fine-tune with predicted quantiles).

usage: python -m rl1.policy --ver B24|B48|B0 [--fut true|pred] [--init TAG] [--tag TAG] [--steps N] [--smoke]
"""
import argparse
import json
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import params as P
from .store import Store, PAST, PLAN, D0, block_index

OUT = P.ROOT / "out" / "policy"
SF = 16
HOR = {"B24": 24, "B48": 48, "B0": 0}


def state_feats(caps, E, H, m, n_on, n_sb, r, prod, h_in_month, m_len, cfw, cfp, cal):
    """the state token. Same function for label states (imitation) and simulator states (closed loop)."""
    Cw, Cpv, N, Cb, Ch = caps.unbind(-1)
    left = (m_len - h_in_month).clamp(min=1.0)
    rest = ((r * m_len - prod) / left).clamp(0.0, 3.0)
    pmax = P.M_PEM * N
    return torch.cat([torch.stack([(E - P.SOC_MIN * Cb) / ((P.SOC_MAX - P.SOC_MIN) * Cb), H / Ch, m / 1000.0, n_on / N, n_sb / N, r, rest, left / 744.0,
                                   cfw, cfp, cfw * Cw / pmax, cfp * Cpv / pmax], -1), cal], -1)


def past_feats(caps, w, p):
    """[B,48] cf of hours t-47..t -> [B,48,4]"""
    Cw, Cpv, N = caps[:, 0:1], caps[:, 1:2], caps[:, 2:3]
    return torch.stack([w, p, w * Cw / (P.M_PEM * N), p * Cpv / (P.M_PEM * N)], -1)


def fut_feats(caps, q):
    """q [B,nb,2,9] quantiles of block-mean cf -> [B,nb,36]"""
    Cw, Cpv, N = caps[:, 0, None, None], caps[:, 1, None, None], caps[:, 2, None, None]
    return torch.cat([q[:, :, 0], q[:, :, 1], q[:, :, 0] * Cw / (P.M_PEM * N), q[:, :, 1] * Cpv / (P.M_PEM * N)], -1)


def squash(u):
    """network output -> actions in simulator units"""
    return torch.stack([torch.sigmoid(u[..., 0]), P.M_MIN + (P.M_MAX - P.M_MIN) * torch.sigmoid(u[..., 1]), torch.tanh(u[..., 2]), torch.sigmoid(u[..., 3])], -1)


def norm_act(a):
    """actions in simulator units -> 0..1 each"""
    return torch.stack([a[..., 0], (a[..., 1] - P.M_MIN) / (P.M_MAX - P.M_MIN), (a[..., 2] + 1) / 2, a[..., 3]], -1)


class Policy(nn.Module):
    def __init__(self, H, d=128, layers=4, heads=4):
        super().__init__()
        self.H = H
        self.nb = len(block_index(H)) if H else 0
        self.plant = nn.Linear(5, d)
        self.state = nn.Linear(SF, d)
        self.past = nn.Linear(4, d)
        self.pos = nn.Parameter(torch.zeros(PAST, d))
        if self.nb:
            self.fut = nn.Linear(36, d)
            self.blk = nn.Parameter(torch.zeros(self.nb, d))
            nn.init.normal_(self.blk, std=0.02)
        self.typ = nn.Parameter(torch.zeros(4, d))
        nn.init.normal_(self.pos, std=0.02); nn.init.normal_(self.typ, std=0.02)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 2 * d, 0.0, "gelu", batch_first=True, norm_first=True), layers)
        self.head = nn.Sequential(nn.LayerNorm(d + 5), nn.Linear(d + 5, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, PLAN * 4))
        self.register_buffer("d0", torch.tensor(D0))

    headkind, info = "old", "P"       # DESIGN4: head = old | load | curve ; information = P (past only) | T24 (true next 24 h, ceiling)

    def forward(self, caps, state, past, fut=None):
        """-> plan [B,24,4] in simulator units (hour 1 = now)"""
        return squash(self.raw(caps, state, past, fut))

    def feat(self, caps, state, past, fut=None):
        """trunk output [B,d+5]"""
        c = caps / self.d0 - 1.0
        x = [self.plant(c)[:, None] + self.typ[0], self.state(state)[:, None] + self.typ[1], self.past(past) + self.pos + self.typ[2]]
        if self.nb:
            if fut.shape[-1] == 37:                 # F24: column 36 = age of the forecast (h / 24), through a map that starts at zero
                x.append(self.fut(fut[..., :36]) + self.age(fut[..., 36:]) + self.blk + self.typ[3])
            else:
                x.append(self.fut(fut) + self.blk + self.typ[3])
        y = self.enc(torch.cat(x, 1))[:, 1]
        return torch.cat([y, c], -1)

    def raw(self, caps, state, past, fut=None):
        """-> plan before squashing [B,24,4]"""
        return self.head(self.feat(caps, state, past, fut)).reshape(-1, PLAN, 4)

    def add_age(self):
        """F24 cells: forecast age as an extra input of the future tokens; starts at zero = the B24 network"""
        self.age = nn.Linear(1, self.state.out_features)
        nn.init.zeros_(self.age.weight); nn.init.zeros_(self.age.bias)
        return self

    def add_curve(self):
        """value-curve head (DESIGN4): 9 corrections of the price steps; the last layer starts at zero = the initial curve"""
        d = self.state.out_features + 5
        self.curve = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 128), nn.GELU(), nn.Linear(128, 9))
        nn.init.zeros_(self.curve[-1].weight); nn.init.zeros_(self.curve[-1].bias)
        return self

    def packed(self, caps, state, past, fut=None):
        """plan and curve correction in one tensor [B, 96 + 9]"""
        z = self.feat(caps, state, past, fut)
        return torch.cat([squash(self.head(z).reshape(-1, PLAN, 4)).reshape(len(z), -1), self.curve(z)], 1)


class PolicyA(Policy):
    """F0 plus the "true future means, ceiling" input (DESIGN2 run A, a ceiling, not a usable policy): true mean cf_wind and cf_pv of
    day 1, day 2, day 3 and days 4-7 after now. They enter as one linear map added to the state token; the map starts at zero,
    so the network starts exactly as the F0 policy it is loaded from. The 4th argument of forward / raw carries the 16 features."""

    def __init__(self, H=0, **kw):
        super().__init__(0, **kw)
        self.futm = nn.Linear(16, self.state.out_features)
        nn.init.zeros_(self.futm.weight); nn.init.zeros_(self.futm.bias)

    def feat(self, caps, state, past, fut=None):
        c = caps / self.d0 - 1.0
        x = [self.plant(c)[:, None] + self.typ[0], (self.state(state) + self.futm(fut))[:, None] + self.typ[1], self.past(past) + self.pos + self.typ[2]]
        y = self.enc(torch.cat(x, 1))[:, 1]
        return torch.cat([y, c], -1)


class PolicyE(Policy):
    """DESIGN4 equal-start information cells: the past-only F0 network plus the next 24 h (eight 3-hour means of wind and PV, true = ceiling
    or forecast) and the forecast age. They enter through a small MLP added to the state token whose last layer starts at zero, so update 0
    is exactly the F0 policy it is loaded from. The 4th argument carries the 33 features."""

    def __init__(self, H=0, **kw):
        super().__init__(0, **kw)
        self.futx = nn.Sequential(nn.Linear(33, 128), nn.GELU(), nn.Linear(128, self.state.out_features))
        nn.init.zeros_(self.futx[-1].weight); nn.init.zeros_(self.futx[-1].bias)

    def feat(self, caps, state, past, fut=None):
        c = caps / self.d0 - 1.0
        x = [self.plant(c)[:, None] + self.typ[0], (self.state(state) + self.futx(fut))[:, None] + self.typ[1], self.past(past) + self.pos + self.typ[2]]
        y = self.enc(torch.cat(x, 1))[:, 1]
        return torch.cat([y, c], -1)


class PolicyM(PolicyE):
    """Column M: the policy's OWN prediction module (QPred, past 48 h only) is part of the network. The 4th argument carries the module's
    input window [B,48,6]; its quantiles 10 / 50 / 90 % of the eight 3-hour blocks (wind, PV; raw and scaled by the plant, 96 numbers)
    enter like the equal-start cells, through an MLP whose last layer starts at zero. The module is frozen or trained along."""

    def __init__(self, H=0, **kw):
        Policy.__init__(self, 0, **kw)
        from .qpred import QPred
        self.qp = QPred()
        self.futx = nn.Sequential(nn.Linear(96, 128), nn.GELU(), nn.Linear(128, self.state.out_features))
        nn.init.zeros_(self.futx[-1].weight); nn.init.zeros_(self.futx[-1].bias)

    def feat(self, caps, state, past, fut=None):
        q = self.qp(fut)[0].float()                                    # [B,8,2,3]
        Cw, Cpv, N = caps[:, 0:1], caps[:, 1:2], caps[:, 2:3]
        w, p = q[:, :, 0].reshape(len(q), -1), q[:, :, 1].reshape(len(q), -1)
        f = torch.cat([w, p, w * Cw / (P.M_PEM * N), p * Cpv / (P.M_PEM * N)], -1).to(state.dtype)
        return PolicyE.feat(self, caps, state, past, f)


def eq_feats(caps, b8, age):
    """b8 [B,8,2] means of the eight 3-hour blocks (wind, PV), age [B] hours -> [B,33]"""
    Cw, Cpv, N = caps[:, 0:1], caps[:, 1:2], caps[:, 2:3]
    w, p = b8[..., 0].float(), b8[..., 1].float()
    return torch.cat([w, p, w * Cw / (P.M_PEM * N), p * Cpv / (P.M_PEM * N), age.float()[:, None] / 24.0], -1)


FUTM = ((0, 24), (24, 48), (48, 72), (72, 168))     # hours after now: day 1, day 2, day 3, days 4-7


def futm_feats(caps, mw, mp):
    """mw, mp [B,4] mean cf of the 4 periods -> [B,16]"""
    Cw, Cpv, N = caps[:, 0:1], caps[:, 1:2], caps[:, 2:3]
    return torch.cat([mw, mp, mw * Cw / (P.M_PEM * N), mp * Cpv / (P.M_PEM * N)], -1)


HW = torch.cat([torch.tensor([0.5]), torch.full((PLAN - 1,), 0.5 / (PLAN - 1))])   # hour 1 carries half of the weight


def imit_loss(plan, target, keep1=None):
    """plan, target [B,24,4] in simulator units -> (weighted loss, hour-1 mean abs error per action [4]).
    keep1 [B] bool: False where the label buys unserved power in hour 1 (P_uns > 1e-3); those hours are left out of the hour-1 loss."""
    d = F.smooth_l1_loss(norm_act(plan), norm_act(target), beta=0.02, reduction="none")    # [B,24,4]
    w = HW.to(plan.device).expand(plan.shape[0], -1)
    if keep1 is not None:
        w = torch.cat([w[:, :1] * keep1[:, None].float(), w[:, 1:]], 1)
    return (d.mean(-1) * w).sum(1).mean(), (norm_act(plan[:, 0]) - norm_act(target[:, 0])).abs().mean(0)


class Batcher:
    """imitation samples from label states"""

    def __init__(self, st, H, pred=None):
        self.st, self.H, self.pred = st, H, pred
        self.fc = self.fc_real = None               # F24 cells: artificial forecasts (any run) / archived real forecasts (val runs)
        self.po = torch.arange(-PAST + 1, 1, device=st.dev)
        self.ao = torch.arange(PLAN, device=st.dev)

    def obs(self, rows, t, state=None, r=None, prod=None, fut="auto"):
        """inputs of the policy at hour t. state=None: label state of hour t-1, label r and label production so far."""
        st = self.st
        caps = st.caps[rows]
        if state is None:
            tm = (t - 1) % st.n[rows]
            state = dict(E=st.E_bess[rows, tm], H=st.H_tank[rows, tm], m=st.m_MeOH[rows, tm], n_on=st.n_on[rows, tm], n_sb=st.n_sb[rows, tm])
            r, prod = st.r_hour[rows, t], st.prod_before[rows, t]
        sf = state_feats(caps, state["E"], state["H"], state["m"], state["n_on"], state["n_sb"], r, prod,
                         st.h_in_month[rows, t], st.m_len[rows, t], st.cf_wind[rows, t], st.cf_pv[rows, t], st.cal(rows, t))
        w, p = st.wx(rows, t, self.po)
        ff = None
        if self.H:
            if fut == "auto":
                fut = "pred" if self.pred is not None else "true"
            age = None
            if isinstance(fut, str) and fut == "fc":
                from .fcst import hier
                fc = self.fc_real if (self.fc_real is not None and bool(st.is_val[rows].all())) else self.fc
                b8, age = fc.blocks(rows, t)
                q = hier(b8)[..., None].expand(-1, -1, -1, 9)
            elif fut == "true":
                q = st.true_blocks(rows, t, self.H)[..., None].expand(-1, -1, -1, 9)
            elif fut == "pred":
                q = self.pred.quant(rows, t)
            elif fut == "median":
                q = self.pred.quant(rows, t)[..., 4:5].expand(-1, -1, -1, 9)
            else:                                   # tensor [B,nb,2,9] given
                q = fut
            ff = fut_feats(caps, q)
            if age is not None:
                ff = torch.cat([ff, (age / 24.0)[:, None, None].expand(-1, ff.shape[1], 1)], -1)
        return caps, sf, past_feats(caps, w, p), ff

    def target(self, rows, t):
        idx = (t[:, None] + self.ao[None]) % self.st.n[rows][:, None]
        return self.st.act[rows[:, None], idx]

    def keep1(self, rows, t):
        return self.st.P_uns[rows, t] <= 1e-3

    def rand(self, pool, B, gen):
        rows = pool[torch.randint(len(pool), (B,), generator=gen, device=self.st.dev)]
        t = (torch.rand(B, generator=gen, device=self.st.dev) * self.st.n[rows]).long()
        return rows, t


class BatcherA(Batcher):
    """inputs of PolicyA: as F0, the 4th element holds the TRUE future means of the weather of the run (ceiling only)"""

    def __init__(self, st, H=0, pred=None):
        super().__init__(st, 0, None)
        self.fo = torch.arange(1, 169, device=st.dev)

    def obs(self, rows, t, state=None, r=None, prod=None, fut="auto"):
        caps, sf, past, _ = super().obs(rows, t, state, r, prod, "none")
        w, p = self.st.wx(rows, t, self.fo)
        mw = torch.stack([w[:, a:b].mean(1) for a, b in FUTM], 1); mp = torch.stack([p[:, a:b].mean(1) for a, b in FUTM], 1)
        return caps, sf, past, futm_feats(caps, mw, mp)


class BatcherE(Batcher):
    """inputs of PolicyE: as F0; the 4th element holds the next 24 h, mode "true" (the run's own weather, ceiling) or "fc" (forecast)"""

    def __init__(self, st, H=0, pred=None, mode="true"):
        super().__init__(st, 0, None)
        self.mode = mode
        self.fo = torch.arange(1, 25, device=st.dev)

    def obs(self, rows, t, state=None, r=None, prod=None, fut="auto"):
        st = self.st
        caps, sf, past, _ = super().obs(rows, t, state, r, prod, "none")
        if self.mode == "fc":
            fc = self.fc_real if (self.fc_real is not None and bool(st.is_val[rows].all())) else self.fc
            b8, age = fc.blocks(rows, t)
        else:
            w, p = st.wx(rows, t, self.fo)
            b8 = torch.stack([w, p], -1).reshape(len(rows), 8, 3, 2).mean(2); age = torch.zeros(len(rows), device=st.dev)
        return caps, sf, past, eq_feats(caps, b8, age)


class BatcherM(Batcher):
    """inputs of PolicyM: as F0; the 4th element is the input window of the prediction module (past 48 h of the run, never the future)"""

    def __init__(self, st, H=0, pred=None):
        super().__init__(st, 0, None)

    def obs(self, rows, t, state=None, r=None, prod=None, fut="auto"):
        from .qpred import window
        caps, sf, past, _ = super().obs(rows, t, state, r, prod, "none")
        return caps, sf, past, window(self.st, rows, t)


def load_policy(tag, dev):
    ck = torch.load(OUT / f"{tag}.pt", map_location=dev)
    m = (PolicyM if ck.get("pm") else PolicyE if ck.get("eq") else PolicyA if ck.get("futm") else Policy)(ck["H"])
    if ck.get("headkind") == "curve":
        m.add_curve()
    if ck.get("info") == "F24":
        m.add_age()
    m = m.to(dev)
    m.load_state_dict(ck["model"])
    m.headkind, m.info, m.yr_state = ck.get("headkind", "old"), ck.get("info", "P"), ck.get("yr")
    return m


def pools(st, pred=None):
    tr = torch.nonzero(~st.is_val).flatten()
    if pred is not None:
        tr = tr[pred.has(tr)]
    va = torch.nonzero(st.is_val).flatten()
    return tr, va[~st.unseen[va]], va[st.unseen[va]]


def train(a):
    dev = "cuda"
    torch.manual_seed(0)
    st = Store(dev)
    H = HOR[a.ver]
    pred = None
    if a.fut == "pred" and H:
        from .forecast import Pred
        pred = Pred(st, H, a.smoke)
    bt = Batcher(st, H, pred)
    tr, va_seen, va_un = pools(st, pred)
    gen = torch.Generator(device=dev).manual_seed(0)
    vg = torch.Generator(device=dev).manual_seed(1)
    val = {k: [bt.rand(p, 4096, vg) for _ in range(4)] for k, p in (("seen", va_seen), ("unseen", va_un))}
    model = Policy(H).to(dev)
    if a.init:
        model.load_state_dict(torch.load(OUT / f"{a.init}.pt", map_location=dev)["model"])
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    scaler = torch.amp.GradScaler()
    OUT.mkdir(parents=True, exist_ok=True)
    tag = a.tag + ("_smoke" if a.smoke else "")
    print(f"{tag}: ver {a.ver} future {a.fut if H else 'none'} init {a.init} | params {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M | "
          f"tokens {2 + PAST + model.nb} | train runs {len(tr)} val runs seen {len(va_seen)} unseen {len(va_un)}", flush=True)

    def evaluate():
        model.eval(); out = {}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for k, bs in val.items():
                ls, h1 = zip(*[imit_loss(model(*bt.obs(r, t)).float(), bt.target(r, t), bt.keep1(r, t)) for r, t in bs])
                out[k] = sum(l.item() for l in ls) / len(ls); out[k + "_h1"] = (sum(h1) / len(h1)).tolist()
        model.train()
        return out

    best, bad, t0, log = 1e9, 0, time.time(), []
    if a.init:
        e = evaluate(); print("before training: val", json.dumps(e), flush=True)
    for step in range(1, a.steps + 1):
        rows, t = bt.rand(tr, a.bs, gen)
        with torch.autocast("cuda", dtype=torch.float16):
            plan = model(*bt.obs(rows, t))
        loss, _ = imit_loss(plan.float(), bt.target(rows, t), bt.keep1(rows, t))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        if step % a.eval_every == 0 or step == a.steps:
            e = evaluate(); el = time.time() - t0
            vl = (e["seen"] * len(va_seen) + e["unseen"] * len(va_un)) / (len(va_seen) + len(va_un))
            log.append(dict(step=step, train=loss.item(), val=vl, sec=el, **e))
            print(f"step {step} train {loss.item():.5f} val {vl:.5f} (seen {e['seen']:.5f} unseen {e['unseen']:.5f}) "
                  f"hour-1 abs err seen [P_PEM, m_MeOH, battery, n_sb] {[round(x, 4) for x in e['seen_h1']]}  {step / el:.1f} it/s", flush=True)
            if vl < best - 1e-6:
                best, bad = vl, 0
                torch.save(dict(model=model.state_dict(), H=H, ver=a.ver, step=step, val=vl, fut=a.fut), OUT / f"{tag}.pt")
            else:
                bad += 1
                if bad >= a.patience:
                    print("early stop: val did not improve for", bad, "evaluations"); break
    json.dump(log, open(OUT / f"{tag}_log.json", "w"))
    print(f"done {tag}: best val {best:.5f}, {time.time() - t0:.0f} s, {step / (time.time() - t0):.2f} it/s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ver", default="B24"); ap.add_argument("--fut", default="true"); ap.add_argument("--init", default="")
    ap.add_argument("--tag", default=""); ap.add_argument("--steps", type=int, default=40000); ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=5e-4); ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--patience", type=int, default=6); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    a.tag = a.tag or a.ver
    if a.smoke:
        a.steps, a.eval_every = min(a.steps, 600), 200
        a.init = a.init + "_smoke" if a.init else ""
    train(a)
