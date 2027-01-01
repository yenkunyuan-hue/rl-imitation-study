"""Batch 6, E: value network on real paths. C_theta(state after the hour, price of a tonne; weather up to now) for the whole grid at once:
encoder of the own predictor (past 48 h, start = Q24, trained further) + plant capacities -> 64 coefficients x a learned grid basis (a small network
of the grid coordinates) + a fixed start value (the old hydrogen curve, scaled with the price of a tonne).
One update: B paths of L hours of TRAIN weather with random train plants. From the last hour backwards every grid state acts by the one-hour
minimisation with C_theta (it sees only the past) and J books what the path really brings; after L hours J is closed with a slowly updated copy.
Loss: squared error of the DIFFERENCES between neighbouring grid states (tank, load, warm modules), so that the level of the value does not matter.
usage: python -m rl1.vnet --tag E_joint [--load] [--hours 9] [--smoke]
batch 7: --charge  second output W(s', h_t) = E[C(s', h_t+1) | h_t]; the target loses C_slow(s', h_t+1) - W_slow(s', h_t), which has mean 0 (same optimum, less noise)
         --size    a NEW random plant for every path (each capacity +-50 % of design 0, 7 to 16 modules)
         --branch  target of C(s', h_t) = mean over 8 futures of 72 h from the history chain (outlook match, e-fold 8, own source year excluded), closed by C_slow;
                   the hours along the futures are trained too, with their single future
         --policy  (from a finished E, --init) loss = sum over actions pi(a | s, h) x [cost + booked value], pi = softmax(-(cost + C) / tau), on visited states
         --true24  diagnostic only, never a candidate: the network also sees the TRUE wind and sun of the next 24 h
"""
import argparse
import copy
import math
import time

import torch
import torch.nn as nn

from . import params as P
from .store import Store
from .grid import Grid, Plants
from .heads import dispatch, knot_prices, tank_value
from .hist import HELD, OUT, line

QTAG = "Q24"         # start of the encoder; the fold runs use one fitted on their own training years
from .qpred import load_qpred, window
from .longview import Long as _L
LDIM = _L.DIM

SV, K = 3.0e4, 64


class VNet(nn.Module):
    def __init__(self, G, cmu, csd, charge=False, fut=0):                       # fut: number of extra inputs (48 = true next 24 h, longview.Long.DIM = long past and outlook)
        super().__init__(); self.charge, self.fut = charge, fut > 0; nf = fut; fut = fut > 0
        q = load_qpred("cpu", QTAG)
        self.inp, self.pos, self.enc = q.inp, q.pos, q.enc
        for p in self.parameters(): p.requires_grad_(True)
        self.register_buffer("cmu", cmu.float().cpu()); self.register_buffer("csd", csd.float().cpu())
        self.coef = nn.Sequential(nn.LayerNorm(128 + 5 + 64 * fut), nn.Linear(133 + 64 * fut, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, K))
        f, m, a, pr = torch.meshgrid(G.f.cpu(), G.m.cpu() / P.M_MAX, G.fa.cpu(), G.q.cpu() / 5000.0, indexing="ij")
        self.register_buffer("xy", torch.stack([f, f.sqrt(), torch.exp(-f / 0.02), torch.exp(-f / 0.08), torch.exp(-f / 0.3), m, m * m, a, a * a, pr, pr * pr], -1).reshape(-1, 11))
        self.basis = nn.Sequential(nn.Linear(11, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, K))
        nn.init.normal_(self.coef[-1].weight, std=0.02); nn.init.zeros_(self.coef[-1].bias)
        c0 = -tank_value(knot_prices()  , G.f.cpu()[None])[0]                        # USD per kg of tank capacity, old curve x 1
        self.register_buffer("c0", (0.5 * c0[:, None, None, None] * (0.3 + 0.7 * pr)).reshape(-1))
        self.shape = G.shape
        if charge: self.coefw = copy.deepcopy(self.coef)
        if fut: self.infut = nn.Sequential(nn.Linear(nf, 128), nn.GELU(), nn.Linear(128, 64))

    def forward(self, win, caps, ahead=None, both=False):
        x = [self.enc(self.inp(win) + self.pos)[:, -1], (caps.float() - self.cmu) / self.csd]
        if self.fut: x.append(self.infut(ahead))
        x = torch.cat(x, 1); B = self.basis(self.xy).T; c0 = caps[:, 4:5].float() * self.c0
        C = (SV * (self.coef(x) @ B) + c0).view((-1,) + self.shape)
        return (C, (SV * (self.coefw(x) @ B) + c0).view((-1,) + self.shape)) if both else C


def ahead24(st, rows, t):
    """TRUE wind and sun of the next 24 hours, flat (diagnostic --true24 only)"""
    i = (t[:, None] + torch.arange(1, 25, device=st.dev)[None]) % st.n[rows][:, None]; return torch.cat([st.cf_wind[rows[:, None], i], st.cf_pv[rows[:, None], i]], 1).float()


def new_plants(n, gen, dev):
    from .store import D0
    c = torch.tensor(D0, device=dev, dtype=torch.float64)[None] * (0.5 + torch.rand(n, 5, generator=gen, device=dev, dtype=torch.float64)); c[:, 2] = torch.randint(7, 17, (n,), generator=gen, device=dev).double(); return c


@torch.no_grad()
def step_ema(ema, net, a, u):
    e = min(a.ema, u / (u + 10.0))
    for p, q in zip(ema.parameters(), net.parameters()): p.mul_(e).add_(q, alpha=1 - e)


def step_end(ema, net, a, u, acc, L, gn, t0):
    step_ema(ema, net, a, u); acc.append([float(x) for x in L] + [float(gn)])
    if u % (5 if a.smoke else 50) == 0:
        m = torch.tensor(acc).mean(0); acc.clear(); print(f"u {u} branch: root loss tank {m[0]:.4f}, along the futures {m[1]:.4f}, spread between the 8 futures {m[2]:.2f} USD/kg |g| {m[3]:.2f} | {(time.time() - t0) / u:.2f} s/update", flush=True)


class Chain:
    """history chain of method F for the training of E: real past -> 72 h of hours of other source years"""
    def __init__(self, st, dec=8.0, K=64):
        from . import hist
        from .qfut import Fut
        hist.DEC = dec; self.h, self.K, self.st = hist, K, st; self.years = [y for y in range(2005, 2021) if y not in (2014, 2015) + HELD]; self.net = Fut(st, self.years)
        self.R, self.T, self.nxt = hist.nodes(st, self.years); F0 = hist.feats2(st, self.R, self.T, "fut", self.net); self.mu, self.sd = hist.scale2(F0, "fut"); self.Fn = (F0 - self.mu) / self.sd
        self.ix = hist.near(st, self.Fn, self.R, self.T, st, self.Fn, self.R, self.T, K, "fut", "month"); self.wt, self.fac = hist.balance(self.ix, len(self.R)); self.fac = self.fac.clamp(max=100.0); self.y = st.source_year[self.R]
        self.w, self.p = st.cf_wind[self.R, self.T].float(), st.cf_pv[self.R, self.T].float(); self.w0 = torch.exp(-torch.arange(K, device=st.dev) / dec)

    @torch.no_grad()
    def futures(self, r, t, n, H, gen):
        """runs r [B], hours t [B] -> wind, sun [B,n,H] of the hours t+1 .. t+H"""
        h, st = self.h, self.st; B = len(r); q = (h.feats2(st, r, t, "fut", self.net) - self.mu) / self.sd; c = h.near(st, q, r, t, st, self.Fn, self.R, self.T, self.K, "fut", "month")
        p = (self.w0.double()[None] * self.fac[c]).float(); c, p, y = c.repeat_interleave(n, 0), p.repeat_interleave(n, 0), st.source_year[r].repeat_interleave(n); W, S = [], []
        for _ in range(H):
            p = p * (self.y[c] != y[:, None]) + 1e-12; k = self.nxt[c.gather(1, torch.multinomial(p, 1, generator=gen))[:, 0]]; W.append(self.w[k]); S.append(self.p[k]); c, p = self.ix[k], self.wt[k]
        return torch.stack(W, 1).view(B, n, H), torch.stack(S, 1).view(B, n, H)


def branch_loss(st, G, net, ema, ch8, wid, trd, capf, gen, B=8, n=8, H=72):
    dev = st.dev; r = st.w_run[wid[torch.randint(len(wid), (B,), generator=gen, device=dev)]]; d = trd[torch.randint(len(trd), (B,), generator=gen, device=dev)]; t = (torch.rand(B, generator=gen, device=dev) * st.n[r]).long()
    W, S = ch8.futures(r, t, n, H, gen); w0, p0 = st.wx(r, t, torch.arange(-47, 1, device=dev)); rep = lambda x: x.repeat_interleave(n, 0); X = torch.cat([rep(w0.float()), W.flatten(0, 1)], 1); Z = torch.cat([rep(p0.float()), S.flatten(0, 1)], 1)      # [Bn,48+H]
    j = torch.arange(H + 1, device=dev); tt = (t[:, None] + j) % st.n[r][:, None]; hod, doy = rep(st.hod[r[:, None], tt]), rep(st.doy[r[:, None], tt]); from .qpred import window_of
    win = window_of(X.unfold(1, 48, 1).reshape(-1, 48), Z.unfold(1, 48, 1).reshape(-1, 48), hod.reshape(-1), doy.reshape(-1)).view(B * n, H + 1, 48, 6); dn = rep(d); cp = capf[dn]; M = H - 24
    cc = lambda k: cp[:, None].expand(-1, k, 5).reshape(-1, 5); sh = (B * n, H) + G.shape; root = net(win[::n, 0], capf[d]); C = net(win[:, 1:M].reshape(-1, 48, 6), cc(M - 1)).view((B * n, M - 1) + G.shape)
    with torch.no_grad():
        Cd = torch.cat([C.detach(), net(win[:, M:H].reshape(-1, 48, 6), cc(H - M)).view((B * n, H - M) + G.shape)], 1)                      # policy in the hours 1 .. H-1 of the future
        J = ema(win[:, H], cp); Y = torch.empty_like(C)
        for k in range(H - 1, -1, -1):                                                                                                      # hour t+1+k is lived with C(., h_t+1+k); after it J
            Ck = Cd[:, k] if k < H - 1 else ema(win[:, H], cp)
            if k < M - 1: Y[:, k] = J
            J = G.follow(dn, X[:, 48 + k], Z[:, 48 + k], Ck, J); J = J - J[:, :1, :1, :1]
        Yr = J.view((B, n) + G.shape); sp = diffs(Yr.flatten(0, 1), G.f, cp[:, 4])[0].view(B, n, -1).std(1).mean() * 20; Yr = Yr.mean(1)
    three = lambda x, y, c4: [((p - q) ** 2).mean() for p, q in zip(diffs(x, G.f, c4), diffs(y, G.f, c4))]; m = lambda L: L[0] + 0.02 * L[1] + 0.005 * L[2]
    a, b = three(root, Yr, capf[d][:, 4]), three(C.flatten(0, 1), Y.flatten(0, 1), cc(M - 1)[:, 4]); return m(a) + m(b), [a[0].detach(), b[0].detach(), sp]


def policy_loss(st, G, C, Y, W, S, d, gen, M, tau):
    """C, Y [B,L,grid]: value after hour t as believed / as the path booked it. States: the policy itself rolls along the path from a random start."""
    from .sim import Sim
    B, dev = len(d), st.dev; cp = G.pl.caps[d]; f = lambda lo, hi: lo + (hi - lo) * torch.rand(B, generator=gen, device=dev, dtype=torch.float64)
    A = torch.round(f(0, 1) * cp[:, 2]); s = dict(E=f(P.SOC_MIN, P.SOC_MAX) * cp[:, 3], H=f(0, 1) ** 1.5 * cp[:, 4], m=f(P.M_MIN, P.M_MAX), n_on=torch.zeros_like(A), n_sb=A, prod=torch.zeros_like(A))
    vt = torch.where(torch.rand(B, generator=gen, device=dev) < 0.5, torch.full((B,), 5000.0, device=dev), 5000.0 * torch.rand(B, generator=gen, device=dev)); sim = Sim(cp, hard=True); Ss = []
    with torch.no_grad():
        for t in range(M):
            Ss.append(s); s, _ = sim.step(s, G.act(d, s, W[:, t], S[:, t], C[:, t].detach(), vt).double(), W[:, t].double(), S[:, t].double())
    tot, reg, ent, nn_ = 0.0, 0.0, 0.0, 0
    for t in range(4, M, 3):                                             # every third hour, the first hours after the random start are left out
        q, book, bad = G.act(d, Ss[t], W[:, t], S[:, t], C[:, t], vt, table=Y[:, t]); q = torch.where(bad, torch.full_like(q, 1e9), q); lp = torch.log_softmax(-(q - q.detach().min(1, keepdim=True).values) / tau, 1); pi = lp.exp(); b = torch.where(bad, torch.zeros_like(book), book); lo = torch.where(bad, torch.full_like(book, 1e12), book).min(1, keepdim=True).values
        x = (pi * torch.where(bad, torch.zeros_like(b), b - lo)).sum(1); tot = tot + x.mean(); reg = reg + (torch.where(bad, torch.full_like(book, 0.0), book - lo).gather(1, q.argmin(1, keepdim=True))).mean().detach(); ent = ent - (pi * lp.clamp(min=-50)).sum(1).mean().detach(); nn_ += 1
    return tot / nn_ / 100.0, [tot.detach() / nn_, reg / nn_, ent / nn_]


def diffs(V, f, Ch):
    dH = (f[1:] - f[:-1])[None, :, None, None, None] * Ch.view(-1, 1, 1, 1, 1)
    return (V[:, 1:] - V[:, :-1]) / dH / 20.0, (V[:, :, 1:] - V[:, :, :-1]) / 200.0, (V[:, :, :, 1:] - V[:, :, :, :-1]) / 100.0


class VActor:
    def __init__(self, st, G, net, yr, dmap):
        self.st, self.G, self.net, self.yr, self.dmap = st, G, net, yr, dmap

    @torch.no_grad()
    def __call__(self, roll, k):
        st, rows = self.st, roll.rows; t = roll.t(k)
        made = (roll.acc["m_MeOH"] / 1000.0).float()
        vt = P.C_SHORT * self.yr.Pshort(st.caps[rows], t, self.yr.req[rows] - made)
        C = self.net(window(st, rows, t), st.caps[rows], ahead24(st, rows, t) if self.net.fut else None); w, s = st.cf_wind[rows, t], st.cf_pv[rows, t]
        a = self.G.act(self.dmap[st.design[rows]], roll.s, w, s, C, vt)
        return a.double() if self.G.joint else dispatch(roll.sim, roll.s, a.double(), w, s)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--load", action="store_true"); ap.add_argument("--hours", type=float, default=9.0)
    ap.add_argument("--B", type=int, default=32); ap.add_argument("--L", type=int, default=168); ap.add_argument("--nH", type=int, default=48); ap.add_argument("--every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--ema", type=float, default=0.99)
    ap.add_argument("--charge", action="store_true"); ap.add_argument("--size", action="store_true"); ap.add_argument("--wide", action="store_true", help="Ew: rl1/gapmap/wide.py"); ap.add_argument("--fine", type=int, default=0, help="Ew2, batch 28: tank intervals above 80 % cut into this many"); ap.add_argument("--back", action="store_true", help="with --fine: the top keeps its old share of the loss"); ap.add_argument("--big", type=float, default=0.0, help="plants with tanks above this many kg twice as often, weight one half"); ap.add_argument("--true24", action="store_true"); ap.add_argument("--branch", action="store_true"); ap.add_argument("--policy", action="store_true"); ap.add_argument("--tau", type=float, default=30.0); ap.add_argument("--init", default="", help="continue from this checkpoint")
    ap.add_argument("--years", default="", help="common test: train on these source years only, no internal test, checkpoints _u{u}"); ap.add_argument("--qtag", default="Q24"); ap.add_argument("--updates", type=int, default=0, help="learning rate by updates of this many instead of by time"); ap.add_argument("--stop", type=int, default=0)
    ap.add_argument("--jitter", type=float, default=0.0, help="test only: relative noise on the targets, to see how rounding grows"); ap.add_argument("--slow", action="store_true", help="old hour-by-hour sweep"); ap.add_argument("--seven", action="store_true", help="N7: N5 + need and room, long calms three times as often"); ap.add_argument("--tune", type=int, default=0, help="with --init: this many more updates from the checkpoint on, a third of the learning rate of its place in the schedule"); ap.add_argument("--full", action="store_true", help="with --tune: the full learning rate of its place in the schedule, i.e. the training goes on"); ap.add_argument("--focus", action="store_true", help="half of the paths on the plants 0 3 9 15 24"); ap.add_argument("--rich", action="store_true", help="N1: paths at or before calms of 85 h and more ten times as often, weight 1/10"); ap.add_argument("--long", type=int, default=0, help="N2: long past and own outlook as inputs; number of the fold"); ap.add_argument("--two", action="store_true", help="N5: with --own, the two-level outlook (rl1/n5.py)"); ap.add_argument("--own", type=int, default=0, help="N4: outlook of the own module (rl1/n4.py) as input; number of the fold")
    a = ap.parse_args(); dev = "cuda"; OUT.mkdir(exist_ok=True); torch.manual_seed(a.seed); globals()["QTAG"] = a.qtag; assert not a.years or (a.updates and a.stop and (a.init or a.qtag != "Q24"))
    from .data import load
    from .eval2 import run
    from .fair import virtual
    from .critic import Year, COUT
    pk = load(); st = Store(dev, pk)
    prof = torch.load(P.ROOT / "out" / "eval_annual" / "_profile.pt"); share, rlo, rhi = prof["share"].to(dev), prof["rlo"], prof["rhi"]
    y0 = torch.load(COUT / "year_F0_tb72_600.pt", map_location=dev)
    va = torch.nonzero(st.is_val).flatten(); seen = torch.unique(st.design[~st.is_val]); alld = torch.unique(st.design)
    first = torch.stack([torch.nonzero(st.design == x).flatten()[0] for x in alld]); caps = st.caps64[first]
    dmap = torch.full((int(alld.max()) + 1,), -1, device=dev); dmap[alld] = torch.arange(len(alld), device=dev); trd = dmap[seen]
    gen = torch.Generator(device=dev).manual_seed(a.seed); allc = caps
    if a.size: P.N_MAX = 16; allc = torch.cat([caps, new_plants(64 if a.smoke else 4096, gen, dev)]); trd = torch.arange(len(caps), len(allc), device=dev)
    if a.wide: from .gapmap.wide import plants as wide; assert a.years and not a.size and not a.focus; allc = torch.cat([caps, wide(caps, trd, 64 if a.smoke else 4096, gen, dev)]); trd = torch.arange(len(caps), len(allc), device=dev); print("wide plants, smallest and largest:", allc[trd].amin(0).tolist(), allc[trd].amax(0).tolist(), flush=True)
    G = Grid(Plants(allc), a.nH, joint=not a.load); capf = allc.float(); G48 = G
    if a.fine: from .design.fine import Fine; assert a.years and not a.load and not a.charge and not a.init; G = Fine(Plants(allc), a.nH, k=a.fine); print("tank levels", len(G.f), "above 80 %:", [round(x, 4) for x in G.f[G.f > .8].tolist()], "share of the tank loss from", round(float(G.f[G.i0]), 3), "on:", round(float((G.wi[G.i0:].sum() if a.back else torch.tensor(float(len(G.wi) - G.i0))) / len(G.wi)), 3), flush=True)
    big = 1.0 + (capf[trd][:, 4] > a.big).float() if a.big else None; big is None or print("plants with a large tank:", float((big > 1).float().mean()), flush=True)
    ex = torch.tensor(HELD + (2014, 2015), device=dev)
    wid = torch.nonzero(~st.w_val & ~(st.source_year[st.w_run][:, None] == ex[None]).any(1)).flatten()                # weather series, siblings included
    if a.years: ys = [int(x) for x in a.years.split(",")]; assert not set(ys) & {2014, 2015}; wid = torch.nonzero(~st.w_val & torch.isin(st.source_year[st.w_run], torch.tensor(ys, device=dev))).flatten(); print("trains on the source years", sorted(set(st.source_year[st.w_run[wid]].tolist())), "encoder", a.qtag, flush=True)
    hw = torch.tensor([next(x for x in torch.nonzero(st.is_real & ~st.is_val).flatten().tolist() if int(st.source_year[x]) == y) for y in HELD])
    dr = torch.stack([torch.nonzero(st.design == x).flatten()[0] for x in seen]).cpu()
    stH = Store(dev, virtual(pk, hw, dr)[0]); hrows = torch.arange(len(stH.n), device=dev); yH, yV = Year.from_state(stH, y0), Year.from_state(st, y0)
    net = VNet(G, capf[trd].mean(0), capf[trd].std(0).clamp(min=1e-6), a.charge, 48 if a.true24 else LDIM if a.long else (133 if a.seven else 109 if a.two else 36) if a.own else 0).to(dev)
    if a.init:
        ck = torch.load(OUT / f'{a.init}.pt', map_location=dev); miss = net.load_state_dict(ck['model'], strict=False); print('continued from', a.init, 'update', ck['u'], 'not in it:', len(miss.missing_keys), 'unexpected:', len(miss.unexpected_keys))
        if a.charge: net.coefw.load_state_dict(net.coef.state_dict())
    ema = copy.deepcopy(net).requires_grad_(False)
    std = {q: v for q, v in VNet(G48, net.cmu, net.csd, False, 0).to(dev).state_dict().items() if q in ('xy', 'c0')} if a.fine else {}          # saved with the usual levels
    if a.rich or a.long:
        assert a.years and not (a.charge or a.branch or a.policy or a.size or a.true24)
        from .longview import Past, Long, checks
        X = Long(st, wid, caps, wid, a.long, ys) if a.long else Past(st, wid, caps, wid); checks(st, X)
        if a.rich: RI = X.rich(a.L - 24); print(f"start hours at or before a long calm: {torch.stack([RI[i, :, :int(X.n[i])].float().mean() for i in range(len(wid))]).mean():.3f}", flush=True)
        if not a.long: X.L = X.cw = X.cs = None
        torch.cuda.empty_cache()
    if a.own:
        assert a.years and not (a.charge or a.branch or a.policy or a.size or a.true24 or a.rich or a.long)
        from .n4 import OO
        if a.seven: from .n7 import Outlook, rich, TIMES
        elif a.two: from .n5 import Outlook
        else: from .n4 import Outlook
        while (OO / ("HOLD5" if a.two else "HOLD")).exists(): time.sleep(10)                        # the fit of the outlooks is being renewed
        O = Outlook(st, wid, a.own, ys); rw = wid[O.S.real]; print('N5' if a.two else 'N4', f"{len(rw)} real series with the module's own outlook, on a quarter of the paths", flush=True)
        if a.seven: RI = rich(st, wid, O.K, a.L - 24); print(f'N7: need and room added; start hours at or before a calm of 48 h {RI.float().mean():.3f}, drawn {TIMES:.0f} times as often', flush=True)
    enc = [p for n, p in net.named_parameters() if n.startswith(("enc", "inp", "pos"))]; rest = [p for n, p in net.named_parameters() if not n.startswith(("enc", "inp", "pos"))]
    opt = torch.optim.Adam([dict(params=enc, lr=1e-4), dict(params=rest, lr=1e-3)]); base = [1e-4, 1e-3]
    if not a.size: gen = torch.Generator(device=dev).manual_seed(a.seed)
    print(f"{a.tag}: {'load only + layer' if a.load else 'joint action'}, {len(wid)} train weather series (left out {HELD}, never used 2014 / 2015), {len(trd)} plants, B {a.B} x {a.L} h, grid {G.shape}, {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters", flush=True)

    def test(u, val):
        net.eval(); o = run(stH, VActor(stH, G, ema, yH, dmap), hrows, share, rlo, rhi); c = o["cost_usd_t"].double().mean().item()
        print(f"   after {u}: left-out train years x 25 plants {line(o)}", flush=True)
        if val:
            v = run(st, VActor(st, G, ema, yV, dmap), va, share, rlo, rhi); un = v["unseen"]
            print(f"   after {u}: VAL (reported only) all {line(v)} || seen {v['cost_usd_t'][~un].mean():.1f} unseen {v['cost_usd_t'][un].mean():.1f}", flush=True)
            torch.save(v, OUT / f"{a.tag}_val_u{u}.pt")
        net.train(); return c

    if a.branch: ch8 = Chain(st)
    if a.policy: assert a.init and not a.load
    t0, u, best, acc = time.time(), 0, 1e9, []; u0 = 0
    if a.tune: assert a.init and a.years and ck['years'] == a.years; u = u0 = ck['u']; a.stop = u0 + a.tune; gen = torch.Generator(device=dev).manual_seed(a.seed + 1000 + u0); print(f'tuning: updates {u0} to {a.stop}, {"the full" if a.full else "a third of the"} learning rate, half of the paths on five plants: {a.focus}', flush=True)
    def plants(n):
        d = trd[torch.randint(len(trd), (n,), generator=gen, device=dev)]
        if a.focus: f5 = torch.tensor([0, 3, 9, 15, 24], device=dev); d[::2] = f5[torch.randint(5, (len(d[::2]),), generator=gen, device=dev)]
        return d
    if not a.smoke and not a.years:
        best = test(0, False); torch.save(dict(model=ema.state_dict(), u=0, held=best), OUT / f"{a.tag}.pt")
    every = 10 if a.smoke else a.every

    def keep(u):
        if a.years: torch.save(dict(model={**ema.state_dict(), **std}, u=u, fine=a.fine, back=a.back, big=a.big, years=a.years, long=a.long, own=a.own, two=a.two, seven=a.seven), OUT / f"{a.tag}_u{u}.pt"); return 0.0
        c = test(u, (u // every) % 4 == 0 or a.smoke); torch.save(dict(model=ema.state_dict(), u=u, held=c), OUT / f"{a.tag}_last.pt")
        if a.size and a.policy: torch.save(dict(model=ema.state_dict(), u=u, held=c), OUT / f"{a.tag}_u{u}.pt")      # chosen later on new sizes, not on the old plants
        if c < best: torch.save(dict(model=ema.state_dict(), u=u, held=c), OUT / f"{a.tag}.pt")
        return min(c, best)

    jg = torch.Generator(device=dev).manual_seed(int(a.jitter * 1e9))
    while True:
        fr = u / a.updates if a.updates else (time.time() - t0) / (a.hours * 3600)
        if a.stop and u >= a.stop: break
        if fr >= 1 or (a.smoke and u >= 10): break
        for g, b in zip(opt.param_groups, base): g["lr"] = b * (1 / 3 if a.tune and not a.full else 1) * min(1.0, (u - u0 + 1) / 100) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * fr)))
        if a.branch:
            loss, L = branch_loss(st, G, net, ema, ch8, wid, trd, capf, gen); opt.zero_grad(set_to_none=True); loss.backward(); gn = nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); u += 1
            step_end(ema, net, a, u, acc, L, gn, t0)
            if u % every == 0: best = keep(u)
            continue
        w = wid[torch.randint(len(wid), (a.B,), generator=gen, device=dev)]; r = st.w_run[w]; d = plants(a.B)
        if a.big: j = torch.multinomial(big, a.B, True, generator=gen); d = trd[j]; pw = big.mean() / big[j]
        ts = (torch.rand(a.B, generator=gen, device=dev) * st.n[r]).long(); T = (ts[:, None] + torch.arange(a.L, device=dev)[None]) % st.n[r][:, None]
        if a.own:                                           # a quarter of the paths: real years with the real outlook; the rest: any series, drawn outlook of a random quality
            n_ = a.B // 4; w = torch.cat([rw[torch.randint(len(rw), (n_,), generator=gen, device=dev)], w[n_:]]); r = st.w_run[w]; ts = (torch.rand(a.B, generator=gen, device=dev) * st.n[r]).long(); T = (ts[:, None] + torch.arange(a.L, device=dev)[None]) % st.n[r][:, None]
            if a.seven:                                     # both groups: 1024 candidates per path, drawn by TIMES if at or before a long calm, weight = 1 / (relative chance), mean of the weights over the candidates = 1
                R_, D_, T_, P_ = [], [], [], []
                for pool, m_ in ((rw, n_), (wid, a.B - n_)):
                    c_ = 1024 * m_; w_ = pool[torch.randint(len(pool), (c_,), generator=gen, device=dev)]; d_ = plants(c_); t_ = (torch.rand(c_, generator=gen, device=dev) * st.n[st.w_run[w_]]).long(); q = 1.0 + (TIMES - 1) * RI[O.S.pos[w_], d_, t_].float(); j = torch.multinomial(q, m_, generator=gen); R_.append(w_[j]); D_.append(d_[j]); T_.append(t_[j]); P_.append(q.mean() / q[j])
                w, d, ts, pw = [torch.cat(x) for x in (R_, D_, T_, P_)]; r = st.w_run[w]; T = (ts[:, None] + torch.arange(a.L, device=dev)[None]) % st.n[r][:, None]
        if a.rich:                                          # 4096 uniform candidates, B of them drawn with ten times the chance if rich; weight = 1 / (relative chance)
            n_ = 4096; w = wid[torch.randint(len(wid), (n_,), generator=gen, device=dev)]; r = st.w_run[w]; d = trd[torch.randint(len(trd), (n_,), generator=gen, device=dev)]; ts = (torch.rand(n_, generator=gen, device=dev) * st.n[r]).long(); q = 1.0 + 9.0 * RI[X.pos[w], d, ts].float()
            j = torch.multinomial(q, a.B, generator=gen); r, d, ts, pw = r[j], d[j], ts[j], q.mean() / q[j]; T = (ts[:, None] + torch.arange(a.L, device=dev)[None]) % st.n[r][:, None]
        rr = r[:, None].expand_as(T); cp = capf[d]
        win = window(st, rr.reshape(-1), T.reshape(-1)); cc = cp[:, None].expand(a.B, a.L, 5).reshape(-1, 5)
        ah = ahead24(st, rr.reshape(-1), T.reshape(-1)) if a.true24 else X(rr.reshape(-1), T.reshape(-1), d[:, None].expand(a.B, a.L).reshape(-1)) if a.long else None; sh = (a.B, a.L) + G.shape; M = a.L - 24
        if a.own:
            e_ = lambda x: x[:, None].expand((a.B, a.L) + x.shape[1:]).flatten(0, 1); ah = O(O.S.pos[e_(w)], T.reshape(-1), e_(torch.rand(a.B, generator=gen, device=dev)), e_(torch.randint(8760, (a.B,), generator=gen, device=dev)), e_(torch.arange(a.B, device=dev) < n_), *([e_(d)] if a.seven else []))
        if a.charge: C, Wn = net(win, cc, ah, True); C, Wn = C.view(sh), Wn.view(sh)
        else: C = net(win, cc, ah).view(sh)
        with torch.no_grad():
            Cd = C.detach(); Y = torch.empty_like(Cd); rel = lambda x: x - x[..., :1, :1, :1, :]
            if a.charge:
                Cs, Ws = ema(win, cc, ah, True); Cs, Ws = rel(Cs.view(sh)), rel(Ws.view(sh)); J = Cs[:, -1]; look = (u + 1) % (5 if a.smoke else 50) == 0
                if look: Jr = J; Yr = torch.empty_like(Y)
            else: J = ema(win.view(a.B, a.L, 48, 6)[:, -1], cp, None if ah is None else ah.view(a.B, a.L, -1)[:, -1])
            W, S = st.cf_wind[rr, T], st.cf_pv[rr, T]
            if not a.charge and not a.load and not a.slow: from .fast import sweep; Y = sweep(G, d, W, S, Cd, J); Y = Y * (1 + a.jitter * torch.randn(Y.shape, device=dev, generator=jg)) if a.jitter else Y        # same targets as the loop below, checked in rl1/fast.py
            else:
              for t in range(a.L - 1, -1, -1):
                Y[:, t] = J
                J = G.follow(d, W[:, t], S[:, t], Cd[:, t], J); J = J - J[:, :1, :1, :1]
                if a.charge and look: Yr[:, t] = Jr; Jr = rel(G.follow(d, W[:, t], S[:, t], Cd[:, t], Jr))
                if a.charge and t > 0: J = J - (Cs[:, t] - Ws[:, t - 1])
        # M:                                                                      # the last day carries hardly any new information
        ch = cp[:, None, 4].expand(a.B, M).reshape(-1)
        lw = [g.view(1, -1, 1, 1, 1) for g in (G.wi, G.wl, G.wl)] if a.back else [1.0] * 3; L = [(((x - y) ** 2 * g).reshape(a.B, -1).mean(1) * (pw if a.rich or a.seven or a.big else 1.0)).mean() for x, y, g in zip(diffs(C[:, :M].flatten(0, 1), G.f, ch), diffs(Y[:, :M].flatten(0, 1), G.f, ch), lw)]
        loss = L[0] + 0.02 * L[1] + 0.005 * L[2]            # about the same weight per USD of a one-hour decision (100 kg of tank, one load level, one level of warm modules)
        if a.charge:
            X = [((x - y) ** 2).mean() for x, y in zip(diffs(Wn[:, :M].flatten(0, 1), G.f, ch), diffs(Cs[:, 1:M + 1].flatten(0, 1), G.f, ch))]; loss = loss + X[0] + 0.02 * X[1] + 0.005 * X[2]
            if look:
                with torch.no_grad():
                    df = lambda x: diffs(x.flatten(0, 1), G.f, ch)[0] * 20; e0, e1, z = df(Yr[:, :M] - Cs[:, :M]), df(Y[:, :M] - Cs[:, :M]), df(Cs[:, 1:M + 1] - Ws[:, :M])
                    wd = win.view(a.B, a.L, 48, 6)[:, :M, -24:, 0].mean(2).reshape(-1); k = wd.argsort().chunk(3); zz = z.mean((1, 2, 3, 4))
                    print(f"   charge at {u + 1}: value of a kg of hydrogen, spread of target minus slow network {e0.std():.2f} without, {e1.std():.2f} with charge USD/kg (variance x {(e1.var() / e0.var()):.2f}) | one-hour charge spread {z.std():.2f}, mean {zz.mean():+.3f}, after calm / middle / windy days {' / '.join(f'{zz[i].mean():+.3f}' for i in k)} USD/kg | loss of W {X[0].item():.4f}", flush=True)
        if a.policy: loss, L = policy_loss(st, G, C, Y, W, S, d, gen, M, a.tau)
        opt.zero_grad(set_to_none=True); loss.backward(); gn = nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); u += 1
        step_ema(ema, net, a, u)
        acc.append([x.item() for x in L] + [float(gn)])
        if u % (5 if a.smoke else 50) == 0:
            m = torch.tensor(acc).mean(0); acc = []; pr = (Cd[..., 0, 0, 0, -1] - Cd[..., a.nH // 4, 0, 0, -1]).mean() / (G.f[a.nH // 4] * cp[:, 4].mean())
            print(f"u {u} loss tank {m[0]:.4f} load {m[1]:.4f} warm {m[2]:.4f} |g| {m[3]:.2f} | value of hydrogen at price 5000, fill 0-{float(G.f[a.nH // 4]):.2f}: {pr:.1f} USD/kg | {(time.time() - t0) / (u - u0):.2f} s/update", flush=True)
        if (u - u0) % every == 0: best = keep(u)
    if a.years: print("done", u, f"{time.time() - t0:.0f} s, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True); return
    c = test(u, True); torch.save(dict(model=ema.state_dict(), u=u, held=c), OUT / f"{a.tag}_last.pt")
    if c < best: torch.save(dict(model=ema.state_dict(), u=u, held=c), OUT / f"{a.tag}.pt")
    ck = torch.load(OUT / f"{a.tag}.pt", map_location=dev); ema.load_state_dict(ck["model"]); v = run(st, VActor(st, G, ema, yV, dmap), va, share, rlo, rhi); un = v["unseen"]
    torch.save(v, OUT / f"{a.tag}_val.pt")
    print(f"RESULT {a.tag} (update {ck['u']}, chosen on the left-out train years {ck['held']:.1f}) VAL all {line(v)} || seen {line(v, ~un)} || unseen {line(v, un)} | peak memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
