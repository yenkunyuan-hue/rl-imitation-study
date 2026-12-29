"""C refitted on S1-min's own play. C closes every course of S1-min; so far C = E, learned from E's own play. Here C = E + g; g sees the same things (own past 48 h, calendar, sizes, tonne price, state) and is fitted on plays of S1-min itself.
Plays: training years only (1981-2004 with cross-fitted courses, and the fold's training years); no siblings, because no courses exist for them. Paired starts: 4 states (tank, load, warm modules) under the same weather, plant, price and battery level, H hours, closed by the C of the round before.
Target: differences between the four of (realised cost - C_E at the start). Two rounds, the second played and closed with round 1.
usage: python -m rl1.cfit plays|fit --fold 3 --round 1 [--n 40] [--hours 168]     -> out/p15/cplay_{k}_r{r}_{part}.pt, out/batch6-style file out/p15/C_{k}_r{r}.pt; exam: python -m rl1.s1 run ... --min --cfit r2"""
import argparse, math, time
import torch
import torch.nn as nn
from . import params as P
from .fast import hours as hours_, least1
from .p15 import EH, K, NFULL, NMIN, PO, STEP, SV, World, calendar, draw, grid1, grid_xy, pools, xy
from .qpred import window_of
from .sim import Sim


class NetC(nn.Module):
    def __init__(self, cmu, csd, D=64, far=0, sh=0):
        super().__init__(); self.far, self.sh = far, sh; self.register_buffer("cmu", cmu.float()); self.register_buffer("csd", csd.float()); self.f = nn.Sequential(nn.Linear(105 + far, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, D)); self.b = nn.Sequential(nn.Linear(11 + sh, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, D)); nn.init.zeros_(self.f[-1].weight); nn.init.zeros_(self.f[-1].bias)

    def coef(self, pw, ps, cal, cap, o=None):
        if self.far and not self.sh and o.shape[1] > 100:                  # arm avg: g learned with the true energies, here averaged over the 256 courses, o [B,256 x 3]
            z = torch.cat([pw * 2 - 0.7, ps * 3 - 0.3, cal, (cap - self.cmu) / self.csd], 1); l = self.f[0]; h = nn.functional.linear(z, l.weight[:, :z.shape[1]], l.bias)[:, None] + nn.functional.linear(o.view(len(o), -1, self.far) - 1, l.weight[:, z.shape[1]:]); return self.f[1:](h).mean(1)
        return self.f(torch.cat([pw * 2 - 0.7, ps * 3 - 0.3, cal, (cap - self.cmu) / self.csd] + ([o[:, :self.far] - 1] if self.far else []), 1))

    def grid(self, G, pw, ps, cal, cap, vt, o=None): return SV * torch.einsum("bn,bgn->bg", self.coef(pw, ps, cal, cap, o), self.b(grid_xy(G, vt) if not self.sh else torch.cat([grid_xy(G, vt), o[:, self.far:].view(len(vt), self.sh, -1).transpose(1, 2)[:, :, None, None].expand(-1, -1, len(G.m), len(G.fa), -1).reshape(len(vt), -1, self.sh)], 2))).view(len(vt), len(G.f), len(G.m), len(G.fa))


class NetL:
    """the small g (28 Dec, 02:10): V + g = V with its slopes multiplied by F = 1 + sum theta f, clipped to .5 .. 2; f = what the arm sees of the time after the course, energy of the last 24 h and of the 24 h before, tonne price, tank fill (arm def: share of courses above the fill), standardised on the fold's training years"""
    def __init__(self, W, arm, z=None): self.arm, self.far, self.z, self.f = arm, FAR[arm], z, W.G6.f.float(); self.mw, self.ms = W.st.cf_wind[W.tr, :8760].float().mean(), W.st.cf_pv[W.tr, :8760].float().mean(); self.clip = [0.0, 0]; self.lim = (0.5, 2.0)

    def feats(self, pw, ps, cap, vt, o):
        """-> [B,n1] the same at every fill, [B,n2,48] along the tank; raw"""
        m = self.mw * cap[:, 0] + self.ms * cap[:, 1]; e = (pw * cap[:, :1] + ps * cap[:, 1:2]) / m[:, None]; F = [e[:, -24:].mean(1), e[:, :24].mean(1), vt.float() / 5000]
        F += [o[:, i] for i in range(3)] + [o[:, 6 + i] - o[:, 3 + i] for i in range(3)] if self.arm in ("out", "def", "o48") else [o[:, i] for i in range(self.far)]
        if self.arm == "def": F += [o[:, i] for i in range(9, 13)]
        return torch.stack(F, 1), torch.stack([self.f[None].expand(len(o), -1)] + ([o[:, 13:61], o[:, 61:109]] if self.arm == "def" else []), 1)

    def std(self, a, b): z = self.z; one = torch.ones(len(a), 1, device=a.device); return torch.cat([one, (a - z["ma"]) / z["sa"]], 1), (b - z["mb"][None, :, None]) / z["sb"][None, :, None]

    def scaled(self, V, x):
        """V [B,48,6,5] with its slopes times x [B] or [B,48]: the empty tank keeps the load differences times the factor there"""
        x = x if x.dim() == 2 else x[:, None].expand(-1, len(self.f)); V = (V - V[:, :1, :1, :1]).float(); d = V[:, 1:] - V[:, :-1]; return torch.cat([V[:, :1] * x[:, :1, None, None], V[:, :1] * x[:, :1, None, None] + (d * ((x[:, 1:] + x[:, :-1]) / 2)[:, :, None, None]).cumsum(1)], 1)

    def terms(self, V, pw, ps, cap, vt, o): a, b = self.std(*self.feats(pw, ps, cap, vt, o)); return [self.scaled(V, a[:, i]) for i in range(a.shape[1])] + [self.scaled(V, b[:, i]) for i in range(b.shape[1])]

    def factor(self, pw, ps, cap, vt, o): a, b = self.std(*self.feats(pw, ps, cap, vt, o)); n = a.shape[1]; th = self.z["th"].float(); return 1 + (a @ th[:n])[:, None] + torch.einsum("bnf,n->bf", b, th[n:])

    def add(self, V, pw, ps, cap, vt, o): F = self.factor(pw, ps, cap, vt, o); G = F.clamp(*self.lim); self.clip[0] += (F != G).float().mean().item(); self.clip[1] += 1; return self.scaled(V, G) - V


class NetS(NetL):
    """arm mix (28 Dec): A2's small g on hours 27-48 and 49-72 only + theta x mean over the 256 courses of g_true(s, energies of course j in these hours); g_true = 3 networks learned with the TRUE energies (rl1/avg.py). o = [the outlook 10, the courses 256 x 2]"""
    USE = [0, 1, 2, 3, 4, 6, 7]          # of NetL's numbers: energy of the last 24 h and of the 24 h before, tonne price, mean and range of the two blocks

    def __init__(self, W, z, nets): super().__init__(W, "out", z); self.nets, self.W, self.far = nets, W, 10

    def feats(self, pw, ps, cap, vt, o): a, b = super().feats(pw, ps, cap, vt, o); return a[:, self.USE], b

    def factor(self, pw, ps, cap, vt, o): th = self.z["th"]; self.z["th"] = th[:-1]; F = super().factor(pw, ps, cap, vt, o[:, :10]); self.z["th"] = th; return F

    def add(self, V, pw, ps, cap, vt, o, cal=None): return super().add(V, pw, ps, cap, vt, o) + self.z["th"][-1].float() * sum(n.grid(self.W.G6, pw, ps, cal, cap, vt, o[:, 10:]) for n in self.nets) / len(self.nets)


def cal_of(hod, doy): a, b = hod * (2 * math.pi / 24), doy * (2 * math.pi / 365.25); return torch.stack([a.sin(), a.cos(), b.sin(), b.cos()], 1).float()


def load(k, r, dv, pre="C", W=None):
    o = torch.load(PO / f"{pre}_{k}_r{r}.pt", map_location=dv)
    if "nets" in o:
        N = []
        for q in o["nets"]: n = NetC(q["cmu"], q["csd"], far=2).to(dv).eval(); n.load_state_dict(q); N.append(n.requires_grad_(False))
        return NetS(W, o, N)
    if "th" in o: return NetL(W, o["arm"], o)
    n = NetC(o["net"]["cmu"], o["net"]["csd"], far=o["net"]["f.0.weight"].shape[1] - 105, sh=o["net"]["b.0.weight"].shape[1] - 11).to(dv).eval(); n.load_state_dict(o["net"]); return n.requires_grad_(False)


FAR = dict(out=9, true=3, month=5); FAR["def"] = 13; FAR["o48"] = 9; FAR["avg"] = 3; FAR["mix"] = 10; END = lambda arm: 50 if arm == "o48" else 26          # last hour of the course after the issue; o48: g for a 48-h course
H2 = 168          # last hour of the deficit at the contract pace
TAG = dict(out="o", true="t", month="m"); TAG["def"] = "d"; TAG["o48"] = "p"; TAG["avg"] = "a"; TAG["mix"] = "x"


def share_at(G, o, x):
    """share of courses whose deficit exceeds the tank's content, o [B,48] on the grid, at the fills x [B,j]"""
    i = torch.bucketize(x.contiguous(), G.f[1:-1].float().contiguous()); f = G.f.float(); u = ((x - f[i]) / (f[i + 1] - f[i])).clamp(0, 1); return o.gather(1, i) * (1 - u) + o.gather(1, i + 1) * u


@torch.no_grad()
def after(W, y, t0, d, arm="out"):
    """input of g for the time after the course, by arm (batch 17). out: below. true: the TRUE energy of hours 27-48, 49-72, 73-168. month: also days 8-14 and 15-30. def: out + hydrogen deficit of hours 27-168: per course the content the tank needs at hour 26 to feed the methanol plant at minimum load without a gap, as share of the tank: mean, 90 % (at most 3), and the share of courses above every fill of the grid [48]"""
    if arm == "out": return after_(W, y, t0, d)[0]
    if arm == "def": return after_(W, y, t0, d, True)[1]
    if arm == "avg": return after_(W, y, t0, d, False, False, True)
    if arm == "mix": return torch.cat([after_(W, y, t0, d)[0], after_(W, y, t0, d, False, False, True).view(len(y), -1, 3)[:, :, :2].flatten(1)], 1)
    if arm == "o48": return after_(W, y, t0, d, False, True)[0]
    c = W.cap[d]; tw, ts = W.truth(y, t0, 720 if arm == "month" else 168); e = tw * c[:, :1] + ts * c[:, 1:2]; m = W.st.cf_wind[W.tr, :8760].float().mean() * c[:, 0] + W.st.cf_pv[W.tr, :8760].float().mean() * c[:, 1]; return torch.stack([e[:, a:b].mean(1) for a, b in ((26, 48), (48, 72), (72, 168)) + (((168, 336), (336, 720)) if arm == "month" else ())], 1) / m[:, None]


@torch.no_grad()
def after_(W, y, t0, d, deficit=False, late=False, each=False):
    """what the courses issued at t0 say of the time after S1-min's course (it ends at t0 + 26): plant energy of ALL 256 courses as share of the training years' mean, hours 27-48, 49-72, 73-168: mean, 10 %, 90 % over the courses [B,9]; last column: mean of the 24 hours after the course"""
    assert (t0 % STEP == 0).all(); j = t0 // STEP; dv = W.dv; x = W.st.cf_pv; c = W.cap[d]; w, dm = W.Hw[y, j].float() / 255, W.Dw[y, j].float() / 255; ix = W.Sx[y, j].long(); r = W.tr[ix // 31]; h0 = (t0[:, None, None] + 1 + 24 * torch.arange(7, device=dv) + 24 * (ix % 31 - 15)) % 8760
    s3 = x[r[:, :, :3, None], (h0[:, :, :3, None] + torch.arange(24, device=dv)) % 8760].float().flatten(2); s4 = W.cum[1][ix[:, :, 3:] // 31, h0[:, :, 3:] + 24]; e = w * c[:, :1, None] + s3 * c[:, 1:2, None]; e4 = dm[:, :, 3:] * c[:, :1, None] + s4 * c[:, 1:2, None]; m = (W.st.cf_wind[W.tr, :8760].float().mean() * c[:, 0] + x[W.tr, :8760].float().mean() * c[:, 1])[:, None]
    v = torch.stack([e[:, :, 50:72].mean(2), e4[:, :, :2].mean(2), e4[:, :, 2:].mean(2)] if late else [e[:, :, 26:48].mean(2), e[:, :, 48:72].mean(2), e4.mean(2)], 2) / m[..., None];          # late: hours 51-72, 73-120, 121-168
    if each: return v.flatten(1)
    q = v.sort(1).values; n = v.shape[1]; o = torch.cat([v.mean(1), q[:, round(0.1 * n)], q[:, round(0.9 * n)], e[:, :, 26:50].mean((1, 2))[:, None] / m], 1)
    if not deficit: return o, None
    A, S = [], []
    for need, h2, last in ((NMIN, P.GAMMA * P.M_MIN, 168), (NFULL, P.GAMMA * P.D_MEOH, H2)): top = -(c[:, 2:3, None] * P.M_PEM / EH - h2); u = lambda x, k: torch.maximum((need - x) / EH, top) * k; D = torch.cat([u(e[:, :, 26:], 1)] + ([u(e4, 24)] if last > 72 else []), 2).cumsum(2).amax(2).clamp(min=0) / c[:, 4:5]; D = D.clamp(max=3); A += [D.mean(1, keepdim=True), D.sort(1).values[:, round(0.9 * n)][:, None]]; S.append((D[:, None] > W.G6.f.float()[None, :, None]).float().mean(2))          # at minimum load, and at the contract pace of 1 t of methanol an hour
    return o, torch.cat([o[:, :9]] + A + S, 1)


class Smin:
    """value after the hour for the play: as S1-min in rl1/s1.py (24 h, minimum along each of the 17 courses, renewed every 3 h), closed by E + g"""
    def __init__(self, W, net, n4=False, fac=None, hours=24, mix=None, arm='out', shuffle=False, truth=None):
        """truth (diagnosis only, uses the future): 'all' = one course, the true weather; 'day1' = hours 1-24 of every course true, the rest as predicted
        n4: closed by N4 with the windows from the hours after the course (all 256 courses, the same for the 17), as the sweeps of P-single; fac: factors on the tank slope of E
        mix {24: P, ..}, P [B,17,17] = p(j|k): the value after that hour of the issue is averaged over the courses j before course k goes on backwards; {} = every course for itself; P = 'equal': the weights of the 17 courses for every k"""
        hours = 48 if arm == "o48" else hours; assert hours == 24 or (hours == 48 and arm == "o48") or (net is None and not n4 and fac is None); self.W, self.net, self.key, self.n4, self.fac, self.hours, self.mix = W, net, None, n4, fac, hours, mix or {}; self.arm = arm; self.truth = truth; self.g = torch.Generator(device=W.dv).manual_seed(17) if shuffle else None          # shuffle: at the end of a course the networks see the day 1 of another course of the issue, the state stays

    def clips(self): return f' factor clipped {100 * self.net.clip[0] / max(1, self.net.clip[1]):.2f} % |' if isinstance(self.net, NetL) else ''

    def close(self, y, t, d, vt):
        W = self.W; C = W.cbar(y, t, d, vt); r = W.row[y]; return C if self.net is None else C + self.net.grid(W.G6, *W.past(y, t), cal_of(W.st.hod[r, t], W.st.doy[r, t]), W.cap[d], vt)

    @torch.no_grad()
    def __call__(self, y, t, d, vt):
        q = int(t[0]) % STEP; assert (t % STEP == q).all()
        if self.key is None or not torch.equal(self.key, t - q): self.key = t - q; self.J = self.renew(y, t - q, d, vt)
        return self.J[q]

    def renew(self, y, t, d, vt, part=None):
        part = part or (24 if self.hours == 24 else 9)          # longer courses: four plays share a card
        L = min(self.hours + STEP - 1, 168); W, G = self.W, self.W.G6; w, s, wt = W.courses(y, t, d, self.hours > 24); w, s = w[..., :L], s[..., :L]; out = []
        if self.truth: tw, ts = W.truth(y, t, L); w, s, wt = (tw[:, None], ts[:, None], torch.ones(len(y), 1, device=W.dv)) if self.truth == 'all' else tuple(torch.cat([a[:, None, :24].expand(-1, w.shape[1], -1), b[..., 24:]], 2) for a, b in ((tw, w), (ts, s))) + (wt,)
        K = w.shape[1]; part = 17 * part if K == 1 else part
        for i in torch.arange(len(y), device=W.dv).split(part):
            B = len(i); m = B * K; rp = lambda x: x[i].repeat_interleave(K, 0); pw, ps = W.past(y[i], t[i], 47); f = lambda p, x: torch.cat([p[:, None].expand(-1, K, -1), x[i]], 2).flatten(0, 1); XW, XS = f(pw, w), f(ps, s); dd, pr, r = rp(d), rp(vt.float()), W.row[rp(y)]; e = (rp(t) + L) % W.st.n[r]; h_, o_ = W.st.hod[r, e], W.st.doy[r, e]; ZW, ZS = XW[:, L - 1:], XS[:, L - 1:]
            if self.g is not None: p = torch.cat([torch.zeros(B, 1, device=W.dv, dtype=torch.long), 1 + torch.rand(B, K - 1, generator=self.g, device=W.dv).argsort(1)], 1); ZW, ZS = [x.reshape(B, K, -1).gather(1, p[..., None].expand(-1, -1, x.shape[1])).flatten(0, 1) for x in (ZW, ZS)]
            V = W.at(W.E(window_of(ZW, ZS, h_, o_), W.cap[dd]), pr); J = []
            if self.n4: V = W.at(W.N4(window_of(XW[:, L - 1:], XS[:, L - 1:], h_, o_), W.cap[dd], W.out36(y[i], t[i], W.windows(y, t, L)[i]).repeat_interleave(K, 0)), pr)
            o = after(W, y[i], t[i], d[i], self.arm).repeat_interleave(K, 0) if self.fac is not None or (self.net is not None and self.net.far) else None
            if self.net is not None: V = V + (self.net.add(V, ZW, ZS, W.cap[dd], pr, o, *([cal_of(h_, o_)] if isinstance(self.net, NetS) else [])) if isinstance(self.net, NetL) else self.net.grid(G, ZW, ZS, cal_of(h_, o_), W.cap[dd], pr, o))
            if self.fac is not None: u = torch.tensor(self.fac, device=W.dv)[torch.bucketize(o[:, 9], torch.tensor([0.35, 0.6], device=W.dv))]; V = V + (u - 1)[:, None, None, None] * (V - V[:, int((G.f - 0.5).abs().argmin())][:, None])          # slope along the tank times the factor, half full unchanged
            for b in range(L, 0, -9):
                a = max(0, b - 9); n = b - a; h = hours_(G, dd.repeat_interleave(n), XW[:, 47 + a:47 + b].flatten(), XS[:, 47 + a:47 + b].flatten()); h = {q: v.view((m, n) + v.shape[1:]) if torch.is_tensor(v) else v for q, v in h.items()}
                for j in range(n - 1, -1, -1):
                    V = least1(G, {q: v[:, j] if torch.is_tensor(v) else v for q, v in h.items()}, V, pr); V = V - V[:, :1, :1, :1]
                    if a + j in self.mix: p = self.mix[a + j]; p = wt[i][:, None].expand(-1, K, -1) if isinstance(p, str) else p[i]; V = torch.einsum('bkj,bjhma->bkhma', p.float(), V.view((B, K) + V.shape[1:])).flatten(0, 1)
                    if a + j < STEP: J.append((V.view((B, K) + V.shape[1:]) * wt[i].view(B, K, 1, 1, 1)).sum(1))        # value after hour t + a + j
            out.append(torch.stack(J[::-1]))
        return torch.cat(out, 1)


@torch.no_grad()
def best(W, y, t, d, vt, V, L):
    """foresight for the window: backward over the true hours t+1..t+L from the value V [B,48,6,5] -> value after hour t and its level (USD)"""
    w, s = W.truth(y, t, L); off = torch.zeros(len(y), device=W.dv, dtype=torch.float64)
    for j in range(L - 1, -1, -1): h = hours_(W.G6, d, w[:, j], s[:, j]); V = least1(W.G6, h, V, vt.float()); c = V[:, 0, 0, 0].clone(); off += c.double(); V = V - c[:, None, None, None]
    return V, off


def nm(a): return "C" + TAG[a.arm] if a.out else "Cp" if a.plus else "C"
def fn(a, r): return f"{'cout' + a.arm.replace('out', '') if a.out else 'cplus' if a.plus else 'cplay'}_{a.fold}_r{r}"


@torch.no_grad()
def hard(a, W, held, g, B, y, t, d, vt):
    """half of the windows of a batch from round 2 on: windows of the round before, drawn with q = half even, half in proportion to the player's loss against foresight, averaged over windows that look alike at their start; hour moved by up to 12 h; weight 1 / (N q), so that the mean over the pool stays the same"""
    z = [torch.cat(v).to(W.dv) for v in zip(*[torch.load(f) for f in sorted(PO.glob(fn(a, a.round - 1) + "_*.pt"))])]; k = ~torch.isin(z[0], held); y0, t0, d0, v0, L = [q[k] for q in (z[0], z[1], z[2], z[3], z[7])]; w0 = z[6][k]; e = [z[i][k] for i in (8, 9)]; cl = d0.clone()
    for x in e: x = x / torch.stack([x[d0 == j].mean() if (d0 == j).any() else x.mean() for j in range(25)])[d0]; cl = cl * 3 + torch.bucketize(x, torch.quantile(x, torch.tensor([1 / 3, 2 / 3], device=W.dv)))          # alike at the start: plant, outlook of 24 h and of days 2-3 in thirds (the four starts of every window already cover the whole tank)
    M_ = torch.zeros(225, device=W.dv).index_add_(0, cl, L * w0) / torch.zeros(225, device=W.dv).index_add_(0, cl, w0).clamp(min=1e-6); L = M_[cl]; L = (L - L.min()) * w0; q = 0.5 * w0 / w0.sum() + 0.5 * L / L.sum(); n = B // 2; i = torch.multinomial(q, n, replacement=True, generator=g); w = torch.ones(B, device=W.dv); w[:n] = (w0 / w0.sum() / q)[i]; y[:n], d[:n], vt[:n] = y0[i], d0[i], v0[i]; t[:n] = (t0[i] + torch.randint(-12, 13, (n,), generator=g, device=W.dv)).clamp(48, 8760 - 2 * 168 - 80); return y, t, d, vt, w


@torch.no_grad()
def plays(a):
    W = World(a.fold); W.nets(); dv, G = W.dv, W.G; g = torch.Generator(device=dv).manual_seed(700 * a.round + a.part); fit, held = pools(W); me = Smin(W, load(a.fold, a.round - 1, dv, nm(a), W) if a.round > 1 else None, arm=a.arm); B, n = a.B, 4; un = lambda x: x.repeat_interleave(n, 0); buf = []; tic = time.time(); u = lambda *s: torch.rand(s, generator=g, device=dv, dtype=torch.float64); N = 2 if a.smoke else a.n
    for b in range(N):
        y, t, d, vt = draw(W, B, g, held if b % 8 == 7 else fit); wi = torch.ones(B, device=dv)
        if a.plus and a.round > 1 and b % 8 != 7: y, t, d, vt, wi = hard(a, W, held, g, B, y, t, d, vt)
        t = 48 + (t - 48) * (8760 - 48 - a.hours - 80) // (8760 - 48 - 2 * 168 - 80) if a.hours > 256 else t; t = t - t % STEP + (2 if a.out else b % STEP); cp = G.pl.caps[d]; H = ((torch.arange(n, device=dv)[None] + u(B, n)) / n) ** 1.5; m = P.M_MIN + (P.M_MAX - P.M_MIN) * u(B, n); A = torch.round(u(B, n) * cp[:, 2:3]); m[:, 1:3], A[:, 1:3] = m[:, :1], A[:, :1]; H = H.gather(1, u(B, n).argsort(1))
        if a.plus: k = u(B) < 0.3; H[k], m[k], A[k] = u(B, n)[k], (P.M_MIN + (P.M_MAX - P.M_MIN) * u(B, n))[k], torch.round(u(B, n) * cp[:, 2:3])[k]           # section B: tank, load and warm modules all even
        E = (P.SOC_MIN + (P.SOC_MAX - P.SOC_MIN) * u(B)) * cp[:, 3]      # three of the four differ in the tank only
        D, Y, V2, tt = un(d), un(y), un(vt), un(t); R = W.row[Y]; C5 = G.pl.caps[D]; s = dict(E=un(E), H=H.flatten() * C5[:, 4], m=m.flatten(), n_on=torch.zeros(B * n, device=dv, dtype=torch.float64), n_sb=A.flatten(), prod=torch.zeros(B * n, device=dv, dtype=torch.float64)); x = torch.stack([H.flatten(), m.flatten() / P.M_MAX, (A / cp[:, 2:3]).flatten()], 1).float(); ce = grid1(W, D, x, un(W.cbar(y, t, d, vt))).view(B, n); sim = Sim(C5, hard=True); c = torch.zeros(B * n, device=dv, dtype=torch.float64); now = t.clone(); me.key = None
        for h in range(24 if a.smoke else a.hours):
            now = now + 1; tt = tt + 1; J = me(y, now, d, vt); w, p = W.st.cf_wind[R, tt], W.st.cf_pv[R, tt]; s, o = sim.step(s, G.act(D, s, w, p, un(J)[..., None], V2).double(), w.double(), p.double()); c += o["c_run"] + o["c_uns"] + o["c_cold"] - V2 * o["m_MeOH"] / 1000
        e = torch.stack([s["H"] / C5[:, 4], s["m"] / P.M_MAX, (s["n_on"] + s["n_sb"]) / C5[:, 2]], 1).float(); ends = J if a.plus or a.out else me.close(y, now, d, vt); c += grid1(W, D, e, un(ends)).double(); T = c.float().view(B, n) - ce; extra = []
        if a.plus: V, off = best(W, y, t, d, vt, ends, a.hours); L = (c - grid1(W, D, x, un(V)).double() - un(off)).view(B, n).mean(1).float(); cw, cs, ct = W.courses(y, t, d); en = ((cw * W.cap[d][:, :1, None] + cs * W.cap[d][:, 1:2, None]) * ct[..., None]).sum(1); extra = [wi, L, en[:, :24].mean(1), en[:, 24:72].mean(1)]              # closed by sum w U of the last courses; L: loss against the foresight of the window
        if a.out: extra = [wi, after(W, y, t - END(a.arm), d, a.arm)]                                         # the state stands where a course issued 26 h before ends: outlook of that issue, as in play
        buf.append([v.cpu() for v in (y, t, d, vt, x.view(B, n, 3), T, *extra)]); dx, dT = (x.view(B, n, 3)[:, 1:3, 0] - x.view(B, n, 3)[:, :1, 0]) * W.cap[d, 4:5], T[:, 1:3] - T[:, :1]
        if b == 1 or b % 10 == 9: print(f"fold {a.fold} round {a.round}: {b + 1} of {N} batches of {B} x {n} x {a.hours} h, {(time.time() - tic) / (b + 1):.1f} s each | realised minus C_E per 100 kg of tank {100 * (dx * dT).sum() / (dx ** 2).sum():+.1f} USD, spread of the differences {dT.std():.0f} USD{f', loss against foresight {L.mean():.0f} (spread {L.std():.0f}, least {L.min():.0f})' if a.plus else ''} | peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        if not a.smoke and (b % 10 == 9 or b == N - 1): torch.save([torch.cat(v) for v in zip(*buf)], PO / f"{fn(a, a.round)}_{a.part}.pt")


def ridge(A, b, lam):
    """Huber (2) loss, reweighted least squares"""
    w = torch.ones(len(b), device=b.device, dtype=torch.float64)
    for _ in range(20): th = torch.linalg.solve(A.T @ (A * w[:, None]) + lam * torch.eye(A.shape[1], device=b.device, dtype=torch.float64), A.T @ (w * b)); w = 2 / (b - A @ th).abs().clamp(min=2)
    return th


LAMS = (30.0, 300.0, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6)


@torch.no_grad()
def fitl(a):
    """the small g. Ridge strength by 8 groups of years left out in turn (withheld and exam years never used); round 2: plays of both rounds, kept only if on the plays of round 2 its left-out loss is not worse than that of the fit on round 1"""
    W = World(a.fold, courses=False); W.nets(); dv = W.dv; Q = [[torch.cat(v).to(dv) for v in zip(*[torch.load(f) for f in sorted(PO.glob(fn(a, r) + "_*.pt"))])] for r in range(1, a.round + 1)]; R = torch.cat([torch.full((len(q[0]),), i + 1, device=dv) for i, q in enumerate(Q)]); y, t, d, vt, x, T, wi, o = [torch.cat(v) for v in zip(*Q)]; B, n = T.shape; un = lambda v: v.repeat_interleave(n, 0); cen = lambda v: v - v.mean(1, keepdim=True); hd = torch.isin(y, pools(W)[1]); net = NetL(W, a.arm)
    pw, ps = W.past(y, t); fa, fb = net.feats(pw, ps, W.cap[d], vt, o); net.z = z = dict(arm=a.arm, ma=fa[~hd].mean(0), sa=fa[~hd].std(0), mb=fb[~hd].mean((0, 2)), sb=fb[~hd].transpose(0, 1).flatten(1).std(1)); X = []
    for i in torch.arange(B, device=dv).split(128): X.append(torch.stack([cen(grid1(W, un(d[i]), x[i].flatten(0, 1), un(q)).view(-1, n)) for q in net.terms(W.cbar(y[i], t[i], d[i], vt[i]), pw[i], ps[i], W.cap[d[i]], vt[i], o[i])], 2))
    X = torch.cat(X).double(); T = cen(T).double(); sc = T.abs().median(); X, T = X / sc, T / sc; ys = torch.unique(y[~hd]); G = torch.full((len(W.years),), -1, device=dv); G[ys] = torch.arange(len(ys), device=dv)[torch.randperm(len(ys), generator=torch.Generator().manual_seed(0)).to(dv)] % 8; G = G[y]; H = lambda v: torch.where(v.abs() < 2, v * v / 2, 2 * v.abs() - 2); loss = lambda k, P: (H(T[k] - P[k]) - H(T[k])).mean(1)
    def rep(nm_, k, P):
        if not k.any(): return
        e = loss(k, P); u = torch.unique(y[k]); by = torch.stack([e[y[k] == q].sum() for q in u]); q, t_ = P[k], T[k]; print(f"   {nm_}: {int(k.sum())} windows, {len(u)} years, loss with g minus without {e.mean():+.4f} +- {by.std() * len(u) ** .5 / int(k.sum()):.4f}, slope of the truth on g {(q * t_).sum() / (q * q).sum():.2f}, explained {100 * (1 - ((t_ - q) ** 2).sum() / (t_ ** 2).sum()):.2f} %", flush=True)
    f_ = lambda k, lam: ridge(X[k].flatten(0, 1), T[k].flatten(), lam)
    def cross(use, lam): P = torch.zeros_like(T); [P.__setitem__(G == q, X[G == q] @ f_(use & (G != q) & ~hd, lam)) for q in range(8)]; return P
    def pick(use, at): L = {lam: loss(at & ~hd, cross(use, lam)).mean().item() for lam in LAMS}; lam = min(L, key=L.get); return lam, cross(use, lam), L
    al = R > 0; lam, P, L = pick(al, al); print(f"fold {a.fold} round {a.round}, arm {a.arm}, small g, {X.shape[2]} numbers, scale {sc:.0f} USD | left-out loss by ridge strength {dict((k, round(v, 4)) for k, v in L.items())}, taken {lam:.0f}"); th = f_(~hd, lam); rep("years left out in turn", ~hd, P); rep("withheld years", hd, X @ th); z["th"] = th
    if a.round == 2:
        la1, P1, _ = pick(R == 1, R == 1); r2 = (R == 2) & ~hd; rep("on round 2's plays, fit on both rounds", r2, P); rep("on round 2's plays, fit on round 1", r2, P1); ok = loss(r2, P).mean() <= loss(r2, P1).mean(); print("   round 2", "kept" if ok else "NOT better, round 1 stays"); z = z if ok else torch.load(PO / f"{nm(a)}_{a.fold}_r1.pt")
    F = net.factor(pw, ps, W.cap[d], vt, o) if a.round == 1 or z is net.z else NetL(W, a.arm, {k: v.to(dv) if torch.is_tensor(v) else v for k, v in z.items()}).factor(pw, ps, W.cap[d], vt, o); print(f"   factor: mean {F.mean():.2f}, 5 % {F.flatten()[::7].quantile(.05):.2f}, 95 % {F.flatten()[::7].quantile(.95):.2f}, clipped at .5 in {100 * (F < .5).float().mean():.2f} %, at 2 in {100 * (F > 2).float().mean():.2f} %; theta per standard deviation {[round(v, 3) for v in z['th'].tolist()]}", flush=True)
    None if a.smoke else torch.save({k: v.cpu() if torch.is_tensor(v) else v for k, v in z.items()}, PO / f"{nm(a)}_{a.fold}_r{a.round}.pt")


def fit(a):
    if a.out and not a.wide: return fitl(a)
    W = World(a.fold, courses=False); dv = W.dv; torch.manual_seed(5); F = [f for r in range(1, a.round + 1) for f in sorted(PO.glob((f"cout_{a.fold}_r{r}" if a.arm == 'avg' else fn(a, r)) + "_*.pt"))]; F = F if a.round == 1 or a.wide else [f for f in F if f"_r{a.round}_" in f.name]; y, t, d, vt, x, T, *z = [torch.cat(v).to(dv) for v in zip(*[torch.load(f) for f in F])]; w = z[0] if z else torch.ones(len(y), device=dv); z = [w, after(W, y, t - 26, d, 'true')] if a.arm == 'avg' else z;          # avg: the plays of plain S1-min, with the TRUE energies of hours 27-168 as input
    held = torch.isin(y, pools(W)[1]); I, H = torch.nonzero(~held).flatten(), torch.nonzero(held).flatten(); H = H if len(H) else I[:8]; net = NetC(W.cap.mean(0), W.cap.std(0).clamp(min=1e-6), far=FAR[a.arm] if a.out else 0, sh=2 * (a.arm == 'def')).to(dv)
    if a.round > 1 and not a.wide: net.load_state_dict(load(a.fold, a.round - 1, dv, nm(a)).state_dict())                              # round 2: plays of round 2 only, starting from the g of round 1
    opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=0.1); g = torch.Generator(device=dv).manual_seed(5); cen = lambda v: v - v.mean(1, keepdim=True); hb = nn.functional.huber_loss; sc = cen(T[I]).abs().median().clamp(min=1).item(); print(f"fold {a.fold} round {a.round}: {len(I)} windows to fit on, {len(H)} withheld, scale {sc:.0f} USD")
    def run(i): c = net.coef(*W.past(y[i], t[i]), calendar(W, y[i], t[i]), W.cap[d[i]], z[1][i] if a.out else None); X = xy(x[i, :, 0], x[i, :, 1], x[i, :, 2], (vt[i] / 5000)[:, None].expand(-1, x.shape[1])); X = torch.cat([X, *[share_at(W.G6, q, x[i, :, 0])[..., None] for q in z[1][i][:, FAR['def']:].chunk(2, 1)]], 2) if a.arm == 'def' else X; return cen(SV * torch.einsum("bn,bjn->bj", c, net.b(X)))
    for u in range(1, (20 if a.smoke else a.updates) + 1):
        for q in opt.param_groups: q["lr"] = 5e-4 * min(1, u / 100) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * u / a.updates)))
        i = I[torch.randint(len(I), (256,), generator=g, device=dv)]; l = (hb(run(i) / sc, cen(T[i]) / sc, delta=2.0, reduction='none').mean(1) * w[i]).mean(); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        if u % (10 if a.smoke else 500) == 0:
            net.eval()
            with torch.no_grad(): p, q = run(H), cen(T[H]); e = (hb(p / sc, q / sc, delta=2.0, reduction="none") - hb(q * 0, q / sc, delta=2.0, reduction="none")).mean(1); by = torch.stack([e[y[H] == v].mean() for v in torch.unique(y[H])]); p1, q1 = run(I[:2000]), cen(T[I[:2000]])
            net.train(); print(f"   {u}: loss {l.item():.3f} | withheld years, loss with g minus without {by.mean():+.4f} +- {by.std() / len(by) ** .5:.4f} (without {hb(q * 0, q / sc, delta=2.0):.4f}), slope of the truth on g {(p * q).sum() / (p ** 2).sum():.2f} | fitted {(p1 * q1).sum() / (p1 ** 2).sum():.2f}", flush=True)
    None if a.smoke else torch.save(dict(net=net.state_dict()), PO / f"{nm(a)}_{a.fold}_r{a.round}{'n' if a.wide and a.out and a.arm != 'avg' else ''}.pt")


@torch.no_grad()
def slope(a):
    """section A: does V predict what a little more hydrogen is worth? Tank +10 % against -10 % at the same start, S1-min plays both for 168 h on training years, closed by sum w U; realised difference against that of V = E at the start"""
    W = World(a.fold); W.nets(); dv, G = W.dv, W.G; g = torch.Generator(device=dv).manual_seed(901 if a.slack else 900); fit, _ = pools(W); me = Smin(W, None); B, n = a.B, 2; un = lambda x: x.repeat_interleave(n, 0); u = lambda *s: torch.rand(s, generator=g, device=dv, dtype=torch.float64); O = []; tic = time.time(); mp = None
    for b in range(1 if a.smoke else a.n):
        y, t, d, vt = draw(W, B, g, fit); t = t - t % STEP + b % STEP; d = torch.where(torch.arange(B, device=dv) % 2 == 0, 9, 15) if a.slack else d; cp = G.pl.caps[d]; h = 0.1 + (0.2 if a.slack else 0.8) * u(B, 1); H = torch.cat([h - 0.1, h + 0.1], 1); m = (P.M_MIN + (P.M_MAX - P.M_MIN) * u(B, 1)).expand(-1, 2); A = torch.round(u(B, 1) * cp[:, 2:3]).expand(-1, 2); D, Y, V2, tt = un(d), un(y), un(vt), un(t); R = W.row[Y]; C5 = G.pl.caps[D]; z0 = torch.zeros(B * n, device=dv, dtype=torch.float64); s = dict(E=un((P.SOC_MIN + (P.SOC_MAX - P.SOC_MIN) * u(B)) * cp[:, 3]), H=H.flatten() * C5[:, 4], m=m.flatten(), n_on=z0.clone(), n_sb=A.flatten().clone(), prod=z0.clone()); x = torch.stack([H.flatten(), m.flatten() / P.M_MAX, (A / cp[:, 2:3]).flatten()], 1).float(); v = grid1(W, D, x, un(W.cbar(y, t, d, vt))).view(B, n); sim = Sim(C5, hard=True); c = z0.clone(); now = t.clone(); me.key = None
        for _ in range(24 if a.smoke else a.hours): now = now + 1; tt = tt + 1; J = me(y, now, d, vt); w, p = W.st.cf_wind[R, tt], W.st.cf_pv[R, tt]; s, o = sim.step(s, G.act(D, s, w, p, un(J)[..., None], V2).double(), w.double(), p.double()); c += o["c_run"] + o["c_uns"] + o["c_cold"] - V2 * o["m_MeOH"] / 1000
        c += grid1(W, D, torch.stack([s["H"] / C5[:, 4], s["m"] / P.M_MAX, (s["n_on"] + s["n_sb"]) / C5[:, 2]], 1).float(), un(J)).double(); c = c.view(B, n); wt, st_ = W.truth(y, t, 24); yr = W.st.cf_wind[W.row[y], :8760].float().mean(1), W.st.cf_pv[W.row[y], :8760].float().mean(1); cf = cp.float(); calm = (wt.mean(1) * cf[:, 0] + st_.mean(1) * cf[:, 1]) < 0.35 * (yr[0] * cf[:, 0] + yr[1] * cf[:, 1]); O.append(torch.stack([(c[:, 0] - c[:, 1]).float(), v[:, 0] - v[:, 1], calm.float(), vt.float(), h[:, 0].float(), cf[:, 4] * 0.2, d.float()]).cpu()); print(f"   {b + 1} batches of {B}, {(time.time() - tic) / (b + 1):.0f} s each", flush=True)
    r, v, calm, vt, h, kg, dd = torch.cat(O, 1); torch.save(torch.cat(O, 1)[:6 + a.slack], PO / f"slope_{a.fold}{'_slack' if a.slack else ''}.pt"); print(f"fold {a.fold}, {len(r)} starts: value of 20 % of the tank, USD per kg | realised, V, slope of realised on V +- (jackknife), realised / V of the means")
    for nm_, k in (("all", vt > -1), ("next 24 h calm", calm > 0), ("not calm", calm < 1), ("tonne price below 1000", vt < 1000), ("1000 to 4000", (vt >= 1000) & (vt < 4000)), ("above 4000", vt >= 4000), ("tank below 40 %", h < 0.4), ("calm and tank below 40 %", (calm > 0) & (h < 0.4)), ("tank above 60 %", h > 0.6), ("plant 9", dd == 9), ("plant 15", dd == 15)):
        if k.sum() < 5: continue
        a_, b_ = r[k] / kg[k], v[k] / kg[k]; f = lambda a_, b_: (a_ * b_).sum() / (b_ ** 2).sum(); G_ = torch.arange(len(a_)) % 10; J = torch.stack([f(a_[G_ != i], b_[G_ != i]) for i in range(10)]) if len(a_) >= 20 else torch.zeros(10); print(f"   {nm_:26s} n {int(k.sum()):4d} | {a_.mean():6.2f} {b_.mean():6.2f} | {f(a_, b_):.2f} +- {(0.9 * ((J - J.mean()) ** 2).sum()).sqrt():.2f} | {a_.mean() / b_.mean():.2f}", flush=True)


@torch.no_grad()
def slopeg(a):
    """as slope, for E + g with the outlook after the course: S1-min closed by E + g of --round plays both tanks; realised difference against V = E and V = E + g at the start, whose outlook is that of the courses issued 26 h before; split by that outlook and by plant x tank"""
    W = World(a.fold); W.nets(); dv, G = W.dv, W.G; g = torch.Generator(device=dv).manual_seed(902); fit, hd = pools(W); net = load(a.fold, a.round, dv, nm(a), W); me = Smin(W, net, arm=a.arm); B, n = a.B, 2; un = lambda x: x.repeat_interleave(n, 0); u = lambda *s: torch.rand(s, generator=g, device=dv, dtype=torch.float64); O = []; tic = time.time()
    for b in range(1 if a.smoke else a.n):
        y, t, d, vt = draw(W, B, g, hd if a.where == "held" else fit); t = t - t % STEP + 2; cp = G.pl.caps[d]; h = 0.1 + 0.8 * u(B, 1); H = torch.cat([h - 0.1, h + 0.1], 1); m = (P.M_MIN + (P.M_MAX - P.M_MIN) * u(B, 1)).expand(-1, 2); A = torch.round(u(B, 1) * cp[:, 2:3]).expand(-1, 2); D, Y, V2, tt = un(d), un(y), un(vt), un(t); R = W.row[Y]; C5 = G.pl.caps[D]; z0 = torch.zeros(B * n, device=dv, dtype=torch.float64); s = dict(E=un((P.SOC_MIN + (P.SOC_MAX - P.SOC_MIN) * u(B)) * cp[:, 3]), H=H.flatten() * C5[:, 4], m=m.flatten(), n_on=z0.clone(), n_sb=A.flatten().clone(), prod=z0.clone()); x = torch.stack([H.flatten(), m.flatten() / P.M_MAX, (A / cp[:, 2:3]).flatten()], 1).float()
        r = W.row[y]; o = after(W, y, t - 26, d); of = after(W, y, t - END(a.arm), d, a.arm); V0 = W.cbar(y, t, d, vt); V1 = V0 + (net.add(V0, *W.past(y, t), W.cap[d], vt, of) if isinstance(net, NetL) else net.grid(W.G6, *W.past(y, t), cal_of(W.st.hod[r, t], W.st.doy[r, t]), W.cap[d], vt, of)); v0, v1 = [grid1(W, D, x, un(v)).view(B, n) for v in (V0, V1)]; sim = Sim(C5, hard=True); c = z0.clone(); now = t.clone(); me.key = None
        for _ in range(24 if a.smoke else a.hours): now = now + 1; tt = tt + 1; J = me(y, now, d, vt); w, p = W.st.cf_wind[R, tt], W.st.cf_pv[R, tt]; s, q = sim.step(s, G.act(D, s, w, p, un(J)[..., None], V2).double(), w.double(), p.double()); c += q["c_run"] + q["c_uns"] + q["c_cold"] - V2 * q["m_MeOH"] / 1000
        c += grid1(W, D, torch.stack([s["H"] / C5[:, 4], s["m"] / P.M_MAX, (s["n_on"] + s["n_sb"]) / C5[:, 2]], 1).float(), un(J)).double(); c = c.view(B, n); kg = cp[:, 4].float() * 0.2; O.append(torch.stack([(c[:, 0] - c[:, 1]).float() / kg, (v0[:, 0] - v0[:, 1]) / kg, (v1[:, 0] - v1[:, 1]) / kg, o[:, 9], h[:, 0].float(), d.float(), vt.float(), y.float()]).cpu()); print(f"   {b + 1} batches of {B}, {(time.time() - tic) / (b + 1):.0f} s each", flush=True)
    O = torch.cat(O, 1); None if a.smoke else torch.save(O, PO / f"slopeg{TAG[a.arm]}_{a.fold}_{a.where}.pt"); gtable(O)


def gtable(O):
    r, e, g, o, h, d, vt, y = O; on = lambda *q: torch.isin(d, torch.tensor(q, dtype=torch.float)); T = (("below 30 %", h < .3), ("30-60 %", (h >= .3) & (h < .6)), ("above 60 %", h >= .6)); print(f"{len(r)} starts, USD per kg of tank | realised, E, E + g | slope of realised on E, on E + g +- (jackknife)")
    for nm_, k in [("all", r > -1e9), ("after the course below .35", o < .35), ("after the course .35-.6", (o >= .35) & (o < .6)), ("after the course .6-1", (o >= .6) & (o < 1)), ("after the course above 1", o >= 1)] + [(f"plants {q}, {n}", on(*q) & k) for q in ((0, 3, 24), (9,), (15,)) for n, k in T] + [("other 20 plants, " + n, ~on(0, 3, 9, 15, 24) & k) for n, k in T]:
        n = int(k.sum())
        if n < 5: print(f"   {nm_:32s} n {n}"); continue
        a_ = r[k]; G_ = torch.arange(n) % 10; f = lambda x, z: ((x * z).sum() / (z * z).sum()).item(); j = lambda z: torch.tensor([f(a_[G_ != i], z[G_ != i]) for i in range(10)]); se = lambda z: (0.9 * ((j(z) - j(z).mean()) ** 2).sum()).sqrt().item(); print(f"   {nm_:32s} n {n:4d} | {a_.mean():6.2f} {e[k].mean():6.2f} {g[k].mean():6.2f} | {f(a_, e[k]):.2f} +- {se(e[k]):.2f}  {f(a_, g[k]):.2f} +- {se(g[k]):.2f}", flush=True)


@torch.no_grad()
def gjoin(a): gtable(torch.cat([torch.load(f) for f in sorted(PO.glob(f"slopeg{TAG[a.arm]}_?_{a.where}.pt"))], 1))


@torch.no_grad()
def held(a):
    """whole years of the five withheld training years, five plants, aim 8800 t, N4's tonne table: S1-min closed by E and by E + g of every asked round"""
    from . import common as C
    from .common import KEYS, PL, Own, start as start_state
    from .fores import play
    from .hist import OUT
    from .p15 import STOP
    from .grid import Grid as G_; G_.LOW = a.low
    W = World(a.fold); W.nets(); st, dv, k = W.st, W.dv, a.fold; te = pools(W)[1] if a.where == "held" else len(W.train) + torch.arange(len(W.years) - len(W.train), device=dv); n = len(te); Yn = [W.years[i] for i in te.tolist()]; o_ = torch.load(OUT / f"twotables_c{k}N4_u{STOP[k]}.pt", map_location=dv); d = torch.tensor(PL, device=dv).repeat_interleave(n); y = te.repeat(5); r = W.row[y]; own = Own(o_["now"], o_["years"], torch.arange(5, device=dv).repeat_interleave(n), st.source_year[r]); base = None; T = 240 if a.smoke else 8760; lim = [float(v) for v in a.clip.split(',')]; wd = '' if lim == [0.5, 2.0] else 'w'
    for q in [int(v) if v.isdigit() else v for v in a.rounds.split(",")]:
        hz = int(q[1:].rstrip('e')) if isinstance(q, str) and q[0] == "h" else 24; sf = isinstance(q, str) and q[-1] == 'x'; me = Smin(W, load(k, str(q).rstrip('x'), dv, nm(a), W) if (isinstance(q, int) or sf or q[-1] == 'n') and q else None, q == "N4", [float(v) for v in a.fac.split(",")] if q == "fac" else None, hz, {h: torch.eye(K, device=dv).expand(len(d), -1, -1) for h in range(24, hz + 1, 24)} if a.eye else {24: 'equal'} if isinstance(q, str) and q[0] == 'h' and q[-1] == 'e' else None, a.arm, sf); tic = time.time(); V0 = {}
        if isinstance(me.net, NetL): me.net.lim = lim
        def pick(t, s): vt = P.C_SHORT * own(t // 24, (T + 40 - s["prod"]).float()); V0.update(vt=vt) if t % STEP == 0 or not V0 else None; J = me(y, torch.full((len(r),), t, device=dv), d, V0["vt"]); return W.G.act(d, s, st.cf_wind[r, t], st.cf_pv[r, t], J[..., None], vt).double()
        from . import fores; fores.FULLREC, fores.REC = True, []
        o = {z: v.cpu() for z, v in play(W.G.pl, d, st.cf_wind[r, :T], st.cf_pv[r, :T], start_state(W.G.pl.caps[d]), pick).items() if z in KEYS}; base = o if base is None else base; z = (o["settled"] - base["settled"]).view(5, n); by = z.mean(0); None if a.smoke else torch.save(dict(res=o, years=Yn), PO / f"{a.where}_{nm(a)}_{k}_r{q}{wd}{'low' if a.low else ''}.pt"); print(f"fold {k}, {a.where} years {Yn}, closed by {'E' if q == 0 else q}: settled {o['settled'].mean():.1f}, minus the first {z.mean():+.2f} +- {by.std() / n ** .5:.2f} | by year {[round(v, 1) for v in by.tolist()]} by plant {[round(v, 1) for v in z.mean(1).tolist()]} | shortage {(o['short'] - base['short']).mean():+.2f} unserved {(o['uns'] - base['uns']).mean():+.2f} |{me.clips()} {time.time() - tic:.0f} s, {(time.time() - tic) / T:.2f} s per decision hour of {len(r)} plant-years, peak {torch.cuda.max_memory_reserved() / 1e9:.1f} GB", flush=True)
        if not a.smoke: g_ = PO / f"{a.where}_{nm(a)}_{k}_r{q}{wd}{'low' if a.low else ''}.pt"; torch.save(dict(x=torch.stack(fores.REC, 2), what=("tank kg", "methanol kg", "unserved kWh", "cold starts", "battery kWh", "load", "warm modules"), years=Yn, plants=PL), PO / f"hours_{g_.name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--fold", type=int, required=True); ap.add_argument("--round", type=int, default=1); ap.add_argument("--part", type=int, default=0); ap.add_argument("--n", type=int, default=40); ap.add_argument("--B", type=int, default=96); ap.add_argument("--hours", type=int, default=168); ap.add_argument("--updates", type=int, default=3000); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--low", action="store_true", help="rule B1"); ap.add_argument("--plus", action="store_true", help="batch 16: closed by the last courses, hard starts, own worst windows"); ap.add_argument("--slack", action="store_true", help="slope: only plants 9 and 15, tank centre 10-30 %"); ap.add_argument("--eye", action="store_true", help="test: courses mixed by the identity every 24 h"); ap.add_argument("--out", action="store_true", help="g also sees what the courses say of the time after the course"); ap.add_argument("--wide", action="store_true", help="fit of A2 by the network, as planned first (overfits)"); ap.add_argument("--clip", default="0.5,2", help="held: limits of the factor of the small g"); ap.add_argument("--arm", default="out", choices=list(FAR), help="input of g with --out, see after()"); ap.add_argument("--fac", default="1,1,1", help="for rounds = fac: factors on the tank slope by the outlook after the course, below .35, .35-.6, above"); ap.add_argument("--rounds", default="0,3", help="0 = E, N4, fac, a round of cfit, 2x = round 2 with the day-1 windows shuffled between courses, h72 = 72-h courses closed by E, h72e = the same with one seam of equal weights at hour 24"); ap.add_argument("--where", default="held"); a = ap.parse_args(); dict(plays=plays, fit=fit, slope=slope, held=held, slopeg=slopeg, gjoin=gjoin)[a.cmd](a)
