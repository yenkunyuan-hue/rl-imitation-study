"""Batch 18 (28 Dec): one method out of the roll-out and the reading network.
arm J: every course is played as if only a forecast issued on the way were known: in the plan, the action of course k after hour t is chosen with the mean over the courses j of J_j, weights p_jk(t); the cost is booked along course k itself.
   p_jk(t) ~ w_j a_j a_k exp(-(r/4) sum_u Gain(u,t) (x_j(u) - x_k(u))^2), Gain(u,t) = max(0, 1/s2(u-t) - 1/s2(u)); s2(l) = spread^2 of the courses of this issue at lead l, not falling, at least .03^2; a (symmetric scaling) keeps the odds: sum_j p_jk = 1, sum_k w_k p_jk = w_j.
   past='no': hours u <= t left out as in the first draft (then nothing tells the closing value apart, and r = infinity is not S1-min); 'one' / 'floor': they count with s2(1) / .03^2
arm M: U = (1 - m) x S1-min + m x N4, m = G0 / (G0 + G0ref), G0 = worth of knowing the course this hour from the roll-out's own tables
usage (P15=p15 | p15_b066 | p15_b033 | p15_b000): python -m rl1.fuse fitr --fold k | test --fold k | g0 --fold k | play --fold k --arm J|M|S --where held|exam"""
import argparse, time
import torch
from . import params as P
from .cfit import Smin
from .fast import hours as hours_, least1, look
from .grid import NA, NM, Grid
from .p15 import CLEAN, EH, FOLD, HELD15, K, NMIN, PO, SV, STEP, World, draw, grid1, pools
from .qpred import window_of
from .sim import Sim

FL = 0.03 ** 2
F_ = PO.name.split("_")[0] if CLEAN else "p15"; FAM = P.ROOT / "out" / (F_ + "_b100" if CLEAN else "p15")          # settings that hold for all levels of a family (r, the numbers of arm L)
LVS = [P.ROOT / "out" / (F_ + b) for b in ("_b100" if CLEAN else "", "_b066", "_b033", "_b000")]



def energy(W, d, w, s): c = W.cap[d]; m = W.st.cf_wind[W.tr, :8760].float().mean() * c[:, 0] + W.st.cf_pv[W.tr, :8760].float().mean() * c[:, 1]; return (w * c[:, :1, None] + s * c[:, 1:2, None]) / m[:, None, None]


def spread(x, wt): m = (x * wt[..., None]).sum(1, keepdim=True); return ((x - m) ** 2 * wt[..., None]).sum(1).cummax(1).values.clamp(min=FL)          # [B,H], lead 1 .. H


def gain(s2, past):
    """-> [B,H,H]: gain of precision at hour u (last axis, 1 .. H) from the issue to hour t (1 .. H)"""
    B, H = s2.shape; i = torch.arange(1, H + 1, device=s2.device); l = i[None] - i[:, None]; q = 1 / s2; g = (q[:, (l.clamp(min=1) - 1)] - q[:, None]).clamp(min=0)
    return torch.where(l > 0, g, torch.zeros_like(g) if past == "no" else g if past == "one" else (1 / FL - q)[:, None].expand_as(g))


def odds(x, wt, r, past="one", scaled=True, s2=None):
    """x [B,K,H] energy of the courses, wt [B,K] -> p [B,H,K,K]: row k, column j, after hours 1 .. H"""
    x, wt = x.double(), wt.double(); s2 = spread(x, wt) if s2 is None else s2.double(); D = (x[:, :, None] - x[:, None]) ** 2; E = -(r / 4) * torch.einsum("btu,bkju->btkj", gain(s2, past), D); lw = wt.log()[:, None]
    if not scaled: return (E + lw[:, :, None]).softmax(-1)
    a = torch.zeros(E.shape[:3], dtype=E.dtype, device=E.device)
    for _ in range(60): a = 0.5 * (a - torch.logsumexp(E + (a + lw)[:, :, None], -1))          # symmetric scaling, damped by the square root
    return (E + (a + lw)[:, :, None]).softmax(-1)


@torch.no_grad()
def fitr(a):
    """r WITHOUT cost: variance under p at hour u seen from hour t = s2(u - t), mean over issues of the training years (withheld ones apart)"""
    W = World(a.fold); g = torch.Generator(device=W.dv).manual_seed(77); fit, _ = pools(W); S = {}; R = [.002, .004, .006, .008, .01, .013, .017, .022, .03, .05]; n = 8 if a.smoke else 40; tic = time.time()
    for b in range(n):
        y, t, d, vt = draw(W, 48, g, fit); t = t - t % STEP; w, s, wt = W.courses(y, t, d); x = energy(W, d, w[..., :26], s[..., :26]).double(); wt = wt.double(); s2 = spread(x, wt); H = 26; i = torch.arange(1, H + 1, device=W.dv); l = i[None] - i[:, None]; ok = l > 0; T_ = s2[:, l.clamp(min=1) - 1] * ok
        S["target"] = S.get("target", 0) + T_.mean(0) / n; S["prior"] = S.get("prior", 0) + (s2[:, None].expand(-1, H, -1) * ok).mean(0) / n
        for past in ("floor",):
            for sc in (True,):
                for r in R: p = odds(x, wt, r, past, sc); m = torch.einsum("btkj,bju->btku", p, x); v = torch.einsum("btkj,bju->btku", p, x * x) - m * m; o = S.setdefault((past, sc, r), [0, 0, 0]); q = torch.einsum("bk,btkj->btj", wt, p) / wt[:, None]; o[0] = o[0] + (torch.einsum("bk,btku->btu", wt, v) * ok).mean(0) / n; ne = torch.exp(torch.einsum("bk,btk->bt", wt, (1 / (p ** 2).sum(-1)).log())).mean(0); o[1] = o[1] + ne / n; o[2] = o[2] + torch.stack([q[:, :, 0].mean(0), q[:, :, 0:2].mean((0, 2))]) / n
    torch.save({k: [v.cpu() for v in q] if isinstance(q, list) else q.cpu() for k, q in S.items()}, PO / f"fitr_{a.fold}.pt"); L = [(1, 3), (4, 6), (7, 12), (13, 18), (19, 25)]; by = lambda M: [round((M[(l >= p) & (l <= q)].mean() / S['target'][(l >= p) & (l <= q)].mean()).item(), 2) for p, q in L]
    print(f"{PO.name} fold {a.fold}, {n * 48} issues, {time.time() - tic:.0f} s | target spread by lead 1-3 4-6 7-12 13-18 19-25: {[round(S['target'][(l >= p) & (l <= q)].mean().item() ** .5, 3) for p, q in L]} prior/target {by(S['prior'])}")
    for past in ("floor",):
        for sc in (True,):
            for r in (R if sc else [.01]): o = S[(past, sc, r)]; print(f"   past {past:5s} scaled {int(sc)} r {r:5.3f}: var / target all {(o[0].sum() / S['target'].sum()).item():.2f} by lead {by(o[0])} | by t 1 4 8 12 18 24 {[round((o[0][t - 1].sum() / S['target'][t - 1].sum()).item(), 2) for t in (1, 4, 8, 12, 18, 24)]} | courses in use at t 1 4 8 12 18 26 {[round(o[1][t - 1].item(), 1) for t in (1, 4, 8, 12, 18, 26)]} | odds kept, worst course, t 4 12 24 {[round(o[2][0][t - 1].item(), 2) for t in (4, 12, 24)]}", flush=True)


def rpick(a):
    """one r for the fold, all four levels together: total variance under p = total target; interpolated in log r. Written to out/p15/fuse_{k}.pt"""
    import math
    L_ = [q for q in LVS if (q / f"fitr_{a.fold}.pt").exists()]; Z = [torch.load(q / f"fitr_{a.fold}.pt") for q in L_]; R = sorted(k[2] for k in Z[0] if isinstance(k, tuple)); q = lambda z, r: (z[("floor", True, r)][0].sum() / z["target"].sum()).item(); one = lambda f: next(math.exp(math.log(p) + (math.log(n) - math.log(p)) * (f(p) - 1) / (f(p) - f(n))) for p, n in zip(R, R[1:]) if f(p) >= 1 >= f(n)); tot = lambda r: sum(z[("floor", True, r)][0].sum() for z in Z).item() / sum(z["target"].sum() for z in Z).item(); r = one(tot); print(f"fold {a.fold}: r = {r:.4f}; each level alone {[q.name for q in L_]} {[round(one(lambda x: q(z, x)), 4) for z in Z]}", flush=True); F = FAM / f"fuse_{a.fold}.pt"; F_ = F.with_suffix(".tmp%d" % __import__("os").getpid()); torch.save(dict(r=r), F_); F_.rename(F)
    if CLEAN or not all((P.ROOT / "out" / f"p15{b}" / f"worth_{a.fold}.pt").exists() for b in ("", "_b066", "_b033", "_b000")): return
    G = torch.cat([torch.load(P.ROOT / "out" / f"p15{b}" / f"worth_{a.fold}.pt")[:2, :6144] for b in ("", "_b066", "_b033", "_b000")], 1); ref = G.median(1).values.tolist(); n = G.shape[1] // 4; M = [[(G[i, j * n:(j + 1) * n] / (G[i, j * n:(j + 1) * n] + ref[i]).clamp(min=1e-9)).mean().item() for j in range(4)] for i in range(2)]; print(f"   medians, all levels: G0 {ref[0]:.3f} USD, D {ref[1]:.4f} USD/kg | mean m by level (b 1, .66, .33, 0): with G0 {[round(v, 3) for v in M[0]]}, with D {[round(v, 3) for v in M[1]]}"); torch.save(dict(r=r, g0=ref[0], d=ref[1]), F_); F_.rename(F)


def least2(G, h, V, U, price):
    """as rl1/fast.py least1, but the action is chosen with U (what would be known then) and the cost is booked with V (the course itself)"""
    b = h["cost"] - (G.m / 1000.0).view(1, 1, -1, 1) * price.view(-1, 1, 1, 1); X = look(G, torch.stack([V, U], -1), h["k"], h["fh"], h["fa"]) + b[..., None]; J, E = h["J"], h["E"]; ia = torch.arange(NA, device=G.dev); j = torch.arange(J, device=G.dev)[:, None, None] * E; e = (j + torch.stack([ia * 0, ia * 0 + 1, ia + 2])[None]).flatten(0, 1)
    X = X[:, :, :, e] + h["cold"][:, :, :, e, ia[None].expand_as(e)][..., None]; Qv, Q = X[..., 0], X[..., 1]; get = lambda k: Qv.gather(3, k[:, :, :, None])[:, :, :, 0]; v2, k2 = Q.min(3); r2 = get(k2); v1, k1 = torch.where(h["bad"][:, :, :, e], torch.full_like(Q, 1e12), Q).min(3); r1 = get(k1)
    w, k = torch.where(G.ok[None, None, :, :, None], v1[:, :, None], torch.full_like(v1[:, :, None], 1e30)).min(3); r = r1[:, :, None].expand(-1, -1, NM, -1, -1).gather(3, k[:, :, :, None])[:, :, :, 0]; return torch.where(w <= v2[:, :, G.mlo], r, r2[:, :, G.mlo])


def chosen(W, y, t0, d, n):
    """n = 17: as W.courses. n = 64: the 256 courses in the same order, 64 slices of 4, one of each, and the worst course (65, true weights, hourly mean of the 256 kept). n = 256: all. -> wind, sun [B,K,72], weights; n = -17 rebuilds the 17 with the code for 64 (test)"""
    if n == 17: w, s, wt = W.courses(y, t0, d); return w[..., :72], s[..., :72], wt
    from .p15 import HC, NC
    B, j, dv, x, c = len(y), t0 // STEP, W.dv, W.st.cf_pv, W.cap[d]; w = W.Hw[y, j].float() / 255; ix = W.Sx[y, j].long(); r = W.tr[ix // 31]; h0 = (t0[:, None, None] + 1 + 24 * torch.arange(7, device=dv) + 24 * (ix % 31 - 15)) % 8760; s3 = x[r[:, :, :3, None], (h0[:, :, :3, None] + torch.arange(24, device=dv)) % 8760].float().flatten(2)
    if n >= 1000: from .reduce import reduced; return reduced(w, s3, y, t0, n)          # batch 26: scenario reduction, unequal weights
    if n == 256: return w, s3, torch.full((B, NC), 1 / NC, device=dv)
    w4 = W.Dw[y, j].float()[:, :, 3:] / 255; s4 = W.cum[1][ix[:, :, 3:] // 31, h0[:, :, 3:] + 24]; cw, cs = c[:, :1, None], c[:, 1:2, None]; g = NMIN - (w * cw + s3 * cs); g4 = (NMIN - (w4 * cw + s4 * cs)) * 24; up = lambda v: v.amax(-1).clamp(min=0); c1, c2, c4 = g[..., :24].cumsum(-1), g[..., 24:].cumsum(-1), g4.cumsum(-1); e1, e2 = c1[..., -1:], c2[..., -1:]; m1, m2 = up(c1), torch.maximum(up(c2), up(e2 + c4))
    tot = torch.maximum(m1, e1[..., 0] + torch.maximum(c2.amax(-1), (e2 + c4).amax(-1))).clamp(min=0); a1, a2, tot = m1 + 4e-5 * e1[..., 0], m2 + 7e-6 * (e2 + c4)[..., -1], tot + 6e-6 * (e1 + e2 + c4)[..., -1]; wst = tot.argmax(1); o1 = a1.argsort(1, descending=True).view(B, 4, 64); S = 16 if n < 0 else 64; z = 256 // S; o2 = o1.gather(2, a2[:, None].expand(-1, 4, -1).gather(2, o1).argsort(2, descending=True)).view(B, S, z)
    k = o2[:, :, z // 2]; k = torch.where(k == wst[:, None], o2[:, :, z // 2 - 1], k); wt = torch.full((B, S), 1 / S, device=dv) - (o2 == wst[:, None, None]).any(2).float() / NC; k, wt = torch.cat([wst[:, None], k], 1), torch.cat([torch.full((B, 1), 1 / NC, device=dv), wt], 1); 
    if CLEAN: o = (c1.amax(-1).clamp(min=0) - 1e-3 * (w * cw + s3 * cs)[..., :24].mean(-1)).sort(1, descending=True).indices; k = torch.cat([o[:, :1], o[:, 1:4][:, 1:2], o.view(B, S, z)[:, 1:, z // 2]], 1); wt = torch.cat([torch.full((B, 1), 1 / NC, device=dv), torch.full((B, 1), (z - 1) / NC, device=dv), torch.full((B, S - 1), z / NC, device=dv)], 1)          # clean family: slices by the 24-h deficit only, the worst course for itself
    f = lambda v: v.gather(1, k[..., None].expand(-1, -1, v.shape[2])); wn, sn = f(w), f(s3)
    for _ in range(0 if CLEAN else 2): wn = (wn + w.mean(1, keepdim=True) - (wn * wt[..., None]).sum(1, keepdim=True)).clamp(0, 1)
    return wn, sn, wt


class Roll(Smin):
    """S1-min of 24 h closed by E, tables kept for every course; r: arm J; pay: USD per kg of tank hydrogen at the end of the course (control R)"""
    def __init__(self, W, r=None, pay=0.0, one=False, nc=17, lam=1.0, calm=None): super().__init__(W, None); self.calm = calm; self.r, self.pay, self.one, self.nc, self.lam = r, pay, one, nc, lam          # nc: 17 | 64 | 256 courses; lam < 1: arm K, U_k = min_a [c_k + (1 - lam) sum_j w_j E(s', past of j) + lam U_k(s')]

    def ebar(self, XW, XS, wt, t, q, dd, pr, L):
        """value of a state after hours 1 .. L of the issue for someone who does not know which course he is on: E averaged over the courses -> [L,B,48,6,5]. E is linear in its coefficients, so these are averaged"""
        W, n = self.W, self.W.E; B, K = wt.shape; out = []; bs = n.basis(n.xy).T; c0 = W.cap[dd.view(B, K)[:, 0], 4:5] * n.c0
        for j in range(1, L + 1): e = (t + j) % W.st.n[q]; x = torch.cat([n.enc(n.inp(window_of(XW[:, j - 1:j + 47], XS[:, j - 1:j + 47], W.st.hod[q, e], W.st.doy[q, e])) + n.pos)[:, -1], (W.cap[dd] - n.cmu) / n.csd], 1); co = (n.coef(x).view(B, K, -1) * wt[..., None]).sum(1); out.append(W.at((SV * (co @ bs) + c0).view((-1,) + n.shape), pr.view(B, K)[:, 0]))
        return torch.stack(out)

    def renew(self, y, t, d, vt, part=24):
        kp = getattr(self, 'kp', STEP); L = self.hours + kp - 1; W, G = self.W, self.W.G6; w, s, wt = chosen(W, y, t, d, self.nc); w72, s72 = w, s; w, s = w[..., :L], s[..., :L]; out = []; part = max(1, 17 * part // w.shape[1])
        if self.one: w, s, wt = w[:, :1], s[:, :1], torch.ones(len(y), 1, device=W.dv)
        K = w.shape[1]; self.wt = wt.float(); pm = odds(energy(W, d, w, s), wt, self.r, "floor").float() if self.r is not None else None
        for i in torch.arange(len(y), device=W.dv).split(part):
            B = len(i); m = B * K; rp = lambda x: x[i].repeat_interleave(K, 0); pw, ps = W.past(y[i], t[i], 47); f = lambda p, x: torch.cat([p[:, None].expand(-1, K, -1), x[i]], 2).flatten(0, 1); XW, XS = f(pw, w), f(ps, s); dd, pr, q = rp(d), rp(vt.float()), W.row[rp(y)]; e = (rp(t) + L) % W.st.n[q]
            V = W.at(W.E(window_of(XW[:, L - 1:], XS[:, L - 1:], W.st.hod[q, e], W.st.doy[q, e]), W.cap[dd]), pr); self.ctx = (w72[i][..., L:], s72[i][..., L:], pm[i, L - 1]) if self.calm is not None and pm is not None else None; V = self.calm(V, XW[:, L - 1:], XS[:, L - 1:], W.st.hod[q, e], W.st.doy[q, e], dd, pr) if self.calm is not None else V; V = V - self.pay * (G.f.float()[None] * W.cap[dd][:, 4:5])[:, :, None, None]; J = []; EB = self.ebar(XW, XS, self.wt[i], rp(t), q, dd, pr, L) if self.lam < 1 else None
            for b in range(L, 0, -9):
                a = max(0, b - 9); n = b - a; h = hours_(G, dd.repeat_interleave(n), XW[:, 47 + a:47 + b].flatten(), XS[:, 47 + a:47 + b].flatten()); h = {c: v.view((m, n) + v.shape[1:]) if torch.is_tensor(v) else v for c, v in h.items()}
                for j in range(n - 1, -1, -1):
                    hj = {c: v[:, j] if torch.is_tensor(v) else v for c, v in h.items()}
                    if EB is not None and a + j + 1 < L: z = EB[a + j]; z = z - z[:, :1, :1, :1]; V = self.lam * V + (1 - self.lam) * z.repeat_interleave(K, 0)
                    V = least1(G, hj, V, pr) if pm is None else least2(G, hj, V, torch.einsum("bkj,bjhma->bkhma", pm[i, a + j], V.view((B, K) + V.shape[1:])).flatten(0, 1), pr); V = V - V[:, :1, :1, :1]
                    if a + j < kp: J.append(V.view((B, K) + V.shape[1:]))
            out.append(torch.stack(J[::-1]))
        self.Jk = torch.cat(out, 1); return (self.Jk * self.wt[None, :, :, None, None, None]).sum(2)


class Close:
    """batch 20: E's table at the end of a course with the hydrogen price of the calm module (rl1/lam.py): V + integral from the tank level to full of (lam - lam_E)"""
    def __init__(self, W, tag):
        from .lam import Delta; z = torch.load(P.ROOT / "out" / "calm" / f"lam_{W.k}{'' if tag == '1' else '_' + tag}.pt", map_location=W.dv); self.net = Delta().to(W.dv).eval().requires_grad_(False); self.net.load_state_dict(z["net"]); self.W = W; f = W.G6.f.float(); self.df, self.mid = f[1:] - f[:-1], (f[1:] + f[:-1]) / 2

    def __call__(self, V, w, s, hod, doy, d, vt):
        from .lam import CC, mix, pi_of; W, B = self.W, len(V); dH = self.df[None] * W.cap[d][:, 4:5]; le = (V[:, :-1] - V[:, 1:]) / dH[:, :, None, None]; m = W.G6.m.float(); st = self.net.state(self.mid[None, :, None].expand(B, -1, len(m)), m[None, None].expand(B, len(self.mid), -1), pi_of(vt)[:, None, None].expand(B, len(self.mid), len(m))); de = self.net(self.net.far(w, s, hod, doy, W.cap[d])[:, None, None], st)
        x = (mix(le, de[..., None]) - le.clamp(1e-3 * CC, .999 * CC)) * dH[:, :, None, None]; V = V.clone(); V[:, :-1] += x.flip(1).cumsum(1).flip(1); return V


def x_of(s, c): return torch.stack([s["H"] / c[:, 4], s["m"] / P.M_MAX, (s["n_on"] + s["n_sb"]) / c[:, 2]], 1).float()


def worth(W, me, q, d, s, w, p, vt, full=True):
    """at the present state: G0 (USD) = min_a sum w q_k - sum w min_a q_k; D = weighted spread over the courses of the hydrogen price U_k(tank - d) - U_k(tank + d), d = one grid step, in USD per kg"""
    Jk, wt = me.Jk[q], me.wt; B, K = wt.shape; un = lambda x: x.repeat_interleave(K, 0); D_ = un(d); g0 = torch.zeros(B, device=d.device)
    if full: Q, _, _ = W.G.act(D_, {k: un(v) for k, v in s.items()}, un(w), un(p), Jk.flatten(0, 1)[..., None], un(vt), table=Jk.flatten(0, 1)[..., None]); Q = Q.view(B, K, -1); ok = Q[:, 0] < 1e29; Q = torch.where(ok[:, None], Q, torch.full_like(Q, 1e9)).double(); g0 = (Q * wt[..., None]).sum(1).amin(1) - (Q.amin(2) * wt).sum(1)
    c = W.G.pl.caps[d]; x = x_of(s, c); v = x[:, 0].clamp(0, 1) ** (1 / 1.5) * 47; at = lambda z: torch.cat([((z.clamp(0, 47) / 47) ** 1.5)[:, None], x[:, 1:]], 1); lo, hi = at(v - 1), at(v + 1); u = lambda z: grid1(W, D_, un(z), Jk.flatten(0, 1)).view(B, K); pr = (u(lo) - u(hi)) / ((hi - lo)[:, :1] * c[:, 4:5].float()); mu = (pr * wt).sum(1, keepdim=True); return g0.clamp(min=0).float(), (((pr - mu) ** 2 * wt).sum(1)).sqrt(), mu[:, 0]


@torch.no_grad()
def test(a):
    """r very large = S1-min's tables; one course = S1-min of that course; r = 0; time"""
    W = World(a.fold); W.nets(); g = torch.Generator(device=W.dv).manual_seed(5); fit, _ = pools(W); y, t, d, vt = draw(W, 20, g, fit); t = t - t % STEP; T = {}
    for nm, me in (("S1-min of rl1.cfit", Smin(W, None)), ("S1-min here", Roll(W)), ("J r 1e9", Roll(W, 1e9)), ("one course S1-min", Roll(W, one=True)), ("one course J r .01", Roll(W, .01, one=True)), ("J r .01", Roll(W, .01)), ("J r 0", Roll(W, 0.0)), ("S1-min + 1 USD/kg", Roll(W, pay=1.0)), ("17 with the new code", Roll(W, nc=-17)), ("64 courses", Roll(W, nc=64)), ("256 courses", Roll(W, nc=256)), ("K lam .999999", Roll(W, lam=.999999)), ("K lam .9", Roll(W, lam=.9)), ("K lam .8", Roll(W, lam=.8))):
        torch.cuda.synchronize(); tic = time.time(); V = me.renew(y, t, d, vt); torch.cuda.synchronize(); T[nm] = V; ref = T["one course S1-min"] if nm.startswith("one") else T["S1-min of rl1.cfit"]; f = W.cap[d, 4].view(1, -1, 1, 1) ; sl = lambda V: ((V[:, :, 8] - V[:, :, 24]) / ((W.G6.f[24] - W.G6.f[8]).float() * f)).mean().item(); print(f"{nm:22s} largest difference {(V - ref).abs().max():.3f} USD, mean {(V - ref).abs().mean():.3f} | hydrogen price between levels 8 and 24 of the tank {sl(V):.3f} USD/kg | {time.time() - tic:.1f} s for 20 plants, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)


@torch.no_grad()
def stats(a):
    """G0 and D along S1-min's own play on training years (first 24 h of every window left out)"""
    W = World(a.fold); W.nets(); g = torch.Generator(device=W.dv).manual_seed(31); fit, _ = pools(W); me = Roll(W); O = []; tic = time.time()
    for b in range(1):
        y, t, d, vt = draw(W, 64, g, fit); t = t - t % STEP; r = W.row[y]; c = W.G.pl.caps[d]; u = lambda: torch.rand(len(y), generator=g, device=W.dv, dtype=torch.float64); z = torch.zeros(len(y), device=W.dv, dtype=torch.float64); s = dict(E=(P.SOC_MIN + (P.SOC_MAX - P.SOC_MIN) * u()) * c[:, 3], H=u() ** 1.5 * c[:, 4], m=P.M_MIN + (P.M_MAX - P.M_MIN) * u(), n_on=z.clone(), n_sb=torch.round(u() * c[:, 2]), prod=z.clone()); sim = Sim(c, hard=True); me.key = None
        for h in range(30 if a.smoke else 120):
            J = me(y, t, d, vt); w, p = W.st.cf_wind[r, t], W.st.cf_pv[r, t]
            if h >= 24: g0, D, mu = worth(W, me, int(t[0]) % STEP, d, s, w, p, vt); O.append(torch.stack([g0, D, mu, (s["H"] / c[:, 4]).float(), y.float(), d.float(), vt.float()]).cpu())
            s, _ = sim.step(s, W.G.act(d, s, w, p, J[..., None], vt).double(), w.double(), p.double()); t = t + 1
    O = torch.cat(O, 1); None if a.smoke else torch.save(O, PO / f"worth_{a.fold}.pt"); q = lambda v: [round(x, 3) for x in torch.quantile(v[::2] if len(v) > 1e6 else v, torch.tensor([.1, .25, .5, .75, .9])).tolist()]; print(f"{PO.name} fold {a.fold}: {O.shape[1]} hours, {time.time() - tic:.0f} s | G0 below 0.01 USD in {100 * (O[0] < .01).float().mean():.0f} %, below 1 USD in {100 * (O[0] < 1).float().mean():.0f} %, quantiles 10 25 50 75 90 {q(O[0])} | D USD/kg {q(O[1])}, zero in {100 * (O[1] < 1e-4).float().mean():.1f} % | mean hydrogen price {O[2].mean():.2f}", flush=True)


def mix(o, D, z, tank):
    """arm L: weight of N4 from four numbers fitted on paired real costs (scripts/lfit.py); inputs as there"""
    F = torch.stack([torch.ones_like(D), torch.log((D + 1e-3) / o["D"]).clamp(-4, 3), ((z - o["zm"]) / o["zs"]).clamp(-3, 3), tank * 2 - 1], 1); return torch.sigmoid(F[:, o["use"]] @ o["th"].float())


@torch.no_grad()
def score(a):
    """whole years, five plants, aim 8800 t, N4's tonne table, as cfit.held. arm S | J (--r) | R (--pay) | M (--ref: G0ref or Dref, --by g0|d)  -> out/{level}/{where}_{arm}_{k}_r{name}.pt"""
    from .common import KEYS, PL, Own, start as start_state
    from .fores import play
    from .hist import OUT
    from .p15 import STOP
    z_ = torch.load(FAM / f"fuse_{a.fold}.pt") if (a.arm == "J" and a.r is None) or (a.arm == "M" and a.ref is None) else None; a.r = z_["r"] if a.arm == "J" and a.r is None else a.r; a.ref = z_[a.by] if a.arm == "M" and a.ref is None else a.ref; W = World(a.fold, only=None if STEP > 1 else HELD15[a.fold] if a.where == "held" else FOLD[a.fold]); W.nets(); st, dv, k = W.st, W.dv, a.fold; te = pools(W)[1] if a.where == "held" else len(W.train) + torch.arange(len(W.years) - len(W.train), device=dv); sub = __import__('os').environ.get('SUB'); te = te[[int(v) for v in sub.split(',')]] if sub else te; n = len(te); Yn = [W.years[i] for i in te.tolist()]; o_ = torch.load(OUT / f"twotables_c{k}N4_u{STOP[k]}.pt", map_location=dv); d = torch.tensor(PL, device=dv).repeat_interleave(n); y = te.repeat(5); r = W.row[y]; own = Own(o_["now"], o_["years"], torch.arange(5, device=dv).repeat_interleave(n), st.source_year[r]); T = 240 if a.smoke else 8760; tic = time.time(); V0 = {}; TH = torch.load(FAM / f'larm_{k}.pt', map_location=dv) if a.arm == 'L' else None; T3 = torch.load(FAM / f'larm3_{k}{a.form}.pt', map_location=dv) if a.arm == 'T' else None; SP = s24(W) if a.arm == 'T' else None; Grid.LOW = a.low; me = Roll(W, a.r if a.arm == "J" else None, a.pay if a.arm == "R" else 0.0, nc=a.nc, lam=a.lam, calm=Close(W, a.calm) if a.calm else None)
    if a.batt: from .bat2 import RollB; assert a.arm == "S" and a.low and a.lam == 1; me = RollB(W, a.batt, a.nc)
    full = me.renew; me.renew = lambda *q: full(*q, part=a.part); LOG = []; f = PO / f"{a.where}_{a.arm}_{k}_r{a.name}.pt"
    def pick(t, s):
        if t % 1460 == 1459: print(f'   arm {a.arm} {a.name} {PO.name} fold {k} hour {t}, {time.time() - tic:.0f} s', flush=True)
        vt = P.C_SHORT * own(t // 24, (T + 40 - s["prod"]).float()); V0.update(vt=vt) if t % STEP == 0 or not V0 else None; tt = torch.full((len(r),), t, device=dv); J = me(y, tt, d, V0["vt"]) if a.arm not in "NE" else W.n4(y, tt, d, vt) if a.arm == "N" else W.cbar(y, tt, d, vt); w, p = st.cf_wind[r, t], st.cf_pv[r, t]; act = (lambda U: me.act(d, s, w, p, U, vt)) if a.batt else lambda U: W.G.act(d, s, w, p, U[..., None], vt)
        if a.arm == "T":
            _, D, _ = worth(W, me, t % STEP, d, s, w, p, vt, False); m = mix3(T3, D, SP[y, min(t // STEP, 2919)]); nrm = lambda U: U - U[:, :1, :1, :1]; U3 = [J, nrm(W.n4(y, tt, d, vt)), nrm(W.cbar(y, tt, d, vt))]; A = act(sum(m[:, i, None, None, None] * U for i, U in enumerate(U3)))
            if t % 5 == 0: e = [((A - act(U)).abs().amax(1) < 5e-3).float() for U in U3]; LOG.append(torch.stack([m[:, 1], m[:, 2], e[0], e[1], e[2]]).cpu())
            return A.double()
        if a.arm not in "ML": return act(J).double()
        g0, D, _ = worth(W, me, t % STEP, d, s, w, p, vt, a.by == 'g0'); q = g0 if a.by == "g0" else D; m = q / (q + a.ref) if a.arm == "M" else mix(TH, D, net_energy(W, y, tt - t % STEP, d), (s["H"] / W.G.pl.caps[d][:, 4]).float()); U = W.n4(y, tt, d, vt); U = U - U[:, :1, :1, :1]; A = act((1 - m)[:, None, None, None] * J + m[:, None, None, None] * U)
        if t % 5 == 0: x, z = [(A - act(v)).abs().amax(1) < 5e-3 for v in (J, U)]; LOG.append(torch.stack([m, (x & z).float(), (x & ~z).float(), (~x & z).float(), (~x & ~z).float()]).cpu())
        return A.double()
    if a.arm == "F": from .fores import foresight; Z = [foresight(W.G6, W.G.pl, d[i], st.cf_wind[r[i], :T], st.cf_pv[r[i], :T], start_state(W.G.pl.caps[d[i]])) for i in torch.arange(len(d), device=dv).split(5)]; Z = {z: torch.cat([q[z] for q in Z]) for z in Z[0]}
    from . import fores; fores.FULLREC, fores.REC = True, (None if a.arm == "F" else [])
    o = {z: v.cpu() for z, v in (Z if a.arm == "F" else play(W.G.pl, d, st.cf_wind[r, :T], st.cf_pv[r, :T], start_state(W.G.pl.caps[d]), pick)).items() if z in KEYS}; L = torch.stack(LOG).mean((0, 2)).tolist() if LOG else None; None if a.smoke else torch.save(dict(res=o, years=Yn, log=L, arm=a.arm, low=a.low, nc=a.nc, lam=a.lam, r=a.r, pay=a.pay, ref=a.ref, by=a.by), f)
    if fores.REC and not a.smoke: torch.save(dict(x=torch.stack(fores.REC, 2), what=("tank kg", "methanol kg", "unserved kWh", "cold starts", "battery kWh", "load", "warm modules"), years=Yn, plants=PL), PO / f"hours_{f.name}")          # [6, plants x years, 8760]
    print(f"{PO.name} fold {k} {a.where} {Yn} arm {a.arm} {a.name} (courses {a.nc}, lam {a.lam}, battery for the lowest load only {a.low}, r {a.r}, pay {a.pay}, ref {a.ref} {a.by}): settled {o['settled'].mean():.2f}, by plant {[round(v, 1) for v in o['settled'].view(5, n).mean(1).tolist()]}, shortage {o['short'].mean():.2f} unserved {o['uns'].mean():.2f} cold {o['coldc'].mean():.2f}" + (f" | mean m {L[0]:.3f}, action the same as both {L[1]:.2f}, only the roll-out {L[2]:.2f}, only N4 {L[3]:.2f}, neither {L[4]:.2f}" if L and a.arm != "T" else f" | mean weight N4 {L[0]:.3f}, E {L[1]:.3f}, action the same as S1-min {L[2]:.2f}, N4 {L[3]:.2f}, E {L[4]:.2f}" if L else "") + f" | {time.time() - tic:.0f} s, peak {torch.cuda.max_memory_reserved() / 1e9:.1f} GB", flush=True)


def net_energy(W, y, t0, d): w, s, wt = W.courses(y, t0, d); c = W.cap[d]; e = ((w[..., :24] * c[:, :1, None] + s[..., :24] * c[:, 1:2, None]).sum(2) * wt).sum(1); return (e - 24 * NMIN) / EH / c[:, 4]


@torch.no_grad()
def lplay(a):
    """arm L, data of one level: windows of training years played by S1-min (half) or N4 (half); every 6th hour, where the two disagree, each choice is played once, then E for 168 h on the real weather. Kept: y, t, d, vt, tank, D, z, D_roll, D_N4 = cost of N4's choice minus that of the roll-out's as each of the two sees it, Y = realised"""
    W = World(a.fold); Grid.LOW = a.low; TH = torch.load(FAM / f'larm_{a.fold}.pt', map_location=W.dv) if a.arm == 'L' else None; W.nets(); dv = W.dv; g = torch.Generator(device=dv).manual_seed(4100 + a.seed); fit, held = pools(W); me, m2 = Roll(W), Roll(W); O = []; tic = time.time(); H = 24 if a.smoke else 168          # --arm L: round 2, both choices followed by the blend L of round 1
    def blend(y, t, d, vt, s, me, J=None): J = me(y, t, d, vt) if J is None else J; U = W.n4(y, t, d, vt); _, D, _ = worth(W, me, int(t[0]) % STEP, d, s, None, None, vt, False); m = mix(TH, D, net_energy(W, y, t - t % STEP, d), (s['H'] / W.G.pl.caps[d][:, 4]).float())[:, None, None, None]; return (1 - m) * J + m * (U - U[:, :1, :1, :1])
    for b in range(2 if a.smoke else a.n):
        y, t, d, vt = draw(W, 48, g, held if b % 5 == 4 else fit); t = t - t % STEP; r = W.row[y]; c = W.G.pl.caps[d]; u = lambda: torch.rand(len(y), generator=g, device=dv, dtype=torch.float64); z = torch.zeros(len(y), device=dv, dtype=torch.float64); s = dict(E=(P.SOC_MIN + (P.SOC_MAX - P.SOC_MIN) * u()) * c[:, 3], H=u() ** 1.5 * c[:, 4], m=P.M_MIN + (P.M_MAX - P.M_MIN) * u(), n_on=z.clone(), n_sb=torch.round(u() * c[:, 2]), prod=z.clone()); sim = Sim(c, hard=True); me.key = None; F = []; half = (torch.arange(len(y), device=dv) % 2 == 0)[:, None]
        for h in range(26 if a.smoke else 73):
            J = me(y, t, d, vt); U = W.n4(y, t, d, vt); U = U - U[:, :1, :1, :1]; w, p = W.st.cf_wind[r, t], W.st.cf_pv[r, t]; act = lambda V: W.G.act(d, s, w, p, V[..., None], vt).double(); A1, A2 = act(J), act(U)
            if h and h % (6 if TH is None else 12) == 0 and (TH is None or h >= 24):
                Q1, Q2, _ = W.G.act(d, s, w, p, J[..., None], vt, table=U[..., None]); k1, k2 = Q1.argmin(1, keepdim=True), torch.where(Q1 > 1e29, Q1, Q2).argmin(1, keepdim=True); q = lambda Q: (Q.gather(1, k2) - Q.gather(1, k1))[:, 0]; g0, D, mu = worth(W, me, int(t[0]) % STEP, d, s, w, p, vt); zz = net_energy(W, y, t - t % STEP, d); i = (A1 - A2).abs().amax(1) > 5e-3; i = torch.nonzero(i if TH is None else i & ((D > TH['D']) | (torch.rand(len(y), generator=g, device=dv) < .5))).flatten(); wq = torch.ones_like(D) if TH is None else torch.where(D > TH['D'], 1., 2.);          # round 2: two thirds of the pairs above the median of D, weight 2 for the others
                F.append((dict((n, v[i]) for n, v in s.items()), A1[i], A2[i], y[i], t[i], d[i], vt[i], torch.stack([y.float(), t.float(), d.float(), vt.float(), (s["H"] / c[:, 4]).float(), D, zz.float(), q(Q1), q(Q2), g0, mu] + ([wq] if TH is not None else []))[:, i]))
            s, _ = sim.step(s, torch.where(half, A1, A2), w.double(), p.double()); t = t + 1
        cat = lambda j: torch.cat([f[j] for f in F]); S = {n: torch.cat([f[0][n] for f in F]).repeat(2) for n in s}; act = torch.cat([cat(1), cat(2)]); Y, T, D_, V = [cat(j).repeat(2) for j in (3, 4, 5, 6)]; R = W.row[Y]; C5 = W.G.pl.caps[D_]; sim = Sim(C5, hard=True); cost = torch.zeros(len(Y), device=dv, dtype=torch.float64)
        for h in range(H + 1):
            w, p = W.st.cf_wind[R, T], W.st.cf_pv[R, T]
            if h and TH is not None:
                if not (T % STEP == T[0] % STEP).all(): raise ValueError("hours of the pairs differ")
                act = W.G.act(D_, S, w, p, blend(Y, T, D_, V, S, m2)[..., None], V).double()
            elif h: act = torch.cat([W.G.act(D_[i], {n: v[i] for n, v in S.items()}, w[i], p[i], W.cbar(Y[i], T[i], D_[i], V[i])[..., None], V[i]) for i in torch.arange(len(Y), device=dv).split(1024)]).double()
            S, o = sim.step(S, act, w.double(), p.double()); cost += o["c_run"] + o["c_uns"] + o["c_cold"] - V * o["m_MeOH"] / 1000; T = T + 1
        e = grid1(W, D_, x_of(S, C5), blend(Y, T - 1, D_, V, S, m2)) if TH is not None else torch.cat([grid1(W, D_[i], x_of({n: v[i] for n, v in S.items()}, C5[i]), W.cbar(Y[i], T[i] - 1, D_[i], V[i])) for i in torch.arange(len(Y), device=dv).split(1024)]); cost += e.double(); n = len(Y) // 2; yy = (cost[n:] - cost[:n]).float(); O.append(torch.cat([torch.cat([f[7] for f in F], 1), yy[None]]).cpu())
        if b % 10 == 1: X = torch.cat(O, 1); print(f"{PO.name} fold {a.fold}: {b + 1} batches, {X.shape[1]} pairs, {(time.time() - tic) / (b + 1):.0f} s each | realised cost of N4's choice minus the roll-out's {X[-1].mean():+.1f} USD, spread {X[-1].std():.0f} | as the roll-out sees it {X[7].mean():+.1f}, as N4 sees it {X[8].mean():+.1f} | peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        if not a.smoke and (b % 10 == 9 or b == a.n - 1): torch.save(torch.cat(O, 1), PO / f"lpairs{'2' if TH is not None else ''}_{a.fold}_{a.seed}.pt")


def mix3(o, D, s):
    """arm T (L with three partners): weights of S1-min, N4, E by softmax from ln(D / median) and s (scripts/s24.py); fitted in scripts/lfit3.py -> [B,3]"""
    F = torch.stack([torch.ones_like(D), torch.log((D + 1e-3) / o["D"]).clamp(-4, 3), ((s - o["sm"]) / o["ss"]).clamp(-3, 3)], 1); z = F @ o["th"].float().to(D.device).T; return torch.cat([torch.zeros_like(z[:, :1]), z], 1).softmax(1)


def s24(W): z = torch.load(PO / "s24.pt"); return torch.stack([z[v] for v in W.years]).to(W.dv)


@torch.no_grad()
def lplay3(a):
    """pairs with a third branch: windows of training years played by S1-min, N4 or E (a third each); every 6th hour, where N4's or E's action differs, the actions are played once each from the same state, then E for 168 h on the real weather. d = cost of that action minus that of S1-min's action, as each of the three tables sees it.
    rows: y t d vt tank D s z | dS2 dN2 dE2 | dS3 dN3 dE3 | has2 has3 | Y2 Y3   (2: N4's action, 3: E's action; has3 only where it differs from both)"""
    W = World(a.fold); Grid.LOW = a.low; W.nets(); dv = W.dv; g = torch.Generator(device=dv).manual_seed(5100 + a.seed); fit, held = pools(W); me = Roll(W); SP = s24(W); O = []; tic = time.time(); H = 24 if a.smoke else 168
    for b in range(2 if a.smoke else a.n):
        y, t, d, vt = draw(W, 48, g, held if b % 5 == 4 else fit); t = t - t % STEP; r = W.row[y]; c = W.G.pl.caps[d]; u = lambda: torch.rand(len(y), generator=g, device=dv, dtype=torch.float64); z = torch.zeros(len(y), device=dv, dtype=torch.float64); s = dict(E=(P.SOC_MIN + (P.SOC_MAX - P.SOC_MIN) * u()) * c[:, 3], H=u() ** 1.5 * c[:, 4], m=P.M_MIN + (P.M_MAX - P.M_MIN) * u(), n_on=z.clone(), n_sb=torch.round(u() * c[:, 2]), prod=z.clone()); sim = Sim(c, hard=True); me.key = None; F = []; who = torch.arange(len(y), device=dv) // 2 % 3
        for h in range(26 if a.smoke else 73):
            nrm = lambda U: U - U[:, :1, :1, :1]; J = me(y, t, d, vt); V3 = [J, nrm(W.n4(y, t, d, vt)), nrm(W.cbar(y, t, d, vt))]; w, p = W.st.cf_wind[r, t], W.st.cf_pv[r, t]; A = torch.stack([W.G.act(d, s, w, p, V[..., None], vt).double() for V in V3])          # [3,B,4]
            if h and h % (7 if a.ages else 6) == 0:          # --ages: the issue is 0, 1 or 2 hours old in turn
                Q = []
                for V in V3: q1, q2, _ = W.G.act(d, s, w, p, J[..., None], vt, table=V[..., None]); Q.append(torch.where(q1 > 1e29, q1, q2))
                k = [q.argmin(1, keepdim=True) for q in Q]; df = lambda i: [(q.gather(1, k[i]) - q.gather(1, k[0]))[:, 0] for q in Q]; far = lambda i, j: (A[i] - A[j]).abs().amax(1) > 5e-3; h2, h3 = far(1, 0), far(2, 0) & far(2, 1); _, D, _ = worth(W, me, int(t[0]) % STEP, d, s, w, p, vt, False); zz = net_energy(W, y, t - t % STEP, d); i = torch.nonzero(h2 | h3).flatten()
                F.append((dict((n, v[i]) for n, v in s.items()), A[:, i], y[i], t[i], d[i], vt[i], torch.stack([y.float(), t.float(), d.float(), vt.float(), (s["H"] / c[:, 4]).float(), D, SP[y, (t // STEP).clamp(max=2919)], zz.float()] + df(1) + df(2) + [h2.float(), h3.float()])[:, i]))
            s, _ = sim.step(s, A[who, torch.arange(len(y), device=dv)], w.double(), p.double()); t = t + 1
        cat = lambda j, x=0: torch.cat([f[j] for f in F], x); R0 = cat(6, 1); n = R0.shape[1]; i2, i3 = [torch.nonzero(R0[j] > 0).flatten() for j in (14, 15)]; ix = torch.cat([torch.arange(n, device=dv), i2, i3]); A = cat(1, 1); act = torch.cat([A[0], A[1][i2], A[2][i3]]); S = {q: torch.cat([f[0][q] for f in F])[ix] for q in s}; Y, T, D_, V = [cat(j)[ix] for j in (2, 3, 4, 5)]; R = W.row[Y]; C5 = W.G.pl.caps[D_]; sim = Sim(C5, hard=True); cost = torch.zeros(len(Y), device=dv, dtype=torch.float64); part = lambda: torch.arange(len(Y), device=dv).split(1024)
        for h in range(H + 1):
            w, p = W.st.cf_wind[R, T], W.st.cf_pv[R, T]
            if h: act = torch.cat([W.G.act(D_[i], {q: v[i] for q, v in S.items()}, w[i], p[i], W.cbar(Y[i], T[i], D_[i], V[i])[..., None], V[i]) for i in part()]).double()
            S, o = sim.step(S, act, w.double(), p.double()); cost += o["c_run"] + o["c_uns"] + o["c_cold"] - V * o["m_MeOH"] / 1000; T = T + 1
        cost += torch.cat([grid1(W, D_[i], x_of({q: v[i] for q, v in S.items()}, C5[i]), W.cbar(Y[i], T[i] - 1, D_[i], V[i])) for i in part()]).double(); nan = torch.full((2, n), float("nan"), device=dv); nan[0, i2] = (cost[n:n + len(i2)] - cost[i2]).float(); nan[1, i3] = (cost[n + len(i2):] - cost[i3]).float(); O.append(torch.cat([R0, nan]).cpu())
        if b % 5 == 1: X = torch.cat(O, 1); m = lambda j, q: X[j][X[q] > 0].mean().item(); print(f"{PO.name} fold {a.fold}: {b + 1} batches, {X.shape[1]} states, {(time.time() - tic) / (b + 1):.0f} s each | N4's action {int(X[14].sum())}: seen by S1-min {m(8, 14):+.1f}, N4 {m(9, 14):+.1f}, E {m(10, 14):+.1f}, realised {m(16, 14):+.1f} | E's action {int(X[15].sum())}: seen by S1-min {m(11, 15):+.1f}, N4 {m(12, 15):+.1f}, E {m(13, 15):+.1f}, realised {m(17, 15):+.1f} | peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        if not a.smoke and (b % 10 == 9 or b == a.n - 1): torch.save(torch.cat(O, 1), PO / f"lpairs3{'a' if a.ages else ''}_{a.fold}_{a.seed}.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--fold", type=int, required=True); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--where", default="held"); ap.add_argument("--arm", default="S"); ap.add_argument("--name", default="1"); ap.add_argument("--r", type=float, default=None); ap.add_argument("--pay", type=float, default=0.0); ap.add_argument("--ref", type=float, default=None); ap.add_argument("--by", default="d"); ap.add_argument("--low", action="store_true"); ap.add_argument("--ages", action="store_true"); ap.add_argument("--calm", default="", help="calm module: 1 = out/calm/lam_{k}.pt, else lam_{k}_{tag}.pt"); ap.add_argument("--batt", type=int, default=0, help="B2: battery level as a state in the first hours of the sweep"); ap.add_argument("--nc", type=int, default=17); ap.add_argument("--lam", type=float, default=1.0); ap.add_argument("--n", type=int, default=60); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--form", default="", help="arm T: which fitted weights, out/p15w_b100/larm3_{k}{form}.pt"); ap.add_argument("--part", type=int, default=12); a = ap.parse_args(); dict(fitr=fitr, rpick=rpick, test=test, stats=stats, score=score, lplay=lplay, lplay3=lplay3)[a.cmd](a)
