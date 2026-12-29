"""B2: S1-min with the battery level as a state (4 levels) in the first 12 h of every course; after that the sweep knows no battery (as before), so energy stored beyond hour 12 has no value.
Battery as in B1: surplus goes in, it comes out only for the lowest load the ramp allows (and the electrolysis that load needs with an empty tank).
check: python -m rl1.bat2 --fold 2    play: python -m rl1.fuse score --fold k --where held --arm S --low --batt 12 --name b2"""
import argparse, time
import torch
from . import params as P
from .bat4 import NE, limits
from .fast import hours as hours_, least1
from .fuse import Roll, chosen
from .grid import NA, NM, Grid, hour
from .p15 import STEP, World, draw, pools
from .qpred import window_of


def level(c, Ek, b):
    """battery energy before the hour (after the loss) and net power b (+ in) -> lower level and share of the way to the next"""
    E1 = Ek + P.ETA_CH * b.clamp(min=0) - (-b).clamp(min=0) / P.ETA_DIS; e = ((E1 / c - P.SOC_MIN) / (P.SOC_MAX - P.SOC_MIN) * (NE - 1)).clamp(0, NE - 1); j = e.floor().clamp(max=NE - 2).long(); return j, e - j


def look(V, k, fh, fa, fe, G):
    """V [M,NE,nH,NM,NA] flat per row, k corner"""
    s = NM * NA; z = G.nH * s; W = V.reshape(-1); q = k + (torch.arange(len(V), device=k.device) * NE * z).view((-1,) + (1,) * (k.dim() - 1)); at = lambda q: (W[q] * (1 - fa) + W[q + 1] * fa) * (1 - fh) + (W[q + s] * (1 - fa) + W[q + s + 1] * fa) * fh; return at(q) * (1 - fe) + at(q + z) * fe


def back(G, d, w, s, V, price, off=False):
    """V [R,NE,nH,NM,NA] after the hour -> before it. Loads twice: without discharge (never with unserved power) and with it (only the lowest allowed load, unserved power allowed). off: battery switched off (test)"""
    R = len(d); r = lambda x: x.repeat_interleave(NE, 0); c = G.pl.caps[d].float(); C = r(c); v5 = lambda x: x.view(-1, 1, 1, 1, 1); M = R * NE; lev = torch.linspace(P.SOC_MIN, P.SOC_MAX, NE, device=G.dev); Ek, ch, di = limits(G.pl, r(d), (lev[None] * c[:, 3:4]).reshape(-1)); ch, di = (ch * 0, di * 0) if off else (ch, di)
    A = G.fa[None] * C[:, 2:3]; m = G.m.repeat(2)[None].expand(M, 2 * NM); dis = torch.cat([torch.zeros(M, 1, NM, device=G.dev), di[:, None, None].expand(M, 1, NM)], 2); h = hour(G.pl, r(d), r(w), r(s), G.f[None] * C[:, 4:5], m, ncap=A, bat=(ch, dis)); je, fe = level(C[:, 3].view(-1, 1, 1), Ek.view(-1, 1, 1), h["b"])
    if off: je, fe = torch.arange(NE, device=G.dev).repeat(R).clamp(max=NE - 2).view(-1, 1, 1).expand_as(je), (torch.arange(NE, device=G.dev).repeat(R) == NE - 1).float().view(-1, 1, 1).expand_as(fe)
    i, fh = G.idx(h["H1"], v5(C[:, 4])); x = ((h["n"] + h["nsb"]) / v5(C[:, 2])).float().clamp(0, 1) * (NA - 1); j = x.floor().clamp(max=NA - 2).long(); sh = i.shape; mi = torch.arange(NM, device=G.dev).repeat(2).view(1, 1, -1, 1, 1); f = lambda y: y.expand(sh).flatten(3); k = ((je[..., None, None] * G.nH + i) * NM + mi) * NA + j
    vr = V[:, None].expand(-1, NE, -1, -1, -1, -1).flatten(0, 1); X = look(vr, f(k), f(fh), f(x - j), f(fe[..., None, None]), G) + f(h["cost"]) - (m[0] / 1000).view(1, 1, -1, 1) * r(price).view(-1, 1, 1, 1); J, E = sh[3], sh[4]; ia = torch.arange(NA, device=G.dev); e = (torch.arange(J, device=G.dev)[:, None, None] * E + torch.stack([ia * 0, ia * 0 + 1, ia + 2])[None]).flatten(0, 1)
    n = f(h["n"]); Q = X[:, :, :, e] + P.C_COLD * (n[:, :, :, e] - A.view(M, 1, 1, 1, NA)).clamp(min=0); bad = f(h["uns"] > 1e-3)[:, :, :NM, e]; v1 = torch.where(bad, torch.full_like(Q[:, :, :NM], 1e12), Q[:, :, :NM]).amin(3); v2 = Q[:, :, NM:].amin(3); u = torch.where(G.ok[None, None, :, :, None], v1[:, :, None], torch.full_like(v1[:, :, None], 1e30)).amin(3); return torch.minimum(u, v2[:, :, G.mlo]).view((R, NE) + v2.shape[1:])


class RollB(Roll):
    def __init__(self, W, hb=12, nc=17, off=False): super().__init__(W, nc=nc); self.hb, self.off = hb, off

    def renew(self, y, t, d, vt, part=12):
        L = self.hours + STEP - 1; W, G = self.W, self.W.G6; w, s, wt = chosen(W, y, t, d, self.nc); w, s = w[..., :L], s[..., :L]; K = w.shape[1]; self.wt = wt.float(); out = []; part = max(1, 17 * part // K)
        for i in torch.arange(len(y), device=W.dv).split(part):
            B = len(i); m = B * K; rp = lambda x: x[i].repeat_interleave(K, 0); pw, ps = W.past(y[i], t[i], 47); f = lambda p, x: torch.cat([p[:, None].expand(-1, K, -1), x[i]], 2).flatten(0, 1); XW, XS = f(pw, w), f(ps, s); dd, pr, q = rp(d), rp(vt.float()), W.row[rp(y)]; e = (rp(t) + L) % W.st.n[q]; V = W.at(W.E(window_of(XW[:, L - 1:], XS[:, L - 1:], W.st.hod[q, e], W.st.doy[q, e]), W.cap[dd]), pr); J = []
            for b in range(L, self.hb, -7):
                a = max(self.hb, b - 7); n = b - a; h = hours_(G, dd.repeat_interleave(n), XW[:, 47 + a:47 + b].flatten(), XS[:, 47 + a:47 + b].flatten()); h = {c: v.view((m, n) + v.shape[1:]) if torch.is_tensor(v) else v for c, v in h.items()}
                for j in range(n - 1, -1, -1): V = least1(G, {c: v[:, j] if torch.is_tensor(v) else v for c, v in h.items()}, V, pr); V = V - V[:, :1, :1, :1]
            V = V[:, None].expand(-1, NE, -1, -1, -1)
            for a in range(self.hb - 1, -1, -1):
                V = back(G, dd, XW[:, 47 + a], XS[:, 47 + a], V, pr, self.off); V = V - V[:, :1, :1, :1, :1]
                if a < STEP: J.append((V.reshape((B, K) + V.shape[1:]) * self.wt[i].view(B, K, 1, 1, 1, 1)).sum(1))
            out.append(torch.stack(J[::-1]))
        return torch.cat(out, 1)

    def act(self, d, s, w, sp, V, vt, nl=21):
        """Grid.act with the rule of B1; V [B,NE,nH,NM,NA] value after the hour by battery level"""
        G = self.W.G6; B = len(d); f = lambda x: x.float(); c = G.pl.caps[d].float(); v5 = lambda x: x.view(-1, 1, 1, 1, 1); m0 = f(s["m"]); lo = (m0 - P.RAMP).clamp(min=P.M_MIN)[:, None]; hi = (m0 + P.RAMP).clamp(max=P.M_MAX)[:, None]; m = torch.cat([lo, hi, torch.linspace(P.M_MIN, P.M_MAX, nl, device=G.dev)[None].expand(B, nl)], 1); ok = (m >= lo - 1e-3) & (m <= hi + 1e-3); fl = torch.zeros_like(ok); fl[:, 0] = True; Ek, ch, di = limits(G.pl, d, f(s["E"])); A = f(s["n_on"] + s["n_sb"])[:, None]
        h = hour(G.pl, d, w, sp, f(s["H"])[:, None], m, ncap=A, bat=(ch, torch.cat([di[:, None], torch.zeros(B, m.shape[1] - 1, device=G.dev)], 1)[:, None])); je, fe = level(c[:, 3].view(-1, 1, 1), Ek.view(-1, 1, 1), h["b"]); i, fh = G.idx(h["H1"], v5(c[:, 4])); x = ((h["n"] + h["nsb"]) / v5(c[:, 2])).float().clamp(0, 1) * (NA - 1); ja = x.floor().clamp(max=NA - 2).long(); fa = x - ja; z = m.contiguous(); j = (torch.searchsorted(G.m, z, right=True) - 1).clamp(0, NM - 2); fm = ((z - G.m[j]) / (G.m[j + 1] - G.m[j])).clamp(0, 1).view(B, 1, -1, 1, 1); j = j.view(B, 1, -1, 1, 1); g = lambda mm: look(V, ((je[..., None, None] * G.nH + i) * NM + mm) * NA + ja, fh, fa, fe[..., None, None], G)
        Q = h["cost"] + P.C_COLD * (h["n"] - v5(A)).clamp(min=0) - v5(f(vt)) * m.view(B, 1, -1, 1, 1) / 1000 + g(j) * (1 - fm) + g(j + 1) * fm; Q = torch.where(~ok.view(B, 1, -1, 1, 1) | ((h["uns"] > 1e-3) & ~fl.view(B, 1, -1, 1, 1)), torch.full_like(Q, 1e30), Q); k = Q.reshape(B, -1).argmin(1, keepdim=True); p = lambda y: y.expand_as(Q).reshape(B, -1).gather(1, k)[:, 0]; return torch.stack([p(h["P"]) / (P.M_PEM * c[:, 2]), p(m.view(B, 1, -1, 1, 1)), p(h["b"][..., None, None]) / (P.C_RATE * c[:, 3]), p(h["nsb"]) / c[:, 2]], -1)


@torch.no_grad()
def check(a):
    """1 battery switched off = the roll-out without battery; 2 with a value that does not depend on the battery the action is Grid.act's (rule of B1); 3 the worth of a full battery; 4 time"""
    W = World(a.fold); W.nets(); g = torch.Generator(device=W.dv).manual_seed(5); fit, held = pools(W); y, t, d, vt = draw(W, 24, g, held); t = t - t % STEP; A = Roll(W).renew(y, t, d, vt, part=12); B = RollB(W, off=True).renew(y, t, d, vt); e = (B - A[:, :, None]).abs(); print(f"1 battery off against the roll-out: mean {e.mean():.3f}, largest {e.max():.2f} USD, spread of the values {A.std():.0f}", flush=True)
    tic = time.time(); X = RollB(W); V = X.renew(y, t, d, vt); torch.cuda.synchronize(); print(f"4 one renewal of {len(y)} plants {time.time() - tic:.1f} s, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB; finite {torch.isfinite(V).all().item()}")
    print("3 value of the battery by level against empty, USD, mean over the plants: empty tank", [round((V[0, :, q, 0, 0, 0] - V[0, :, 0, 0, 0, 0]).mean().item()) for q in range(NE)], "half full tank", [round((V[0, :, q, 30, 0, 0] - V[0, :, 0, 30, 0, 0]).mean().item()) for q in range(NE)], "capacity MWh", round(W.G.pl.caps[d][:, 3].mean().item(), 1))
    c = W.G.pl.caps[d]; u = lambda: torch.rand(len(y), generator=g, device=W.dv, dtype=torch.float64); r = W.row[y]; Grid.LOW = True; bad = 0; dif = 0; n = 0
    for _ in range(20):
        s = dict(E=(P.SOC_MIN + (P.SOC_MAX - P.SOC_MIN) * u()) * c[:, 3], H=u() ** 1.5 * c[:, 4], m=P.M_MIN + (P.M_MAX - P.M_MIN) * u(), n_on=u() * 0, n_sb=torch.round(u() * c[:, 2])); w, p = W.st.cf_wind[r, t], W.st.cf_pv[r, t]; a1 = W.G.act(d, s, w, p, A[0][..., None], vt); a2 = X.act(d, s, w, p, A[0][:, None].expand(-1, NE, -1, -1, -1), vt); a3 = X.act(d, s, w, p, V[0], vt); bad += ((a1 - a2).abs().amax(1) > 5e-3).sum().item(); dif += ((a1 - a3).abs().amax(1) > 5e-3).sum().item(); n += len(d)
    print(f"2 same action as Grid.act with a value without battery: {n - bad} of {n}; the battery in the value changes the action in {dif} of {n}")


@torch.no_grad()
def count(a):
    """no result of cost: S1-min with the rule of B1 is played over the withheld years; on its states in hours with wind below .1 and in the 12 h before them (hours of issue only), how often does the battery in the value change the action?"""
    from .common import PL, Own, start as start_state
    from .fores import play
    from .hist import OUT
    from .p15 import STOP
    W = World(a.fold); W.nets(); st, dv, k = W.st, W.dv, a.fold; te = pools(W)[1]; n = len(te); o_ = torch.load(OUT / f"twotables_c{k}N4_u{STOP[k]}.pt", map_location=dv); d = torch.tensor(PL, device=dv).repeat_interleave(n); y = te.repeat(5); r = W.row[y]; own = Own(o_["now"], o_["years"], torch.arange(5, device=dv).repeat_interleave(n), st.source_year[r]); T = 8760 if not a.smoke else 480; Grid.LOW = True; me = Roll(W); V0 = {}; REC = []; tic = time.time()
    def pick(t, s):
        vt = P.C_SHORT * own(t // 24, (T + 40 - s["prod"]).float()); V0.update(vt=vt) if t % STEP == 0 or not V0 else None; J = me(y, torch.full((len(r),), t, device=dv), d, V0["vt"]); REC.append((t, vt, {q: v.clone() for q, v in s.items()})) if t % STEP == 0 else None
        if t % 1460 == 1459: print(f"   hour {t}, {time.time() - tic:.0f} s", flush=True)
        return W.G.act(d, s, st.cf_wind[r, t], st.cf_pv[r, t], J[..., None], vt).double()
    play(W.G.pl, d, st.cf_wind[r, :T], st.cf_pv[r, :T], start_state(W.G.pl.caps[d]), pick); lowh = st.cf_wind[r, :T] < .1; near = torch.stack([torch.stack([lowh[:, t:t + 13].any(1) & ~lowh[:, t], lowh[:, t]], 1) for t, _, _ in REC]); g = torch.Generator(device=dv).manual_seed(9); X, Y = Roll(W), RollB(W)          # [issues, plants, 2]
    for nm, m in (("12 h before", near[..., 0]), ("wind below .1", near[..., 1]), ("all other hours", ~near.any(2))):
        i = torch.nonzero(m); i = i[torch.randperm(len(i), generator=g, device=dv)[:a.n]]; c = [0, 0, 0, 0, 0, 0.0]
        for q in i.split(24):
            z = [REC[int(v)] for v in q[:, 0]]; p = q[:, 1]; t = torch.tensor([v[0] for v in z], device=dv); vt = torch.stack([v[1][j] for v, j in zip(z, p)]); s = {e: torch.stack([v[2][e][j] for v, j in zip(z, p)]) for e in z[0][2]}; w, sp = st.cf_wind[r[p], t], st.cf_pv[r[p], t]; A = X.renew(y[p], t, d[p], vt, part=12)[0]; B = Y.renew(y[p], t, d[p], vt)[0]; a1, a2 = W.G.act(d[p], s, w, sp, A[..., None], vt), Y.act(d[p], s, w, sp, B, vt); e = (a1 - a2).abs(); ch = e.amax(1) > 5e-3; c = [c[0] + len(q), c[1] + ch.sum().item(), c[2] + (e[:, 1] > 1).sum().item(), c[3] + (e[:, 0] > 5e-3).sum().item(), c[4] + (e[:, 3] > 5e-3).sum().item(), c[5] + (e[:, 2] > 5e-3).sum().item()]
        print(f"{nm}: {m.float().mean() * 100:.0f} % of the issues; of {c[0]} states the battery level in the value changes the action in {100 * c[1] / c[0]:.1f} % (load {100 * c[2] / c[0]:.1f}, electrolyser {100 * c[3] / c[0]:.1f}, warm modules {100 * c[4] / c[0]:.1f}, battery {100 * c[5] / c[0]:.1f})", flush=True)


if __name__ == "__main__": ap = argparse.ArgumentParser(); ap.add_argument("--fold", type=int, default=2); ap.add_argument("--count", action="store_true"); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--n", type=int, default=1200); a = ap.parse_args(); (count if a.count else check)(a)
