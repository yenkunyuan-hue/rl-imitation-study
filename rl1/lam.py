"""Batch 20, calm module: a small learned correction of E's hydrogen price (USD per kg), built into arm J (design file batch20-calm-module.md, final of 28 Dec 16:00).
   lam = c sigmoid(logit(lam_E / c) + delta(h, u, x, pi, season, sizes)),  V(H, n, u, x) = E(full tank) + integral from H to full of lam dh  (added as a difference to E's table, so delta = 0 gives E back to the last digit)
round 1, weather only: y = median{pi, lam at the lowest load, lam at the highest load} after the next real hour, iterated. Here the iteration is walked along the real path for up to N hours: at every hour the load is chosen with the present lam (it sees only the weather up to then); price of a tonne between the two -> y = pi; at the limit -> next hour; empty -> c; full -> 0; after N hours -> lam. Same fixed point as the one-hour rule, but a long calm is reached in one update. pi of an hour = (price of a tonne - CO2 - unserved power of the extra load) per kg of hydrogen that the extra load costs, its own hydrogen and what the electrolyser loses to its power.
usage: P15=p15w2_b100 python -m rl1.lam cv --fold k | fit --fold k --rho r | look --fold k     -> out/calm/lam_{k}.pt"""
import argparse, math, time
import torch
import torch.nn as nn
from . import params as P
from .calm import O, sizes
from .grid import NA, NM, Plants
from .p15 import HELD15, World
from .qpred import window_of
from .vnet import SV

CC = 82.2          # USD per kg missing with an empty tank at the lowest load, as the simulator books it: 2000 USD/MWh / (22.088 + 4 x 2.5 x .2284 kg/MWh at .25 MW per module) + water
PIMAX = 5.0 / P.GAMMA


class Delta(nn.Module):
    def __init__(self, D=64):
        super().__init__(); self.a = nn.Linear(96 + 4 + 5, D); self.b = nn.Linear(6, D, bias=False); self.m = nn.Linear(D, D); self.o = nn.Linear(D, 1); nn.init.zeros_(self.o.weight); nn.init.zeros_(self.o.bias); self.register_buffer("cm", torch.zeros(5)); self.register_buffer("cs", torch.ones(5))

    def state(self, h, u, pi): h = h.clamp(0, 1); return torch.stack([h * 2 - 1, h.sqrt() * 2 - 1, torch.exp(-h / .08) * 2 - 1, u / 625 - 1, pi / 12.5 - 1, torch.exp(-h / .02) * 2 - 1], -1)

    def far(self, w, s, hod, doy, caps): a, b = hod * math.pi / 12, doy * 2 * math.pi / 365.25; return self.a(torch.cat([w * 2 - 1, s * 4 - 1, torch.stack([a.sin(), a.cos(), b.sin(), b.cos()], 1), (caps.float().log() - self.cm) / self.cs], 1).float())          # what is the same for all tank levels

    def forward(self, far, st): return self.o(nn.functional.gelu(self.m(nn.functional.gelu(far + self.b(st)))))[..., 0]


def mix(lam, de): x = (lam / CC).clamp(1e-3, .999); return CC * torch.sigmoid(torch.logit(x) + de)


class Price:
    """E's own hydrogen price at single states, and the weather of the fold"""
    def __init__(self, W, caps):
        self.W, E, G = W, W.E, W.G6; self.E, self.dv = E, W.dv; self.caps = caps.double(); self.capf = caps.float(); self.pl = Plants(caps); sh = E.shape; B = E.basis(E.xy).view(sh + (-1,)); df = (G.f[1:] - G.f[:-1]).view(-1, 1, 1, 1); self.dB = (-SV * (B[1:] - B[:-1]) / df[..., None]).detach(); c0 = E.c0.view(sh); self.d0 = (-(c0[1:] - c0[:-1]) / df).detach(); self.dBf, self.d0f = self.dB.flatten(0, 3), self.d0.flatten(); self.bits = torch.tensor([[x >> q & 1 for x in range(16)] for q in range(4)], device=self.dv); self.mid = ((G.f[1:] + G.f[:-1]) / 2).contiguous(); self.gm = G.m.contiguous(); st = W.st; r = W.row; self.w, self.s = [torch.cat([q[r, 8760 - 47:8760], q[r, :8760]], 1).float() for q in (st.cf_wind, st.cf_pv)]; self.hod, self.doy = st.hod[r, :8760].float(), st.doy[r, :8760].float(); Z = []
        for y in range(len(r)): Z.append(torch.cat([E.enc(E.inp(window_of(self.w[y].unfold(0, 48, 1)[i], self.s[y].unfold(0, 48, 1)[i], self.hod[y, i], self.doy[y, i])) + E.pos)[:, -1] for i in torch.arange(8760, device=self.dv).split(2048)]))
        self.Z = torch.stack(Z)          # [years, 8760, 128]
        self.look = torch.arange(-47, 1, device=self.dv)

    def past(self, y, t): i = t[:, None] + 47 + self.look; return self.w[y[:, None], i], self.s[y[:, None], i]

    def E1(self, y, t, d): c = self.caps[d].float(); return self.E.coef(torch.cat([self.Z[y, t], (c - self.E.cmu) / self.E.csd], 1))

    def lamE(self, co, d, h, u, a, vt):
        """h tank level 0..1, u load, a share of warm modules, vt USD/t -> USD/kg"""
        def br(x, g): j = (torch.searchsorted(g, x.contiguous(), right=True) - 1).clamp(0, len(g) - 2); return j, ((x - g[j]) / (g[j + 1] - g[j])).clamp(0, 1)
        i, fi = br(h, self.mid); j, fj = br(u, self.gm); k, fk = br(a * (NA - 1), torch.arange(NA, device=self.dv).float()); q, fq = br(vt / 1000, torch.arange(6, device=self.dv).float()); b = self.bits; sh = self.d0.shape; I = (((i[:, None] + b[0]) * sh[1] + j[:, None] + b[1]) * sh[2] + k[:, None] + b[2]) * sh[3] + q[:, None] + b[3]; F = torch.stack([fi, fj, fk, fq])[:, :, None]; wt = torch.where(b[:, None] > 0, F, 1 - F).prod(0); return ((self.dBf[I] * wt[..., None]).sum(1) * co).sum(1) / self.caps[d, 4].float() + (self.d0f[I] * wt).sum(1)

    def hour(self, d, w, s, H, load):
        """tank level after the hour at this load (kg, not clipped), share of modules running"""
        c = self.capf[d]; sup = w * c[:, 0] + s * c[:, 1]; need = P.GAMMA * load; top = P.M_PEM * c[:, 2]; bud = (sup - P.SP_MEOH * load).clamp(min=0); n = lambda p: torch.minimum(c[:, 2], torch.floor(p / P.P_MOD_MIN + 1e-3)); p = torch.minimum(bud, top)
        for _ in range(2): p = torch.minimum((bud - P.SP_COMP * (self.pl.g(p, n(p)) - need).clamp(min=0)).clamp(min=0), top)
        p = torch.where(p < P.P_MOD_MIN, torch.zeros_like(p), p); return H + self.pl.g(p, n(p)) * (p > 0) - need, (n(p) / c[:, 2]).float(), P.C_UNS * (P.SP_MEOH * load - sup).clamp(min=0)


def lam_at(Q, net, y, t, d, h, u, a, vt, co=None, far=None):
    co = Q.E1(y, t, d) if co is None else co; le = Q.lamE(co, d, h, u, a, vt)
    if net is None: return le.clamp(1e-3 * CC, .999 * CC)
    far = net.far(*Q.past(y, t), Q.hod[y, t], Q.doy[y, t], Q.caps[d]) if far is None else far; return mix(le, net(far, net.state(h, u, pi_of(vt))))


def pi_of(vt): return ((vt / 1000 - P.C_CO2) / P.GAMMA).clamp(min=0)


@torch.no_grad()
def label(Q, net, y, t, d, h, u, a, vt, N):
    """-> y (USD/kg), how it ended: 0 load free, 1 empty, 2 full, 3 after N hours"""
    cap = Q.capf[d, 4]; H = h * cap; u = u.float(); pi = pi_of(vt); out = torch.full_like(h, float("nan")); end = torch.full_like(t, 3); ix = torch.arange(len(y), device=Q.dv); S = [y, t, d, H, u, a, vt, pi, cap, ix]
    for j in range(N):
        y, t, d, H, u, a, vt, pi, cap, ix = S; t = (t + 1) % 8760; w, s_ = Q.w[y, t + 47], Q.s[y, t + 47]; lo, hi = (u - P.RAMP).clamp(min=P.M_MIN), (u + P.RAMP).clamp(max=P.M_MAX); Hl, al, cl = Q.hour(d, w, s_, H, lo); Hh, ah, ch = Q.hour(d, w, s_, H, hi); pi = (((vt / 1000 - P.C_CO2) * (hi - lo) - (ch - cl)) / (Hl - Hh).clamp(min=1e-3)).clamp(min=0).float(); co = Q.E1(y, t, d); far = net.far(*Q.past(y, t), Q.hod[y, t], Q.doy[y, t], Q.caps[d]) if net is not None else None
        f = lambda H, u, a: torch.where(H <= 0, torch.full_like(vt, CC), torch.where(H >= cap, torch.zeros_like(vt), lam_at(Q, net, y, t, d, (H / cap).float(), u.float(), a, vt, co, far))); L, U = f(Hl, lo, al), f(Hh, hi, ah); down = L >= pi; up = ~down & (U <= pi); free = ~down & ~up
        H = torch.where(down, Hl, Hh); u = torch.where(down, lo, hi); a = torch.where(down, al, ah); e, z = H <= 0, H >= cap; v = torch.where(down, L, U); v = torch.where(free, pi, v); stop = free | e | z; out[ix] = v; end[ix[stop]] = torch.where(free, 0, torch.where(e, 1, 2))[stop]; k = ~stop
        if not k.any(): break
        S = [q[k] for q in (y, t, d, H, u, a, vt, pi, cap, ix)]
    return out, end


class Draw:
    """start states: half of all hours, half of hours from which 5 % of a tank would run dry (weights back to all hours)"""
    def __init__(self, Q, k, years, g): self.Q, self.g = Q, g; z = torch.load(O / f"lab_{k}.pt"); self.Y = years; e = z["emp"][years.cpu()].to(Q.dv).float(); self.calm = (e >= .05); self.idx = torch.nonzero(self.calm.any(2)); self.p = len(self.idx) / (len(years) * 8760)

    def __call__(self, n):
        g, dv = self.g, self.Q.dv; r = lambda n: torch.rand(n, generator=g, device=dv); m = n // 2; i = self.idx[torch.randint(len(self.idx), (m,), generator=g, device=dv)]; y = torch.cat([i[:, 0], torch.randint(len(self.Y), (n - m,), generator=g, device=dv)]); t = torch.cat([i[:, 1], torch.randint(8760, (n - m,), generator=g, device=dv)]); d = torch.randint(len(self.Q.caps), (n,), generator=g, device=dv); c = self.calm[y, t].any(1); wt = torch.where(c, self.p / (.5 + .5 * self.p), 2.); h = r(n) ** 1.5; u = torch.where(r(n) < .5, torch.full((n,), P.M_MIN, device=dv), P.M_MIN + (P.M_MAX - P.M_MIN) * r(n)); vt = torch.where(r(n) < .3, torch.full((n,), 5000., device=dv), 5000 * r(n)); return self.Y[y], t, d, h, u.float(), r(n), vt, wt


ce = lambda lam, y: nn.functional.binary_cross_entropy((lam / CC).clamp(1e-5, 1 - 1e-5), (y / CC).clamp(0, 1), reduction="none")


def train(Q, k, years, rhos, steps, n=4096, N=24, seed=0, tag="", main=1):
    """one net per ridge strength on the same starts and labels; the labels follow the running mean of net number main"""
    dv = Q.dv; l = Q.caps.float().log(); nets, emas, opts = [], [], []
    for _ in rhos: torch.manual_seed(seed); net = Delta().to(dv); net.cm.copy_(l.mean(0)); net.cs.copy_(l.std(0)); e = Delta().to(dv).requires_grad_(False); e.load_state_dict(net.state_dict()); nets.append(net); emas.append(e); opts.append(torch.optim.Adam(net.parameters(), lr=1e-3, fused=True))
    main = min(main, len(rhos) - 1); D = Draw(Q, k, years, torch.Generator(device=dv).manual_seed(seed)); tic = time.time()
    for s in range(steps):
        *S, wt = D(n); y, end = label(Q, emas[main], *S, N); le = Q.lamE(Q.E1(*S[:3]), S[2], S[3], S[4], S[5], S[6]).detach(); w, q = Q.past(S[0], S[1]); st = nets[0].state(S[3], S[4], pi_of(S[6])); L = []
        for net, e, o, rho in zip(nets, emas, opts, rhos):
            for g in o.param_groups: g["lr"] = 1e-3 * min(1, s / 100) * (.05 + .95 * .5 * (1 + math.cos(math.pi * s / steps)))
            de = net(net.far(w, q, Q.hod[S[0], S[1]], Q.doy[S[0], S[1]], Q.caps[S[2]]), st); lam = mix(le, de); loss = (ce(lam, y) * wt).mean() + rho * (de ** 2 * wt).mean(); o.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); o.step(); L.append(lam.detach())
            with torch.no_grad(): [a.lerp_(b, 1 - min(.99, s / (s + 10))) for a, b in zip(e.parameters(), net.parameters())]
        if s % 250 == 0 or s == steps - 1: q = wt / wt.sum(); print(f"   {tag}: {s} updates | label {(y * q).sum():.2f}, E {(le.clamp(.08, 82.1) * q).sum():.2f}, nets {[round((v * q).sum().item(), 2) for v in L]} USD/kg | ended free / empty / full / open {[round(((end == j) * q).sum().item(), 3) for j in range(4)]} | {time.time() - tic:.0f} s", flush=True)
    return emas


def setup(a): W = World(a.fold, courses=False); W.nets(); caps = sizes(W.G.pl.caps); torch.set_grad_enabled(False); Q = Price(W, caps); torch.set_grad_enabled(True); [p.requires_grad_(False) for p in W.E.parameters()]; use = torch.tensor([i for i, y in enumerate(W.train) if y not in HELD15[a.fold]], device=W.dv); held = torch.tensor([i for i, y in enumerate(W.train) if y in HELD15[a.fold]], device=W.dv); return W, Q, use, held


@torch.no_grad()
def check(Q, k, years, nets, ref, n=30000, N=240):
    """left-out years, labels walked up to N hours with one common policy (ref): cross-entropy of every net minus that of E's own price, by groups"""
    D = Draw(Q, k, years, torch.Generator(device=Q.dv).manual_seed(99)); R = []
    for _ in range(n // 6000):
        *S, wt = D(6000); y, end = label(Q, ref, *S, N); R.append(torch.stack([y, wt, S[3], S[1] * 0. + S[0], pi_of(S[6]), end.float()] + [lam_at(Q, m, *S) for m in [None] + nets]))
    R = torch.cat(R, 1); y, wt, h, yr, pi, end = R[:6]; L = R[6:]; C = torch.stack([ce(v, y) for v in L]); return R, C


def cv(a):
    W, Q, use, held = setup(a); g = torch.randperm(len(use), generator=torch.Generator().manual_seed(1)).to(W.dv) % 3; T = torch.zeros(len(RHO), 3); X = torch.zeros(len(RHO) + 1, 3, 4)
    for b in range(3):
        nets = train(Q, a.fold, use[g != b], RHO, a.steps, tag=f"block {b}"); R, C = check(Q, a.fold, use[g == b], nets, nets[1]); y, wt, h = R[:3]; q = wt / wt.sum(); T[:, b] = ((C[1:] - C[0]) * q).sum(1).cpu() * 1000; print(f"fold {a.fold} block {b}: cross-entropy x 1000 against E's own price ({(C[0] * q).sum() * 1000:.2f}): " + ", ".join(f"rho {r} {v:+.3f}" for r, v in zip(RHO, T[:, b].tolist())), flush=True)
        for n, m in (("tank below 10 %", h < .1), ("10 - 40 %", (h >= .1) & (h < .4)), ("above 40 %", h >= .4)): print(f"      {n}: label {(y * q)[m].sum() / q[m].sum():.2f}, E {(R[6] * q)[m].sum() / q[m].sum():.2f}, nets {[round(((v * q)[m].sum() / q[m].sum()).item(), 2) for v in R[7:]]} USD/kg | cross-entropy against E {[round(((c - C[0]) * q)[m].sum().item() / q[m].sum().item() * 1000, 2) for c in C[1:]]}", flush=True)
    m = T.mean(1); k = int(m.argmin()); r = RHO[k] if m[k] < 0 else None; print(f"fold {a.fold}: mean over blocks {[round(v, 3) for v in m.tolist()]}, errors {[round(v, 3) for v in (T.std(1) / 3 ** .5).tolist()]} -> rho {r}"); torch.save(dict(T=T, rho=r, RHO=RHO), O / f"cv_{a.fold}.pt")
    if r is not None: net = train(Q, a.fold, use, [r], a.steps, tag="all years")[0]; torch.save(dict(net={q: v.cpu() for q, v in net.state_dict().items()}, rho=r, round=1), O / f"lam_{a.fold}.pt"); look_(a, W, Q, held, net)


RHO = (.0003, .001, .004, .016)


@torch.no_grad()
def look_(a, W, Q, held, net):
    """withheld years: label (own policy, up to 240 h) against lam and lam_E; mean of lam - lam_E in ordinary hours (outside the 10 % windows) at the states of E's own play, five plants"""
    import json
    from .common import PL
    R, C = check(Q, a.fold, held, [net], net); y, wt, h = R[:3]; q = wt / wt.sum(); print(f"fold {a.fold} withheld years: cross-entropy x 1000 against E's own price {((C[1] - C[0]) * q).sum() * 1000:+.3f}"); [print(f"   {n}: label {(y * q)[m].sum() / q[m].sum():.2f}, E {(R[6] * q)[m].sum() / q[m].sum():.2f}, lam {(R[7] * q)[m].sum() / q[m].sum():.2f}") for n, m in (("tank below 10 %", h < .1), ("10 - 40 %", (h >= .1) & (h < .4)), ("above 40 %", h >= .4))]
    f = P.ROOT / "out" / "p15w2_b100" / f"hours_held_E_{a.fold}_rlowh.pt"
    if not f.exists(): return print("no hourly play of E yet")
    z = torch.load(f); x = z["x"].to(Q.dv).view(7, 5, len(held), 8760); L = json.load(open(O / f"windows_{a.fold}.json"))
    for i, p in enumerate(PL):
        M = torch.zeros(len(held), 8760, dtype=torch.long, device=Q.dv); [M[z["years"].index(v["year"])].__getitem__(slice(v["a"], v["b"])).clamp_(min=2 if v["need"] >= .25 else 1) for v in L if v["plant"] == p and v["year"] in z["years"]]; o = []
        for pr in (1000., 2500., 5000.):
            D = torch.zeros_like(M, dtype=torch.float)
            for j in range(len(held)): t = torch.arange(8760, device=Q.dv); y_ = held[j].expand(8760); d = torch.full((8760,), p, device=Q.dv); S = (y_, t, d, (x[0, i, j] / Q.caps[p, 4]).float(), x[5, i, j].float(), (x[6, i, j] / Q.caps[p, 2]).float(), torch.full((8760,), pr, device=Q.dv)); D[j] = lam_at(Q, net, *S) - lam_at(Q, None, *S)
            o.append(f"{pr:.0f} USD/t: " + " / ".join(f"{D[M == c].mean():+.2f}" for c in (0, 1, 2)))
        print(f"   plant {p}, lam - lam_E, USD/kg, ordinary hours / windows of 10-25 % / above 25 %: " + "; ".join(o), flush=True)


def look(a): W, Q, use, held = setup(a); net = Delta().to(W.dv); net.load_state_dict(torch.load(O / f"lam_{a.fold}.pt")["net"]); look_(a, W, Q, held, net)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--fold", type=int, required=True); ap.add_argument("--steps", type=int, default=2000); a = ap.parse_args(); dict(cv=cv, look=look)[a.cmd](a)
