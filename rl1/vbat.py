"""Batch 7, G3 (reduced): E with the battery as a state (3 levels) and as part of the action (rule = surplus in / deficit out, hold, full discharge),
48 tank levels, 3 prices, continued from E. Value = E's value + a battery part that starts at 0. Same training as vnet (B paths x L hours, booked backwards).
usage: python -m rl1.vbat --tag G3_batt --init E_joint [--hours 9] [--smoke]"""
import argparse
import copy
import math
import time

import torch
import torch.nn as nn

from . import params as P
from .fores import hourb
from .grid import Grid, Plants, hour, NM, NA
from .hist import HELD, OUT, line
from .qpred import window
from .settle import of
from .store import Store
from .vnet import VNet, diffs, step_ema, SV

NE, OPT = 3, ("rule", "hold", "out")


class GBat:
    def __init__(self, G):
        self.G, self.pl = G, G.pl; self.lev = torch.linspace(P.SOC_MIN, P.SOC_MAX, NE, device=G.dev)

    def hours(self, d, w, s, H, m, ncap, E):
        Cb = self.pl.caps[d, 3].float(); Ek = (1 - P.LOSS) * E; bm = P.C_RATE * Cb; ch = torch.minimum(bm, (P.SOC_MAX * Cb - Ek) / P.ETA_CH).clamp(min=0); di = torch.minimum(bm, P.ETA_DIS * (Ek - P.SOC_MIN * Cb)).clamp(min=0); L = []
        for o in OPT:
            h = hour(self.pl, d, w, s, H, m, ncap, bat=(ch, di)) if o == "rule" else hourb(self.pl, d, w, s, H, m, ncap, 0 * ch if o == "hold" else -di); b = h["b"]
            e = (((Ek[:, None, None] + P.ETA_CH * b.clamp(min=0) - (-b).clamp(min=0) / P.ETA_DIS) / Cb.view(-1, 1, 1) - P.SOC_MIN) / (P.SOC_MAX - P.SOC_MIN) * (NE - 1)).clamp(0, NE - 1); h["j"] = e.floor().clamp(max=NE - 2).long(); h["fe"] = e - h["j"]; L.append(h)
        return L

    def look(self, V, bi, c, h, mi, fm=None):
        """V [B,NE,nH,NM,NA,q], bi: row of V for every row of h -> [rows,nH,nm,J,K,q]"""
        G = self.G; v5 = lambda x: x.view(-1, 1, 1, 1, 1); i, fh = G.idx(h["H1"], v5(c[:, 4])); x = ((h["n"] + h["nsb"]) / v5(c[:, 2])).float().clamp(0, 1) * (NA - 1); ja = x.floor().clamp(max=NA - 2).long(); fa = (x - ja)[..., None]; fh = fh[..., None]; F = V.reshape(-1, V.shape[-1]); s = NM * NA
        def at(jj, mm):
            k = (((v5(bi) * NE + jj[..., None, None]) * G.nH + i) * NM + mm) * NA + ja; return (F[k] * (1 - fa) + F[k + 1] * fa) * (1 - fh) + (F[k + s] * (1 - fa) + F[k + s + 1] * fa) * fh
        fe = h["fe"][..., None, None, None]; g = lambda mm: at(h["j"], mm) * (1 - fe) + at(h["j"] + 1, mm) * fe
        return g(mi) if fm is None else g(mi) * (1 - fm[..., None]) + g(mi + 1) * fm[..., None]

    @torch.no_grad()
    def follow(self, d, w, s, C, J):
        G = self.G; B = len(d); r = lambda x: x.repeat_interleave(NE, 0); c = self.pl.caps[d].float(); cr = r(c); E = (self.lev[None] * c[:, 3:4]).reshape(-1); M = B * NE; A = r(G.fa[None] * c[:, 2:3]); bi = r(torch.arange(B, device=G.dev)); mi = torch.arange(NM, device=G.dev).view(1, 1, -1, 1, 1); nq = G.nq; VV = torch.cat([C, J], -1); X, bad, n = [], [], []
        for h in self.hours(r(d), r(w), r(s), r(G.f[None] * c[:, 4:5]), G.m[None].expand(M, NM), A, E):
            X.append(self.look(VV, bi, cr, h, mi) + h["cost"][..., None] - (G.m / 1000).view(1, 1, -1, 1, 1, 1) * G.q.repeat(2)); bad.append(h["uns"] > 1e-3); n.append(h["n"])
        X, bad, n = torch.stack(X, 4), torch.stack(bad, 4), torch.stack(n, 4); out = torch.empty(M, G.nH, NM, NA, nq, device=G.dev)          # [M,nH,NM,J,opt,K(,2q)]
        for ia in range(NA):
            e = [0, 1, 2 + ia]; Y = (X + P.C_COLD * (n - A[:, ia].view(-1, 1, 1, 1, 1, 1)).clamp(min=0)[..., None])[..., e, :].flatten(3, 5); ba = bad[..., e].flatten(3, 5)[..., None]; Q, R = Y[..., :nq], Y[..., nq:]
            v1, k1 = torch.where(ba, torch.full_like(Q, 1e12), Q).min(3); r1 = R.gather(3, k1[:, :, :, None])[:, :, :, 0]; v2, k2 = Q.min(3); r2 = R.gather(3, k2[:, :, :, None])[:, :, :, 0]
            for im in range(NM):
                x, k = v1[:, :, G.ok[im]].min(2); y = r1[:, :, G.ok[im]].gather(2, k[:, :, None])[:, :, 0]; out[:, :, im, ia] = torch.where(x <= v2[:, :, G.mlo[im]], y, r2[:, :, G.mlo[im]])
        return out.view((B, NE) + G.shape)

    @torch.no_grad()
    def act(self, d, s, w, sp, V, vt, nl=21):
        G = self.G; B = len(d); c = self.pl.caps[d].float(); f = lambda x: x.float(); kq = torch.bucketize(vt.float().contiguous(), G.q[1:-1].contiguous()); wq = ((vt.float() - G.q[kq]) / (G.q[kq + 1] - G.q[kq])).clamp(0, 1).view(-1, 1, 1, 1, 1); Bi = torch.arange(B, device=G.dev); V = (V[Bi, ..., kq] * (1 - wq) + V[Bi, ..., kq + 1] * wq)[..., None]
        m0 = f(s["m"]); lo = (m0 - P.RAMP).clamp(min=P.M_MIN)[:, None]; hi = (m0 + P.RAMP).clamp(max=P.M_MAX)[:, None]; m = torch.cat([lo, hi, torch.linspace(P.M_MIN, P.M_MAX, nl, device=G.dev)[None].expand(B, nl)], 1); ok = (m >= lo - 1e-3) & (m <= hi + 1e-3); A = f(s["n_on"] + s["n_sb"])[:, None]
        x = m.contiguous(); j = (torch.searchsorted(G.m, x, right=True) - 1).clamp(0, NM - 2); fm = ((x - G.m[j]) / (G.m[j + 1] - G.m[j])).clamp(0, 1).view(B, 1, -1, 1, 1); j = j.view(B, 1, -1, 1, 1); fl = torch.zeros_like(ok); fl[:, 0] = True; best = torch.full((B,), 1e31, device=G.dev); a = torch.zeros(B, 4, device=G.dev)
        for h in self.hours(d, w, sp, f(s["H"])[:, None], m, A, f(s["E"])):
            Q = h["cost"] + P.C_COLD * (h["n"] - A.view(-1, 1, 1, 1, 1)).clamp(min=0) - vt.float().view(-1, 1, 1, 1, 1) * m.view(B, 1, -1, 1, 1) / 1000 + self.look(V, Bi, c, h, j, fm)[..., 0]
            Q = torch.where(~ok.view(B, 1, -1, 1, 1) | ((h["uns"] > 1e-3) & ~fl.view(B, 1, -1, 1, 1)), torch.full_like(Q, 1e30), Q); v, k = Q.reshape(B, -1).min(1); p = lambda y: y.expand_as(Q).reshape(B, -1).gather(1, k[:, None])[:, 0]
            x4 = torch.stack([p(h["P"]) / (P.M_PEM * c[:, 2]), p(m.view(B, 1, -1, 1, 1)), p(h["b"][..., None, None]) / (P.C_RATE * c[:, 3]), p(h["nsb"]) / c[:, 2]], -1); u = v < best; best = torch.where(u, v, best); a = torch.where(u[:, None], x4, a)
        return a.double()


class BNet(VNet):
    """E's network + battery part: 32 coefficients x basis(grid, battery level), last layer starts at 0"""
    def __init__(self, G, cmu, csd):
        super().__init__(G, cmu, csd); n = self.xy.shape[0]; e = torch.linspace(0, 1, NE).repeat_interleave(n)[:, None]; self.register_buffer("xe", torch.cat([self.xy.repeat(NE, 1), e, e * e], 1))
        self.coefb = nn.Sequential(nn.LayerNorm(133), nn.Linear(133, 128), nn.GELU(), nn.Linear(128, 32)); self.basisb = nn.Sequential(nn.Linear(13, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 32)); nn.init.zeros_(self.coefb[-1].weight); nn.init.zeros_(self.coefb[-1].bias)

    def forward(self, win, caps):
        x = torch.cat([self.enc(self.inp(win) + self.pos)[:, -1], (caps.float() - self.cmu) / self.csd], 1); V = (SV * (self.coef(x) @ self.basis(self.xy).T) + caps[:, 4:5].float() * self.c0).view((-1, 1) + self.shape)
        return V + 0.1 * SV * (self.coefb(x) @ self.basisb(self.xe).T).view((-1, NE) + self.shape)


class BActor:
    def __init__(self, st, B, net, yr, dmap): self.st, self.B, self.net, self.yr, self.dmap = st, B, net, yr, dmap

    @torch.no_grad()
    def __call__(self, roll, k):
        st, rows = self.st, roll.rows; t = roll.t(k); vt = P.C_SHORT * self.yr.Pshort(st.caps[rows], t, self.yr.req[rows] - (roll.acc["m_MeOH"] / 1000.0).float())
        return self.B.act(self.dmap[st.design[rows]], roll.s, st.cf_wind[rows, t], st.cf_pv[rows, t], self.net(window(st, rows, t), st.caps[rows]), vt)


def loss3(C, Y, G, ch):
    """as in vnet, plus the difference between battery levels (400 USD = 1)"""
    c = ch.repeat_interleave(NE); L = [((x - y) ** 2).mean() for x, y in zip(diffs(C.flatten(0, 1), G.f, c), diffs(Y.flatten(0, 1), G.f, c))]; L.append((((C[:, 1:] - C[:, :-1]) - (Y[:, 1:] - Y[:, :-1])) / 400.0).pow(2).mean()); return L[0] + 0.02 * L[1] + 0.005 * L[2] + 0.1 * L[3], L


def main():
    from .critic import Year, COUT
    from .data import load
    from .eval2 import run
    from .fair import virtual
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--init", default="E_joint"); ap.add_argument("--hours", type=float, default=9.0); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--B", type=int, default=8); ap.add_argument("--L", type=int, default=96); ap.add_argument("--every", type=int, default=250); ap.add_argument("--ema", type=float, default=0.99)
    a = ap.parse_args(); dev = "cuda"; torch.manual_seed(0); pk = load(); st = Store(dev, pk); prof = torch.load(P.ROOT / "out" / "eval_annual" / "_profile.pt"); pr = (prof["share"].to(dev), prof["rlo"], prof["rhi"]); y0 = torch.load(COUT / "year_F0_tb72_600.pt", map_location=dev); va = torch.nonzero(st.is_val).flatten(); seen = torch.unique(st.design[~st.is_val]); alld = torch.unique(st.design)
    caps = st.caps64[torch.stack([torch.nonzero(st.design == x).flatten()[0] for x in alld])]; dmap = torch.full((int(alld.max()) + 1,), -1, device=dev); dmap[alld] = torch.arange(len(alld), device=dev); trd = dmap[seen]; capf = caps.float()
    G = Grid(Plants(caps), 48, prices=(0.0, 2500.0, 5000.0), joint=True); GB = GBat(G); ex = torch.tensor(HELD + (2014, 2015), device=dev); wid = torch.nonzero(~st.w_val & ~(st.source_year[st.w_run][:, None] == ex[None]).any(1)).flatten()
    hw = torch.tensor([next(x for x in torch.nonzero(st.is_real & ~st.is_val).flatten().tolist() if int(st.source_year[x]) == y) for y in HELD]); dr = torch.stack([torch.nonzero(st.design == x).flatten()[0] for x in seen]).cpu(); stH = Store(dev, virtual(pk, hw, dr)[0]); hrows = torch.arange(len(stH.n), device=dev); yH, yV = Year.from_state(stH, y0), Year.from_state(st, y0)
    ck = torch.load(OUT / f"{a.init}.pt", map_location=dev); net = BNet(G, ck["model"]["cmu"], ck["model"]["csd"]).to(dev); mm = net.load_state_dict({k: v for k, v in ck["model"].items() if k not in ("xy", "c0")}, strict=False); print("continued from", a.init, "update", ck["u"], "new parts", len(mm.missing_keys), "unexpected", len(mm.unexpected_keys), flush=True)
    ema = copy.deepcopy(net).requires_grad_(False); old = [p for n, p in net.named_parameters() if n.startswith(("enc", "inp", "pos"))]; new = [p for n, p in net.named_parameters() if not n.startswith(("enc", "inp", "pos"))]; opt = torch.optim.Adam([dict(params=old, lr=1e-4), dict(params=new, lr=1e-3)]); base = [1e-4, 1e-3]; gen = torch.Generator(device=dev).manual_seed(0)

    def test(u, val):
        o = run(stH, BActor(stH, GB, ema, yH, dmap), hrows, *pr); print(f"   after {u}: left-out train years x 25 plants {line(o)}", flush=True)
        if val:
            v = run(st, BActor(st, GB, ema, yV, dmap), va, *pr); torch.save(v, OUT / f"{a.tag}_val_u{u}.pt"); print(f"   after {u}: VAL (reported only) settled {of(v).mean():.1f} {line(v)} || seen {v['cost_usd_t'][~v['unseen']].mean():.1f} unseen {v['cost_usd_t'][v['unseen']].mean():.1f}", flush=True)
        return o["cost_usd_t"].double().mean().item()

    t0, u, acc, every = time.time(), 0, [], 10 if a.smoke else a.every; best = test(0, True); save = lambda n, c: torch.save(dict(model=ema.state_dict(), u=u, held=c), OUT / f"{n}.pt"); save(a.tag, best)
    while True:
        fr = (time.time() - t0) / (a.hours * 3600)
        if fr >= 1 or (a.smoke and u >= 5): break
        for g, b in zip(opt.param_groups, base): g["lr"] = b * min(1.0, (u + 1) / 100) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * fr)))
        B, L = a.B, a.L; r = st.w_run[wid[torch.randint(len(wid), (B,), generator=gen, device=dev)]]; d = trd[torch.randint(len(trd), (B,), generator=gen, device=dev)]; T = ((torch.rand(B, generator=gen, device=dev) * st.n[r]).long()[:, None] + torch.arange(L, device=dev)[None]) % st.n[r][:, None]; rr = r[:, None].expand_as(T); cp = capf[d]; win = window(st, rr.reshape(-1), T.reshape(-1)); C = net(win, cp[:, None].expand(B, L, 5).reshape(-1, 5)).view((B, L, NE) + G.shape)
        with torch.no_grad():
            Cd = C.detach(); Y = torch.empty_like(Cd); J = ema(win.view(B, L, 48, 6)[:, -1], cp); W, S = st.cf_wind[rr, T], st.cf_pv[rr, T]
            for t in range(L - 1, -1, -1): Y[:, t] = J; J = GB.follow(d, W[:, t], S[:, t], Cd[:, t], J); J = J - J[:, :1, :1, :1, :1]
        M = L - 24; loss, X = loss3(C[:, :M].flatten(0, 1), Y[:, :M].flatten(0, 1), G, cp[:, None, 4].expand(B, M).reshape(-1)); opt.zero_grad(set_to_none=True); loss.backward(); gn = nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); u += 1; step_ema(ema, net, a, u); acc.append([x.item() for x in X] + [float(gn)])
        if u % (5 if a.smoke else 50) == 0:
            m = torch.tensor(acc).mean(0); acc = []; e = ((Cd[:, :, 0] - Cd[:, :, -1])[..., -1].mean() / ((P.SOC_MAX - P.SOC_MIN) * cp[:, 3].mean())).item(); print(f"u {u} loss tank {m[0]:.4f} load {m[1]:.4f} warm {m[2]:.4f} battery {m[3]:.4f} |g| {m[4]:.2f} | value of a MWh in the battery at price 5000: {e:.0f} USD | {(time.time() - t0) / u:.2f} s/update | peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        if u % every == 0:
            c = test(u, (u // every) % 4 == 0 or a.smoke); save(a.tag + "_last", c)
            if c < best: best = c; save(a.tag, c)
    ck = torch.load(OUT / f"{a.tag}.pt", map_location=dev); ema.load_state_dict(ck["model"]); v = run(st, BActor(st, GB, ema, yV, dmap), va, *pr); torch.save(v, OUT / f"{a.tag}_val.pt"); print(f"RESULT {a.tag} (update {ck['u']}, left-out years {ck['held']:.1f}) VAL settled {of(v).mean():.1f} {line(v)}")


if __name__ == "__main__":
    main()
