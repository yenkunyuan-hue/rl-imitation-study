"""Arm A of batch 22, the event game. A stance z (USD per kg hydrogen on top of the closing price) is kept from one event to the next.
node = start hour of a training year, one plant, 5 tank levels. 48 of the 256 lines (rl1/core/lines.py) by layers of severity (largest running hydrogen shortfall at the lowest load), true weights w_i.
leg 1, the hands with z on line i until the first event (at most 24 h). The hands do not know the line: value of an action = sum_j p_ij(h) U_j,h, U_j = minimum along line j closed by E - z H; p = arm J's odds between the lines after h hours, line i itself left out. (Fresh maps cannot be issued on an invented line, so what becomes known on the way is taken from the odds, as arm J does.) U is swept again every BL hours, 24 h ahead at least.
rest: on the line itself in blocks of 24 h closed by E (- mu H from round 2 on), booked to the end of the line, there E.
A(x,z) = sum_i w_i (Q_iz - Q_i0), se from the same 48 differences.
usage: P15=p15wh3_b100 python -m rl1.core.game data --fold 2 --part 0/2 [--smoke]   -> out/core/game_{dir}_{k}_{part}.pt"""
import argparse, time
import torch
from .. import fuse as F, params as P
from ..common import PL
from ..fast import hours as hours_, least1
from ..grid import NA, NM, Grid
from ..p15 import EH, NMIN, PO, World, draw, grid1
from ..qpred import window_of
from ..sim import Sim
from .lines import O
HL = 336          # 14 of the 18 days

ZS = (-2., 0., 2., 5., 10., 20.); TK = (.02, .12, .3, .6, .9); NL = 48; BL = 12; LAY = ((8, 8), (24, 10), (64, 14), (160, 16)); LEV = (.1, .25, .5, 1.); CH = 9


def profile(w, s, c, wt=None):
    """share of the courses whose hydrogen shortfall at the lowest load passes 10 25 50 100 % of the tank within 1 2 3 days; w, s [B,K,72] -> [B,12]"""
    need = ((NMIN - (w * c[:, :1, None] + s * c[:, 1:2, None])) / EH / c[:, 4:5, None]).cumsum(-1); lo = torch.cat([torch.zeros_like(need[..., :1]), need], -1).cummin(-1).values[..., 1:]; m = (need - lo).cummax(-1).values; return torch.cat([((m[..., h - 1:h] > torch.tensor(LEV, device=w.device)).float()).mean(1) if wt is None else ((m[..., h - 1:h] > torch.tensor(LEV, device=w.device)).float() * wt[..., None]).sum(1) for h in (24, 48, 72)], 1)


def feats(W, y, t, d, tank, warm, load, vt, prof):
    """x of the network [B,..]: tank, modules, load, price, calendar, sizes, past 48 h of wind and sun, layers"""
    q = W.row[y]; pw, ps = W.past(y, t); a = W.st.doy[q, t].float() * (2 * torch.pi / 365.25); h = W.st.hod[q, t].float() * (2 * torch.pi / 24); c = W.cap[d]; return torch.cat([torch.stack([tank, tank.clamp(min=0).sqrt(), warm, load / P.M_MAX, vt / 5000, a.sin(), a.cos(), h.sin(), h.cos()], 1), c / W.cap.mean(0), pw, ps * 2, prof], 1).float()


def sunlines(W, y, t, x, gen):
    """sun for lines x [B,n,HL] (power of the wind) starting at t+1: donor days of the fold's training years, one of the 12 nearest"""
    B, n = x.shape[:2]; r = W.row[y]; prev = W.st.cf_pv[r[:, None], (t[:, None] - 23 + torch.arange(24, device=W.dv)) % 8760].float().mean(1)[:, None].expand(-1, n); ny = W.st.source_year[r]; out = []
    for b in range(HL // 24):
        t0 = (t + 1 + 24 * b) % 8760; j = W.nearest(t0, x[:, :, 24 * b:24 * b + 24].mean(2), prev, ny).gather(2, torch.randint(12, (B, n, 1), generator=gen, device=W.dv))[..., 0]; out.append(W.donor(j, t0, W.st.cf_pv)); prev = W.cum[1][j // 31, (t0[:, None] + 24 * (j % 31 - 15)) % 8760 + 24]
    return torch.cat(out, 2)


def layers(sev, gen):
    """sev [B,256] -> index [B,48], weights [48], top layer = the first 8"""
    o = sev.sort(1, descending=True).indices; k, w, a = [], [], 0
    for m, n in LAY: u = torch.rand(len(sev), m, generator=gen, device=sev.device).argsort(1)[:, :n]; k.append(o[:, a:a + m].gather(1, u)); w += [m / 256 / n] * n; a += m
    return torch.cat(k, 1), torch.tensor(w, device=sev.device)


class Game:
    def __init__(self, W, mu=None): self.W, self.G, self.mu = W, W.G6, mu; self.r = torch.load(F.FAM / f"fuse_{W.k}.pt")["r"]

    def E(self, XW, XS, tt, q, dd, pr, u): W = self.W; e = (tt + u) % W.st.n[q]; return W.at(W.E(window_of(XW[:, u:u + 48], XS[:, u:u + 48], W.st.hod[q, e], W.st.doy[q, e]), W.cap[dd]), pr)          # XW starts 47 h before t

    def back(self, XW, XS, dd, pr, V, a, b, book=None, keep=None):
        """hours b .. a+1 backwards (hour u+1 uses column 48+u): V = value that chooses; book = value booked, renewed blocks by the caller. keep: list, value after hour u for u = b-1 .. """
        G = self.G; m = len(dd)
        for hi in range(b, a, -CH):
            lo = max(a, hi - CH); n = hi - lo; h = hours_(G, dd.repeat_interleave(n), XW[:, 48 + lo:48 + hi].flatten(), XS[:, 48 + lo:48 + hi].flatten()); h = {c: v.view((m, n) + v.shape[1:]) if torch.is_tensor(v) else v for c, v in h.items()}
            for j in range(n - 1, -1, -1):
                hj = {c: v[:, j] if torch.is_tensor(v) else v for c, v in h.items()}
                if keep is not None: keep.append((V if book is None else book).clone())
                if book is not None: book = F.least2(G, hj, book, V, pr) if V is not book else least1(G, hj, book, pr)
                if isinstance(V, list): V = [least1(G, hj, v, pr) for v in V]
                else: V = least1(G, hj, V, pr)
        return V, book

    @torch.no_grad()
    def run(self, y, t, d, vt, x256, gen):
        """y, t, d, vt [B]; x256 [B,256,HL] -> rows (features, A [.,z], se, event of z = 0, its hour)"""
        W, G, dv = self.W, self.G, self.W.dv; B = len(y); c = W.cap[d]; s256 = sunlines(W, y, t, x256, gen); need = ((NMIN - (x256 * c[:, :1, None] + s256 * c[:, 1:2, None])) / EH / c[:, 4:5, None]).cumsum(-1); lo = torch.cat([torch.zeros_like(need[..., :1]), need], -1).cummin(-1).values[..., 1:]; sev = (need - lo).amax(-1); k, w = layers(sev, gen); f = lambda v: v.gather(1, k[..., None].expand(-1, -1, HL)); xw, xs = f(x256), f(s256); real = getattr(self, 'real', False)
        if real: rw, rs = W.truth(y, t, HL); xw, xs, w = torch.cat([xw, rw[:, None]], 1), torch.cat([xs, rs[:, None]], 1), torch.cat([w, torch.full((1,), 1e-9, device=dv, dtype=w.dtype)])          # look of 29 Dec: the real continuation as line 49; the hands see the 48 drawn ones only
        prof = profile(x256[..., :72], s256[..., :72], c)
        K = NL + int(real); m = B * K; rp = lambda v: v.repeat_interleave(K, 0); pw, ps = W.past(y, t, 48); j_ = lambda p, v: torch.cat([p[:, None].expand(-1, K, -1), v], 2).flatten(0, 1); XW, XS = j_(pw, xw), j_(ps, xs); dd, pr, q, tt = rp(d), rp(vt.float()), W.row[rp(y)], rp(t); Hg = (G.f.float()[None] * W.cap[dd][:, 4:5])[:, :, None, None]
        # rest: table booked after hours 1..24
        J = self.E(XW, XS, tt, q, dd, pr, HL); tail = []; cen = torch.zeros(m, device=dv, dtype=torch.float64)
        for b in range(HL, 0, -24):
            Cv = self.E(XW, XS, tt, q, dd, pr, b); z = J[:, :1, :1, :1].clone(); cen += z[:, 0, 0, 0].double(); J = J - z          # one constant per line and block, the same for all z of the line
            if b == 24: cen0 = cen.clone(); tail = []
            _, J = self.back(XW, XS, dd, pr, Cv, b - 24, b, book=J, keep=tail if b == 24 else None)
        tail = torch.stack(tail[::-1])          # [24,m,grid]: value after hour 1 .. 24, without the line's constant
        # odds between the lines after h hours, itself left out
        en = F.energy(W, d, xw[..., :24 + BL], xs[..., :24 + BL]); wt = w[None].expand(B, -1); pm = F.odds(en, wt, self.r, "floor").float()[:, :24]; pm = pm * (1 - torch.eye(K, device=dv)); pm = pm / pm.sum(-1, keepdim=True).clamp(min=1e-12)
        nz, nt = len(ZS), len(TK); S_ = 1 if real else K; n = B * S_ * nz * nt; I = torch.arange(n, device=dv); ib = I // (S_ * nz * nt); il = ib * K + K - 1 if real else I // (nz * nt); iz = (I // nt) % nz; it = I % nt; u = lambda: torch.rand((B, nt), generator=gen, device=dv, dtype=torch.float64); cd = W.G.pl.caps[d[ib]]; row = lambda v: v[ib, it]; tank = (torch.tensor(TK, device=dv, dtype=torch.float64)[None] * (.7 + .6 * u())).clamp(0, .98); warm = torch.round(u() * W.G.pl.caps[d][:, 2:3]); load = P.M_MIN + (P.M_MAX - P.M_MIN) * u() ** 1.5; bat = P.SOC_MIN + (P.SOC_MAX - P.SOC_MIN) * u() ** 2
        s = dict(E=row(bat) * cd[:, 3], H=row(tank) * cd[:, 4], m=row(load), n_on=torch.zeros(n, device=dv, dtype=torch.float64), n_sb=row(warm), prod=torch.zeros(n, device=dv, dtype=torch.float64)); sim = Sim(cd, hard=True); cost = torch.zeros(n, device=dv, dtype=torch.float64); live = torch.ones(n, device=dv, dtype=torch.bool); ev = torch.full((n,), 4, device=dv); eh = torch.full((n,), 24, device=dv); top = torch.zeros(K, device=dv); top[:LAY[0][1]] = 1; pt0 = (w * top).sum(); D_, V_ = d[ib], vt[ib]; zr = torch.tensor(ZS, device=dv)
        for h in range(1, 25):
            if (h - 1) % BL == 0:          # hands' tables for hours h .. h + BL - 1, closed 24 h (+ BL - 1) after h - 1
                e = h - 1 + 24 + BL; Ec = self.E(XW, XS, tt, q, dd, pr, e - 1); V = [Ec - z * Hg for z in ZS]; U = []
                for hi in range(e - 1, h - 1, -CH):
                    lo_ = max(h - 1, hi - CH); nn = hi - lo_; hh = hours_(G, dd.repeat_interleave(nn), XW[:, 48 + lo_:48 + hi].flatten(), XS[:, 48 + lo_:48 + hi].flatten()); hh = {a: v.view((m, nn) + v.shape[1:]) if torch.is_tensor(v) else v for a, v in hh.items()}
                    for j in range(nn - 1, -1, -1):
                        if lo_ + j + 1 < h + BL: U.append(torch.stack(V))          # after hour lo_+j+1
                        hj = {a: v[:, j] if torch.is_tensor(v) else v for a, v in hh.items()}; V = [least1(G, hj, v, pr) for v in V]; V = [v - v[:, :1, :1, :1] for v in V]
                U = U[::-1]
            T_ = torch.einsum("bij,zbjhma->bizhma", pm[:, h - 1], U[(h - 1) % BL].view((nz, B, K) + V[0].shape[1:])).flatten(0, 2); a = torch.nonzero(live).flatten(); ww, ss = XW[il, 47 + h], XS[il, 47 + h]; act = torch.zeros(n, 4, device=dv, dtype=torch.float64)
            for i in a.split(1500): act[i] = W.G.act(D_[i], {o: v[i] for o, v in s.items()}, ww[i], ss[i], T_[il[i] * nz + iz[i]][..., None], V_[i]).double()
            m0 = s["m"]; s2, o = sim.step(s, act, ww.double(), ss.double()); cost = torch.where(live, cost + o["c_run"] + o["c_uns"] + o["c_cold"] - V_ * o["m_MeOH"] / 1000, cost); s = {o_: torch.where(live, s2[o_], s[o_]) for o_ in s}; r = s["H"] / cd[:, 4]; lo_m, hi_m = (m0 - P.RAMP).clamp(min=P.M_MIN), (m0 + P.RAMP).clamp(max=P.M_MAX); pt = (pm[:, h - 1] * top).sum(-1).flatten()[il]
            e = torch.full((n,), 9, device=dv); e = torch.where((pt > 2 * pt0) | (pt < pt0 / 2), 3, e); e = torch.where((s["m"] > lo_m + 1) & (s["m"] < hi_m - 1), 2, e); e = torch.where((r > .999) & (o["P_curt"] > .05), 1, e); e = torch.where((r < .003) | (o["P_uns"] > 1e-3), 0, e); e = torch.where((e == 9) & (h == 24), 4, e); done = live & (e < 9)
            if done.any(): i = torch.nonzero(done).flatten(); x = F.x_of({o_: v[i] for o_, v in s.items()}, cd[i]); cost[i] += torch.cat([grid1(W, D_[g], x[g_], tail[h - 1][il[g]]) for g, g_ in zip(i.split(4000), torch.arange(len(i), device=dv).split(4000))]).double(); ev[i], eh[i] = e[i], h; live = live & ~done
            if not live.any(): break
        Q = cost.view(B, S_, nz, nt); dq = Q - Q[:, :, 1:2]
        if real: ff = lambda v: v[:, None].expand(-1, nt).flatten(); return dict(A=dq[:, 0].transpose(1, 2).flatten(0, 1).float().cpu(), tank=tank.flatten().float().cpu(), year=ff(y).cpu(), t=ff(t).cpu(), d=ff(d).cpu(), uns=torch.zeros(B * nt))
        A = (dq * w[None, :, None, None]).sum(1); wn = w / 1; nk = torch.tensor(sum([[q_] * q_ for _, q_ in LAY], []), device=dv, dtype=torch.float64); mu_ = torch.zeros_like(dq); a = 0; se = 0
        for M_, n_ in LAY: v = dq[:, a:a + n_]; se = se + (M_ / 256) ** 2 * v.var(1) / n_ * (1 - n_ / M_ if M_ > n_ else 1 / 1); a += n_
        ff = lambda v: v[:, None].expand(-1, nt).flatten(); X = feats(W, ff(y), ff(t), ff(d), tank.flatten(), (warm / W.G.pl.caps[d][:, 2:3]).flatten(), load.flatten(), ff(vt), prof.repeat_interleave(nt, 0)); e0, h0 = ev.view(B, K, nz, nt), eh.view(B, K, nz, nt); wk = w[None, :, None]; pe = torch.stack([((e0[:, :, 1] == j) * wk).sum(1) for j in range(5)], -1); return dict(x=X.cpu(), A=A.transpose(1, 2).flatten(0, 1).float().cpu(), se=se.clamp(min=0).sqrt().transpose(1, 2).flatten(0, 1).float().cpu(), ev=pe.flatten(0, 1).float().cpu(), hour=(h0[:, :, 1] * wk).sum(1).flatten().float().cpu(), hz=(h0 * w[None, :, None, None]).sum(1).transpose(1, 2).flatten(0, 1).float().cpu(), year=ff(y).cpu(), t=ff(t).cpu(), d=ff(d).cpu(), sev=ff((sev > .25).float().mean(1)).cpu())


def data(a):
    global ZS
    if a.zs: ZS = tuple(float(v) for v in a.zs.split(",")); assert ZS[1] == 0
    W = World(a.fold, courses=False); W.nets(); Grid.LOW = True; L = torch.load(O / f"lines_{PO.name[-3:]}_{a.fold}.pt"); p, q = [int(v) for v in a.part.split("/")]; n = len(L["year"]); idx = torch.arange(min(n, a.n))[p::q]; idx = idx[:2 * a.batch] if a.smoke else idx; gen = torch.Generator(device=W.dv).manual_seed(500 + p); at = torch.tensor([W.years.index(int(v)) if int(v) in W.years else -1 for v in L["year"]]); assert (at >= 0).all(); fit, _ = F.pools(W); assert torch.isin(at.to(W.dv), fit).all(); M = Game(W); M.real = a.real; R = []; tic = time.time(); f5 = torch.tensor(PL, device=W.dv)
    for b, i in enumerate(idx.split(a.batch)):
        y, t = at[i].to(W.dv), L["hour"][i].to(W.dv); _, _, _, vt = draw(W, len(i), gen, fit); d = f5[torch.randint(5, (len(i),), generator=gen, device=W.dv)]; R.append(M.run(y, t, d, vt, L["x"][i][..., :HL].to(W.dv).float() / 255, gen))
        if b % 10 == 0 or a.smoke:
            z = {k: torch.cat([r[k] for r in R]) for k in R[0]}; torch.cuda.synchronize(); a.real and print(f"{(b + 1) * a.batch} real starts, {time.time() - tic:.0f} s, mean A {z['A'].mean(0).tolist()}", flush=True); a.real or print(f"{(b + 1) * a.batch} starts, {(time.time() - tic) / (b + 1) / a.batch:.2f} s each, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB | mean A by z {[round(v, 1) for v in z['A'].mean(0).tolist()]}, se {[round(v, 1) for v in z['se'].mean(0).tolist()]} | share where the z is best {[round((z['A'].argmin(1) == j).float().mean().item(), 2) for j in range(len(ZS))]} | first event empty full free surprise 24h {[round(v, 2) for v in z['ev'].mean(0).tolist()]}, after {z['hour'].mean():.1f} h", flush=True)
            if not a.smoke and not a.tag: torch.save(z, O / f"game_{PO.name}_{a.fold}_{p}.tmp")
    z = {k: torch.cat([r[k] for r in R]) for k in R[0]}; torch.save(z, O / f"game_{PO.name}_{a.fold}_{p}{'smoke' if a.smoke else ''}{a.tag}.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--fold", type=int, default=2); ap.add_argument("--part", default="0/1"); ap.add_argument("--batch", type=int, default=12); ap.add_argument("--n", type=int, default=1200); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--real", action="store_true"); ap.add_argument("--zs", default=""); ap.add_argument("--tag", default=""); a = ap.parse_args(); dict(data=data)[a.cmd](a)
