"""Arm B of batch 22, the fate of a kilogram: every extra kg in the tank ends saved (less unserved power, worth c), sold (methanol, worth pi) or spilled (0), plus a small rest (starts, water).
labels: twins on REAL weather of training years, all tank levels at once: arm J (17 courses, for the labels issued every 3 hours) chooses the action of every grid state in every hour (the hands do not know the weather to come); unserved power, methanol, cost to come are then booked backwards over the year. Difference between two neighbouring levels = fate of the kg between them, until the twins have merged.
   saved = 2000 dU / (c dH), sold = .19576 dM / dH, spilled = the rest; lam_true = -dV / dH.
usage: P15=p15wh3_b100 python -m rl1.core.fate labels --fold 2 --part 0/2 [--smoke] | fit --fold 2 | play --fold 2     -> out/core/fate_{dir}_{k}_{part}.pt, fatenet_{dir}_{k}.pt, held_J_{k}_rfateB.pt"""
import argparse, math, time
from types import SimpleNamespace
import torch
import torch.nn as nn
from .. import fuse as F, params as P
from ..common import FOLD, PL
from ..fast import hours as hours_, look
from ..grid import NA, NM, Grid, hour
from ..lam import CC, Price, pi_of
from ..p15 import HELD15, PO, World, draw
from .lines import O

NQ = 3          # unserved MWh, methanol t, cost USD (without the price of the tonne)


def step(G, h, uns, U, Z, pr):
    """h: hours_ of one hour, uns: unserved MWh of every action, U [B,grid] chooses, Z [B,grid,NQ] to come after the hour -> Z before the hour; same choice as fuse.least2"""
    b = h["cost"] - (G.m / 1000.0).view(1, 1, -1, 1) * pr.view(-1, 1, 1, 1); X = look(G, U[..., None], h["k"], h["fh"], h["fa"])[..., 0] + b; Y = look(G, Z, h["k"], h["fh"], h["fa"]); Y = Y + torch.stack([uns, (G.m / 1000.0).view(1, 1, -1, 1).expand_as(uns), h["cost"]], -1); J, E = h["J"], h["E"]; ia = torch.arange(NA, device=G.dev); j = torch.arange(J, device=G.dev)[:, None, None] * E; e = (j + torch.stack([ia * 0, ia * 0 + 1, ia + 2])[None]).flatten(0, 1); cold = h["cold"][:, :, :, e, ia[None].expand_as(e)]
    Q = X[:, :, :, e] + cold; Y = Y[:, :, :, e].clone(); Y[..., 2] += cold; get = lambda k: Y.gather(3, k[:, :, :, None, :, None].expand(-1, -1, -1, -1, -1, NQ))[:, :, :, 0]; v2, k2 = Q.min(3); r2 = get(k2); v1, k1 = torch.where(h["bad"][:, :, :, e], torch.full_like(Q, 1e12), Q).min(3); r1 = get(k1)
    w, k = torch.where(G.ok[None, None, :, :, None], v1[:, :, None], torch.full_like(v1[:, :, None], 1e30)).min(3); r = r1[:, :, None].expand(-1, -1, NM, -1, -1, -1).gather(3, k[:, :, :, None, :, None].expand(-1, -1, -1, -1, -1, NQ))[:, :, :, 0]; return torch.where((w <= v2[:, :, G.mlo])[..., None], r, r2[:, :, G.mlo])


def years_of(W, part, n=12):
    """12 training years of the fold, half from 2005 on, withheld ones apart"""
    a = [y for y in W.train if y not in HELD15[W.k]]; new = [y for y in a if y >= 2005]; old = [y for y in a if y < 2005]; g = torch.Generator().manual_seed(40 + W.k); f = lambda v, m: [v[i] for i in torch.randperm(len(v), generator=g)[:m].tolist()]; q = f(new, min(n // 2, len(new))); q = q + f(old, n - len(q)); p, m = part; return sorted(q)[p::m]


def hard_of(W, n, done):
    """the n training years with the deepest hydrogen deficit at lowest load (share of the tank, mean over the five plants), not withheld, not in done"""
    a = [y for y in W.train if y not in HELD15[W.k] and y not in done]; r = W.row[torch.tensor([W.years.index(y) for y in a], device=W.dv)]; w, s = W.st.cf_wind[r, :8760].float(), W.st.cf_pv[r, :8760].float(); D = 0
    for p in PL: c = W.cap[p].float(); x = (made(W.G6.pl, W.G6.pl.caps.float(), torch.full((w.numel(),), p, device=W.dv), w.flatten(), s.flatten(), torch.full((w.numel(),), float(P.M_MIN), device=W.dv)).view(w.shape) / c[4]).float(); q = torch.zeros(len(a), device=W.dv); b = q.clone(); [(q.add_(x[:, t]).clamp_(max=0), b.copy_(torch.minimum(b, q))) for t in range(8760)]; D = D - b / 5
    i = D.argsort(descending=True)[:n].tolist(); print("deepest deficits, share of the tank:", {a[j]: round(D[j].item(), 2) for j in i}, "| median year", round(D.median().item(), 2), flush=True); return sorted(a[j] for j in i)


@torch.no_grad()
def labels(a):
    p, m = [int(v) for v in a.part.split("/")]; W0 = World(a.fold, courses=False); Y = hard_of(W0, a.hard, years_of(W0, (0, 1), a.n)) if a.hard else years_of(W0, (p, m), a.n); print('label years', Y, flush=True); del W0; torch.cuda.empty_cache(); W = World(a.fold, only=Y); W.nets(); G, dv = W.G6, W.dv; assert not set(Y) & (set(FOLD[a.fold]) | set(HELD15[a.fold])); y = torch.tensor([W.years.index(v) for v in Y], device=dv).repeat(5); d = torch.tensor(PL, device=dv).repeat_interleave(len(Y)); B = len(y); me = F.Roll(W, torch.load(F.FAM / f"fuse_{a.fold}.pt")["r"]); r = W.row[y]; gen = torch.Generator(device=dv).manual_seed(60 + p); T = 8760; tic = time.time(); f5 = W.cap[d]; dH = (G.f[1:] - G.f[:-1]).float()[None] * f5[:, 4:5]; R = []; Z = torch.zeros((B, G.nH, NM, NA, NQ), device=dv); vt = tab = None; newp = False; me.kp = 3; N_ = G.pl.caps[d][:, 2].float()
    lo = T - 1 - (60 if a.smoke else T)
    for t in range(T - 1, max(lo, 48), -1):
        if vt is None or t % 336 == 335: vt, newp = draw(W, B, gen, F.pools(W)[0])[3], True          # price of a tonne: another one every 14 days
        tt = torch.full((B,), t, device=dv); 
        if tab is None or t % 3 == 2 or newp: t0 = t - t % 3; tab = me.renew(y, torch.full((B,), t0, device=dv), d, vt, part=30); newp = False          # tables of the issue of the 3-hour block: the labels need the price, not the last dollar
        U = tab[t % 3]; w, s = W.st.cf_wind[r, t].float(), W.st.cf_pv[r, t].float()
        if t % 4 == 1 and t < T - 24 * 14:          # after hour t: Z is what comes
            j = torch.randint(NM, (B,), generator=gen, device=dv); i = torch.randint(NA, (B,), generator=gen, device=dv); q = Z[torch.arange(B, device=dv), :, j, i].double(); q = (q[:, 1:] - q[:, :-1]) / dH[..., None]; uq = U[torch.arange(B, device=dv), :, j, i]; R.append(dict(t=tt.short(), y=y.short(), d=d.char(), m=j.char(), a=i.char(), vt=vt, saved=(-q[..., 0] * P.C_UNS / CC).half(), sold=(q[..., 1] * 1000 * P.GAMMA).half(), lam=(-(q[..., 2] - q[..., 1] * vt[:, None].double())).float(), U=((uq[:, :-1] - uq[:, 1:]) / dH).half()))
        h = hours_(G, d, w, s); c = G.pl.caps[d].float(); hh = hour(G.pl, d, w, s, G.f[None] * c[:, 4:5], G.m[None].expand(B, NM), ncap=G.fa[None] * c[:, 2:3]); un = hh["uns"].expand(h["k"].shape[:3] + (h["J"], h["E"])).flatten(3); Z = step(G, h, un, U, Z, vt); Z = Z - Z[:, :1, :1, :1]
        if t % 730 == 0 or (a.smoke and t % 20 == 0): print(f"hour {t}, {time.time() - tic:.0f} s, {B} plant-years {Y}, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
    if a.smoke: x = Z[:, 1:] - Z[:, :-1]; print("after 60 h, by tank level 1 12 24 36 47: saved", [(-(x[:, i, 0, 2, 0] * P.C_UNS / CC / dH[:, i]).mean()).item() for i in (0, 11, 23, 35, 46)], "sold", [((x[:, i, 0, 2, 1] * 1000 * P.GAMMA / dH[:, i]).mean()).item() for i in (0, 11, 23, 35, 46)]); return
    o = {k: torch.cat([q[k] for q in R]).cpu() for k in R[0]}; o["years"] = [W.years[i] for i in range(len(W.years))]; torch.save(o, O / f"fate_{PO.name}_{a.fold}_{p}.pt"); f = lambda v: [round(v[:, i].float().mean().item(), 3) for i in (0, 5, 11, 23, 35, 46)]; print(f"{len(o['t'])} issues x 47 levels; by level 1 6 12 24 36 47: saved {f(o['saved'])} sold {f(o['sold'])} | price true {f(o['lam'])}, J's own table {f(o['U'])}", flush=True)


def made(pl, capf, d, w, s, load): return Price.hour(SimpleNamespace(pl=pl, capf=capf), d, w, s, 0., load)[0]


HS = (3, 6, 12, 24, 36, 48); NF = 8 + 8 + 8 + 4 + 5 + 1; NS = 10 + 2 * (6 + 2) + 4


def common(pw, ps, fw, fs, hod, doy, c, vt):
    """what is the same for all states: energy of the past and of the course's rest in blocks of 6 h (share of full power), time, sizes, price"""
    m = c[:, 0:1] + c[:, 1:2]; e = lambda w, s: ((w * c[:, 0:1] + s * c[:, 1:2]) / m).view(len(w), 8, 6).mean(2); a, b = hod * math.pi / 12, doy * 2 * math.pi / 365.25
    return torch.cat([e(pw, ps), e(fw, fs), ps.view(len(ps), 8, 6).mean(2), torch.stack([a.sin(), a.cos(), b.sin(), b.cos()], 1), c.log(), pi_of(vt)[:, None]], 1).float()


def walls(pl, capf, d, fw, fs, m):
    """tank change (share of the tank) summed over the course's rest at the lowest and at the highest load that the ramp allows from load m; m [B,M] -> [B,M,48] twice"""
    B, M = m.shape; u = torch.arange(1, 49, device=m.device); r = lambda v: v[:, None].expand(B, M, 48).reshape(-1); dd = d[:, None, None].expand(B, M, 48).reshape(-1); f = lambda q: (made(pl, capf, dd, r(fw), r(fs), q.reshape(-1)).view(B, M, 48) / capf[d, 4][:, None, None]).cumsum(-1).float()
    return f((m[..., None] - P.RAMP * u).clamp(min=P.M_MIN)), f((m[..., None] + P.RAMP * u).clamp(max=P.M_MAX))


def local(h, u, a, pi, le, lo, hi, hw=None):
    """h, u, a, pi, le of any shape S, lo and hi S + [48] -> features S + [NS], masks (spilled impossible, saved impossible): exact on this course until the first wall. hw: h on the smaller shape of lo and hi (they do not depend on the warm modules)"""
    S = h.shape; hw = h if hw is None else hw; ix = torch.tensor([q - 1 for q in HS], device=h.device); big = 99; n = torch.arange(48, device=h.device); first = lambda c: torch.where(c, n, big).amin(-1); hl, hh = hw[..., None] + lo, hw[..., None] + hi; le_, lf, he, hf = first(hl <= 0), first(hl >= 1), first(hh <= 0), first(hh >= 1); cl = lambda v: v.clamp(-1, 2)
    x = torch.cat([torch.stack([h * 2 - 1, h.sqrt() * 2 - 1, torch.exp(-h / .08) * 2 - 1, torch.exp(-h / .02) * 2 - 1, torch.exp((h - 1) / .05) * 2 - 1, u / 625 - 1, a * 2 - 1, pi / 12.5 - 1, torch.logit((le / CC).clamp(1e-3, .999)) / 3, (le - pi) / 20], -1), torch.cat([cl(hl[..., ix]), cl(hl.amin(-1))[..., None], cl(hl.amax(-1))[..., None], cl(hh[..., ix]), cl(hh.amin(-1))[..., None], cl(hh.amax(-1))[..., None], torch.stack([q.clamp(max=48) / 24. - 1 for q in (le_, lf, he, hf)], -1)], -1).expand(S + (2 * (len(HS) + 2) + 4,))], -1); return x, (le_ < lf).expand(S), (hf < he).expand(S)


class FateNet(nn.Module):
    def __init__(self, D=128, p=.1): super().__init__(); self.register_buffer("m", torch.zeros(NF)); self.register_buffer("s", torch.ones(NF)); self.a = nn.Linear(NF, D); self.b = nn.Linear(NS, D); self.f = nn.Sequential(nn.GELU(), nn.Dropout(p), nn.Linear(D, D), nn.GELU(), nn.Dropout(p), nn.Linear(D, D), nn.GELU()); self.o = nn.Linear(D, 4)
    def forward(self, far, x, ns, nv):
        """-> log shares saved, sold, spilled; rest USD/kg"""
        o = self.o(self.f(self.a(((far - self.m) / self.s).clamp(-5, 5)) + self.b(x))); l = o[..., :3] - 8. * torch.stack([nv, torch.zeros_like(nv), ns], -1); return l.log_softmax(-1), o[..., 3]


def price(l, rest, pi): p = l.exp(); return (CC * p[..., 0] + pi * p[..., 1] + rest).clamp(0, CC)


@torch.no_grad()
def table(a, Q, W):
    """all label files of the fold -> tensors on the card, features at the 47 levels"""
    fs = sorted(O.glob(f"fate_{PO.name}_{a.fold}_[0-9].pt")); K_ = ("t", "y", "d", "m", "a", "vt", "saved", "sold", "lam", "U"); o = {k: [] for k in K_}
    for f in fs:
        z = torch.load(f); mp = torch.tensor([W.years.index(v) for v in z["years"]]); z["y"] = mp[z["y"].long()]
        for k in K_: o[k].append(z[k])
    o = {k: torch.cat(v).cuda() for k, v in o.items()}; o = {k: v.long() if k in ("t", "y", "d", "m", "a") else v.float() for k, v in o.items()}; G = W.G6; u, sh = G.m.float()[o["m"]], o["a"].float() / (NA - 1); L = [feat(Q, G, *[o[k][i] for k in ("y", "t", "d")], u[i], sh[i], o["vt"][i]) for i in torch.arange(len(u), device="cuda").split(4096)]; o["far"], o["x"], o["ns"], o["nv"], o["le"] = [torch.cat([l[j] for l in L]) for j in range(5)]; return o, fs


def feat(Q, G, y, t, d, u, sh, vt, lev=None):
    """real weather after hour t as the rest of the course; levels: middles of the 47 cells"""
    i = t[:, None] + 47 + torch.arange(-47, 49, device=t.device); w, s = Q.w[y[:, None], i], Q.s[y[:, None], i]; far = common(w[:, :48], s[:, :48], w[:, 48:], s[:, 48:], Q.hod[y, t], Q.doy[y, t], Q.capf[d], vt); lo, hi = walls(Q.pl, Q.capf, d, w[:, 48:], s[:, 48:], u[:, None]); B, n = len(y), len(Q.mid) if lev is None else lev; h = Q.mid.float()[None].expand(B, -1) if lev is None else Q.mid.float()[torch.randint(len(Q.mid), (B, n), device=t.device)]; e = lambda v: v[:, None].expand(B, n); f = lambda v: e(v).reshape(-1); le = Q.lamE(Q.E1(y, t, d).repeat_interleave(n, 0), f(d), h.reshape(-1), f(u), f(sh), f(vt)).float().view(B, n)
    x, ns, nv = local(h, e(u), e(sh), e(pi_of(vt)), le, lo.expand(B, n, 48), hi.expand(B, n, 48)); return far, x.half(), ns, nv, le


def groups(h, pi, d): return (torch.bucketize(h, torch.tensor([.03, .1, .25, .5, .8], device=h.device)) * 3 + torch.bucketize(pi, torch.tensor([6., 14.], device=h.device))) * 2 + (d >= 9).long()


def fit(a):
    """five nets by year groups; loss = cross-entropy of the three shares + rest^2 + kappa (mean lam - mean lam_E)^2 per group, the last on random states of ALL training years (the label years may be chosen hard)"""
    W = World(a.fold, courses=False); W.nets(); torch.set_grad_enabled(False); Q = Price(W, W.G.pl.caps); G = W.G6; o, fs = table(a, Q, W); torch.set_grad_enabled(True); ys = o["y"].unique(); sv, so = o["saved"].clamp(0, 1), o["sold"].clamp(0, 1); q = (sv + so).clamp(min=1); sv, so = sv / q, so / q; Y = torch.stack([sv, so, 1 - sv - so], -1); pi = pi_of(o["vt"])[:, None]; rest = (o["lam"] - CC * sv - pi * so).clamp(-20, 20); yl = Y @ torch.eye(3, device="cuda")[0] * CC + pi * so + rest; ta = yl.clamp(0, CC); n = min(5, len(ys)); gp = torch.randperm(len(ys), generator=torch.Generator().manual_seed(3)); grp = torch.zeros(len(pi), dtype=torch.long, device="cuda")
    for j, i in enumerate(gp.tolist()): grp[o["y"] == ys[i]] = j % n
    use = torch.tensor([i for i, v in enumerate(W.years) if v in W.train and v not in HELD15[a.fold]], device="cuda"); g = torch.Generator(device="cuda").manual_seed(5); r = lambda m: torch.rand(m, generator=g, device="cuda"); h = Q.mid.float(); wl = ((G.f[1:] - G.f[:-1]).float().sqrt()); wl = wl / wl.mean(); OUT_ = torch.zeros_like(ta); PS = torch.zeros(ta.shape + (3,), device="cuda"); nets = []; tic = time.time()
    with torch.no_grad():          # pool of random states for the mean condition
        m = 60000; py, pt, pd = use[torch.randint(len(use), (m,), generator=g, device="cuda")], torch.randint(48, 8700, (m,), generator=g, device="cuda"), torch.tensor(PL, device="cuda")[torch.randint(5, (m,), generator=g, device="cuda")]; pu, pa, pv = G.m.float()[torch.randint(NM, (m,), generator=g, device="cuda")], r(m), torch.where(r(m) < .3, torch.full((m,), 5000., device="cuda"), 5000 * r(m)); FF = [feat(Q, G, py[i], pt[i], pd[i], pu[i], pa[i], pv[i], 16) for i in torch.arange(m, device="cuda").split(4096)]; Pf, Px, Pn, Pq, Pl = [torch.cat([v[j] for v in FF]) for j in range(5)]; Pg = groups((Px[..., 0].float() + 1) / 2, pi_of(pv)[:, None].expand(-1, 16), pd[:, None].expand(-1, 16)); Pp = pi_of(pv)[:, None]
    def net_(net, i): return net(o["far"][i][:, None], o["x"][i].float(), o["ns"][i], o["nv"][i])
    def ce(l, i): return (-(Y[i] * l).sum(-1) * wl).mean()
    for b in range(n):
        torch.manual_seed(b); tr, te = torch.nonzero(grp != b).flatten(), torch.nonzero(grp == b).flatten(); net = FateNet().cuda(); net.m.copy_(Pf.mean(0)); net.s.copy_(Pf.std(0).clamp(min=1e-3)); op = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=.02); best = (1e9, None, 0); L = []
        for s in range(a.steps + 1):
            if s % 200 == 0:
                net.eval()
                with torch.no_grad(): v = sum(ce(net_(net, i)[0], i).item() * len(i) for i in te.split(4096)) / len(te)
                net.train(); L.append(v)
                if v < best[0]: best = (v, {k: q.clone() for k, q in net.state_dict().items()}, s)
            i = tr[torch.randint(len(tr), (512,), device="cuda")]; j = torch.randint(m, (1024,), device="cuda"); l, e = net_(net, i); l2, e2 = net(Pf[j][:, None], Px[j].float(), Pn[j], Pq[j]); lam = price(l2, e2, Pp[j]); G_ = Pg[j].flatten(); c = torch.zeros(36, device="cuda").index_add(0, G_, torch.ones_like(G_, dtype=torch.float)); df = torch.zeros(36, device="cuda").index_add(0, G_, (lam - Pl[j].clamp(0, CC)).flatten()) / c.clamp(min=1); loss = ce(l, i) + .002 * (((e - rest[i]) ** 2) * wl).mean() + a.kappa * (df ** 2 * (c > 100)).mean(); op.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); op.step()
        net.load_state_dict(best[1]); net.eval(); nets.append({k: q.cpu() for k, q in best[1].items()})
        with torch.no_grad():
            for i in te.split(4096): l, e = net_(net, i); OUT_[i] = price(l, e, pi[i]); PS[i] = l.exp()
            lam = torch.cat([price(*net(Pf[j][:, None], Px[j].float(), Pn[j], Pq[j]), Pp[j]) for j in torch.arange(m, device="cuda").split(4096)])
        print(f"net {b}: cross-entropy on its left-out years {best[0]:.4f} after {best[2]} updates (start {L[0]:.4f}, last {L[-1]:.4f}, the labels' own {(-(Y[te] * Y[te].clamp(min=1e-9).log()).sum(-1) * wl).mean():.4f}); all training years: lam {lam.mean():.2f}, E {Pl.clamp(0, CC).mean():.2f} USD/kg | {time.time() - tic:.0f} s", flush=True)
    torch.save(dict(nets=nets, files=[str(f) for f in fs], kappa=a.kappa), O / f"fatenet_{PO.name}_{a.fold}.pt"); le = o["le"].clamp(0, CC); f = lambda M: f"{ta[M].mean():.2f} | net {OUT_[M].mean():.2f}, E {le[M].mean():.2f} | rms error net {(OUT_ - ta)[M].square().mean().sqrt():.2f}, E {(le - ta)[M].square().mean().sqrt():.2f} | shares true {[round(v, 3) for v in Y[M].mean(0).tolist()]} net {[round(v, 3) for v in PS[M].mean(0).tolist()]}"; hh = h[None].expand_as(ta); need = (o["x"][..., 16].float() < 0)
    U = o["U"].clamp(0, CC); w_ = wl[None].expand_as(ta); mse = lambda v, M: (((v - ta) ** 2 * w_)[M].sum() / w_[M].sum()).item()
    for nm, M in (("all levels", hh >= 0), ("tank below 10 %", hh < .1), ("10-50 %", (hh >= .1) & (hh < .5)), ("above 50 %", hh >= .5)): v0 = (((ta - (ta * w_)[M].sum() / w_[M].sum()) ** 2 * w_)[M].sum() / w_[M].sum()).item(); dn, dt = (OUT_ - le)[M], (ta - le)[M]; print(f"   share of the variance of the true price explained on left-out years, {nm}: E (past only) {1 - mse(le, M) / v0:.3f}, B (sees 48 h of the course) {1 - mse(OUT_, M) / v0:.3f}, J's own table (knows the courses) {1 - mse(U, M) / v0:.3f}, half B half J {1 - mse((U + OUT_) / 2, M) / v0:.3f}", flush=True)
    print(f"{PO.name} fold {a.fold}, {len(pi)} issues, label years {[W.years[i] for i in ys.tolist()]}, all on left-out years, USD/kg: true {f(torch.ones_like(need))}"); [print(f"   tank {lo}-{hi_}: true {f((hh >= lo) & (hh < hi_))}") for lo, hi_ in ((0, .03), (.03, .1), (.1, .25), (.25, .5), (.5, 1))]; print(f"   lowest load runs the tank dry within 48 h: true {f(need)}\n   does not: true {f(~need)}"); e = OUT_ - ta; e0 = le - ta; d2 = torch.stack([((e ** 2 - e0 ** 2) * wl)[o["y"] == v].mean() for v in ys]); print(f"   squared error net minus E by year: {[round(v, 1) for v in d2.tolist()]}", flush=True)


class Fate:
    """used by fuse.Roll as calm(): the closing value of every course = E at the full tank + integral of the price; price of course k = mean over the courses i with J's odds of the price that course i gives"""
    def __init__(self, W):
        self.W = W; self.nets = []; f = W.G6.f.float(); self.df, self.mid = f[1:] - f[:-1], (f[1:] + f[:-1]) / 2; self.capf = W.cap.float(); self.pl = W.G6.pl
        for s in torch.load(O / f"fatenet_{PO.name}_{W.k}.pt", map_location=W.dv)["nets"]: q = FateNet().to(W.dv).eval().requires_grad_(False); q.load_state_dict(s); self.nets.append(q)

    def lam(self, V, w, s, hod, doy, d, vt, fw, fs):
        B = len(V); m, dv = self.W.G6.m.float(), V.device; dH = (self.df[None] * self.capf[d][:, 4:5])[:, :, None, None]; le = (V[:, :-1] - V[:, 1:]) / dH; S = le.shape; far = common(w, s, fw, fs, hod.float(), doy.float(), self.capf[d], vt); lo, hi = walls(self.pl, self.capf, d, fw, fs, m[None].expand(B, -1)); h = self.mid[None, :, None, None].expand(S); u = m[None, None, :, None].expand(S); a = (torch.arange(NA, device=dv).float() / (NA - 1)).expand(S); pi = pi_of(vt)[:, None, None, None].expand(S); x, ns, nv = local(h, u, a, pi, le, lo[:, None, :, None].expand(S[:3] + (1, 48)), hi[:, None, :, None].expand(S[:3] + (1, 48)), h[..., :1]); return le, dH, sum(price(*q(far[:, None, None, None], x, ns, nv), pi) for q in self.nets) / len(self.nets)

    EPRICE = False          # test: E's own price in place of B's, every course for itself = arm J

    def __call__(self, V, w, s, hod, doy, d, vt):
        fw, fs, p = self.me.ctx; B, K = p.shape[:2]; assert fw.shape[-1] == 48; fw, fs = fw.flatten(0, 1).float(), fs.flatten(0, 1).float(); N = 85; R = [self.lam(*[v[i] for v in (V, w, s, hod, doy, d, vt, fw, fs)]) for i in torch.arange(len(V), device=V.device).split(N)]; dH = torch.cat([r[1] for r in R]); lam = torch.cat([r[2] for r in R]); lam = torch.cat([r[0] for r in R]) if self.EPRICE else torch.einsum("bkj,bjhma->bkhma", p, lam.view((B, K) + lam.shape[1:])).flatten(0, 1); I = (lam * dH).flip(1).cumsum(1).flip(1); return V[:, -1:] + torch.cat([I, torch.zeros_like(I[:, :1])], 1).to(V.dtype)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--fold", type=int, default=2); ap.add_argument("--part", default="0/1"); ap.add_argument("--n", type=int, default=8); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--hard", type=int, default=0); ap.add_argument("--steps", type=int, default=4000); ap.add_argument("--kappa", type=float, default=.01); a = ap.parse_args(); dict(labels=labels, fit=fit)[a.cmd](a)
