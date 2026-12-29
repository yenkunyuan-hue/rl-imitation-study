"""Batch 14, step 1: the price network. The LP decides the hour, the network says what is left at the end of its window (24 h ahead).
P(past 48 h up to the end of the course, outlook of the hour of issue, plant sizes, day of the year) -> hydrogen price between 11 tank levels (falls with the level by construction), value of warm modules, for 6 tonne prices.
Targets: foresight sweep on training years, real and generated, any plant of training. One target is one future; the squared loss makes the network their MEAN given what is known at the time, never one known future.
Chance that the year ends short: `chance`, a shape with 3 numbers per plant fitted on a method's own runs over the training years.
usage: python -m rl1.prices targets --fold k | train --fold k | export --fold k | chance --fold k --table Ftable_c1E_u3500   (--smoke)
NOT to be trained before step 0 (ceilings, rolling LP) shows 2 USD/t or more."""
import argparse, copy, math, time
import numpy as np, torch, torch.nn as nn
from . import params as P
from .cfile import ENDS, LEV, RK
from .common import ALL, FOLD, PL, Plants_caps, series, train_years
from .grid import Grid, Plants
from .hist import OUT
from .qpred import load_qpred, window, window_of
from .s1 import OO, STEP, pick17
from .store import Store
NP, NQ_, MORE = len(LEV) - 1, 6, 504          # price steps, tonne prices, hours of the next turn of the year behind the year's end


def setup(k):
    st = Store("cuda"); G = Grid(Plants(Plants_caps(st)), 48, joint=True); dv = st.dev; alld = torch.unique(st.design); dmap = torch.full((int(alld.max()) + 1,), -1, device=dv); dmap[alld] = torch.arange(len(alld), device=dv); trd = dmap[torch.unique(st.design[~st.is_val])]; ys = train_years(k); assert not set(ys) & set(FOLD[k]) and not set(ys) & {2014, 2015}
    wid = torch.nonzero(~st.w_val & torch.isin(st.source_year[st.w_run], torch.tensor(ys, device=dv))).flatten(); return st, G, trd, ys, wid


def cut(V):
    """[..,48,6,5,6] -> load 750, 11 levels, warm 0 / .5 / 1, 6 prices"""
    return (0.5 * (V[..., 2, :, :] + V[..., 3, :, :]))[..., LEV, :, :][..., [0, 2, 4], :]


@torch.no_grad()
def targets(a):
    st, G, trd, ys, wid = setup(a.fold); dv = st.dev; g = torch.Generator(device=dv).manual_seed(0); real = st.is_real[st.w_run[wid]]; rw, sw = wid[real], wid[~real]; w = torch.cat([rw.repeat_interleave(len(trd)), sw[torch.randint(len(sw), (a.n - len(rw) * len(trd),), generator=g, device=dv)]]) if not a.smoke else wid[:4]
    d = torch.cat([trd.repeat(len(rw)), trd[torch.randint(len(trd), (len(w) - len(rw) * len(trd),), generator=g, device=dv)]]) if not a.smoke else trd[:4]; T = 8760; fl = G.f[LEV]; keep = torch.arange(0, T, STEP); Y = torch.empty(len(w), len(keep), NP + 2, NQ_, dtype=torch.float16); tic = time.time(); hours = T + MORE if not a.smoke else 96; o = torch.randperm(len(w), generator=torch.Generator().manual_seed(1)).to(dv) if not a.smoke else torch.arange(4, device=dv); w, d = w[o], d[o]
    for b in torch.arange(len(w), device=dv).split(a.B):
        r = st.w_run[w[b]]; V = torch.zeros((len(b),) + G.shape, device=dv); ch = G.pl.caps[d[b], 4].float()
        for t in range(hours - 1, -1, -1):
            h = t % T
            if t < T and h % STEP == 0: x = cut(V); Y[b.cpu(), h // STEP, :NP] = ((x[:, :-1, 1] - x[:, 1:, 1]) / ((fl[1:] - fl[:-1])[None, :, None] * ch[:, None, None])).half().cpu(); m = x[:, 5]; Y[b.cpu(), h // STEP, NP:] = ((m[:, :-1] - m[:, 1:]) / 100).half().cpu()        # USD/kg; warm steps in 100 USD
            V = G.backup(d[b], st.cf_wind[r, h], st.cf_pv[r, h], V); V = V - V[:, :1, :1, :1]
        print(f"   {int(b[-1]) + 1} of {len(w)}, {time.time() - tic:.0f} s, price at tonne 5000 by level {[round(v, 1) for v in Y[b.cpu(), :hours // STEP, :NP, 5].float().mean((0, 1)).tolist()]}, warm {[round(v, 1) for v in Y[b.cpu(), :hours // STEP, NP:, 5].float().mean((0, 1)).tolist()]}, lowest step {Y[b.cpu(), :hours // STEP, :NP].min():.2f}, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        if a.first: return
    torch.save(dict(Y=Y, w=w.cpu(), d=d.cpu(), years=ys), OUT / f"price_targets_{a.fold}{'_smoke' if a.smoke else ''}.pt")


class Price(nn.Module):
    def __init__(self, k, cmu, csd):
        super().__init__(); q = load_qpred("cpu", f"Qc{k}"); self.inp, self.pos, self.enc = q.inp, q.pos, q.enc
        for p in self.parameters(): p.requires_grad_(True)
        self.register_buffer("cmu", cmu.cpu()); self.register_buffer("csd", csd.cpu()); self.out = nn.Sequential(nn.Linear(109, 128), nn.GELU(), nn.Linear(128, 64)); self.head = nn.Sequential(nn.LayerNorm(128 + 5 + 64), nn.Linear(197, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, (NP + 2) * NQ_)); nn.init.zeros_(self.head[-1].bias)

    def forward(self, win, caps, ahead):
        """-> [B, 10 + 2, 6]: price of the 10 steps between the tank levels (never rising with the level), the two warm steps (never negative)"""
        z = nn.functional.softplus(self.head(torch.cat([self.enc(self.inp(win) + self.pos)[:, -1], (caps - self.cmu) / self.csd, self.out(ahead)], 1)).view(-1, NP + 2, NQ_)); return torch.cat([z[:, :NP].flip(1).cumsum(1).flip(1), z[:, NP:]], 1)


def train(a):
    from .n5 import Outlook
    st, G, trd, ys, wid = setup(a.fold); dv = st.dev; o = torch.load(OUT / f"price_targets_{a.fold}{'_smoke' if a.smoke else ''}.pt"); assert o["years"] == ys; w, d = o["w"].to(dv), o["d"].to(dv); Y = o["Y"].to(dv); cap = G.pl.caps.float(); O = Outlook(st, wid, a.fold, ys); at = torch.full((int(wid.max()) + 1,), -1, device=dv); at[wid] = torch.arange(len(wid), device=dv); hr = Y.shape[1] if not a.smoke else 96 // STEP
    sy = st.source_year[st.w_run[w]]; vy = ys[a.fold % len(ys)]; val = sy == vy; fit, ho = torch.nonzero(~val).flatten(), torch.nonzero(val).flatten(); fit = fit if len(fit) else ho; ho = ho if len(ho) else fit; torch.manual_seed(0); net = Price(a.fold, cap[trd].mean(0), cap[trd].std(0).clamp(min=1e-6)).to(dv); ema = copy.deepcopy(net).requires_grad_(False); sd = Y[fit[:200], :hr].float().std((0, 1)).clamp(min=0.05); mu = Y[fit[:200], :hr].float().mean((0, 1)); base_ = [p for n, p in net.named_parameters() if n.startswith(("enc", "inp", "pos"))]; rest = [p for n, p in net.named_parameters() if not n.startswith(("enc", "inp", "pos"))]
    N = 10 if a.smoke else a.steps; opt = torch.optim.AdamW([dict(params=base_, lr=1e-4), dict(params=rest, lr=1e-3)], weight_decay=0.01); sch = torch.optim.lr_scheduler.OneCycleLR(opt, [1e-4, 1e-3], total_steps=N, pct_start=0.05); g = torch.Generator(device=dv).manual_seed(0); tic = time.time()
    def batch(I, n, gen):
        i = I[torch.randint(len(I), (n,), generator=gen, device=dv)]; h3 = torch.randint(hr, (n,), generator=gen, device=dv); h = h3 * STEP; r = st.w_run[w[i]]; p = at[w[i]]; lead = torch.randint(24, 27, (n,), generator=gen, device=dv); t = (h - lead) % 8760      # issued 24-26 h before the end of the course, as when playing: the outlook of that hour (its numbers for the hours after the course are the ones that matter), never the truth; the past up to h is what the course says
        real = O.S.real[p] & (torch.rand(n, generator=gen, device=dv) < 0.8); return window(st, r, h), cap[d[i]], O(p, t, torch.rand(n, generator=gen, device=dv), torch.randint(8760, (n,), generator=gen, device=dv), real), Y[i, h3].float()
    vb = [batch(ho, 4096, torch.Generator(device=dv).manual_seed(9 + j)) for j in range(2 if a.smoke else 12)]
    for s in range(1, N + 1):
        x = batch(fit, a.batch, g); l = (((net(*x[:3]) - x[3]) / sd) ** 2).mean(); opt.zero_grad(set_to_none=True); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        with torch.no_grad():
            for p, q in zip(ema.parameters(), net.parameters()): p.lerp_(q, 1 - min(0.999, s / (s + 10)))
            if s % (5 if a.smoke else 500) == 0:
                e = [(ema(*v[:3]) - v[3]) ** 2 for v in vb]; m = [(v[3] - mu) ** 2 for v in vb]; q = 1 - torch.cat(e).mean(0) / torch.cat(m).mean(0); b = torch.cat([ema(*v[:3]) - v[3] for v in vb]).mean(0); print(f"step {s} loss {l.item():.3f} | year {vy} not trained on: explained, tonne 5000, price by level {[round(v, 2) for v in q[:NP, 5].tolist()]} warm {[round(v, 2) for v in q[NP:, 5].tolist()]} | mean error USD/kg {[round(v, 2) for v in b[:NP, 5].tolist()]} | {time.time() - tic:.0f} s", flush=True)
    torch.save(dict(model=ema.state_dict(), fold=a.fold, years=ys, cmu=net.cmu.cpu(), csd=net.csd.cpu()), OUT / f"price_{a.fold}{'_smoke' if a.smoke else ''}.pt")


@torch.no_grad()
def check(a):
    """price error on the withheld year, real series, all five plants: with the real past 48 h, and with the last 24 h taken from a course (one of the 256 fixed courses, drawn; the withheld year has courses from the fold it is tested in)"""
    from .n5 import Outlook
    st, G, trd, ys, wid = setup(a.fold); dv = st.dev; k = a.fold; ck = torch.load(OUT / f"price_{k}.pt", map_location=dv); net = Price(k, ck["cmu"], ck["csd"]).to(dv).eval(); net.load_state_dict(ck["model"]); vy = ys[k % len(ys)]; kc = next(q for q, v in FOLD.items() if vy in v); C = [x.to(dv).float() / 255 for x in torch.load(OO / f"courses_GMcf_{kc}.pt")[vy]]; O = Outlook(st, wid, k, ys); cap = G.pl.caps.float(); o = torch.load(OUT / f"price_targets_{k}.pt"); w, d = o["w"].to(dv), o["d"].to(dv); m = torch.nonzero((st.source_year[st.w_run[w]] == vy) & st.is_real[st.w_run[w]]).flatten(); g = torch.Generator(device=dv).manual_seed(0); E = {"real": [], "course": []}; at = torch.full((int(wid.max()) + 1,), -1, device=dv); at[wid] = torch.arange(len(wid), device=dv); Y = []
    for i in m.tolist():
        h3 = torch.arange(8, 2920, 3, device=dv); h = h3 * STEP; t = h - 24; n = len(h); r = st.w_run[w[i]].expand(n); p = at[w[i]].expand(n); ah = O(p, t, torch.full((n,), 0.5, device=dv), torch.zeros_like(t), torch.ones(n, dtype=torch.bool, device=dv)); cp = cap[d[i]].expand(n, -1); W, S = [x.clone().float() for x in st.wx(r, h, torch.arange(-47, 1, device=dv))]; q = torch.randint(256, (n,), generator=g, device=dv); Y.append(o["Y"][i][h3.cpu()].float().to(dv))
        E["real"].append(net(window_of(W, S, st.hod[r, h], st.doy[r, h]), cp, ah)); W[:, 24:], S[:, 24:] = C[0][t // STEP, q, :24], C[1][t // STEP, q, :24]; E["course"].append(net(window_of(W, S, st.hod[r, h], st.doy[r, h]), cp, ah))
    Y = torch.cat(Y); print(f"withheld {vy}, {len(m)} real plant-years; root mean squared error USD/kg at tonne 5000 by level, spread of the target {[round(v, 2) for v in Y[:, :NP, 5].std(0).tolist()]}")
    for n_, v in E.items(): v = torch.cat(v) - Y; print(f"   past {n_:6s}: {[round(x, 2) for x in v[:, :NP, 5].pow(2).mean(0).sqrt().tolist()]} mean error {[round(x, 2) for x in v[:, :NP, 5].mean(0).tolist()]}", flush=True)


@torch.no_grad()
def export(a):
    """end values for the fixed courses in the format of rl1/cfile.py (value_reader.py): value_P_GMcf_{year}.npz"""
    from .n5 import Outlook
    st, G, trd, ys, wid = setup(a.fold); dv = st.dev; k = a.fold; ck = torch.load(OUT / f"price_{k}{'_smoke' if a.smoke else ''}.pt", map_location=dv); net = Price(k, ck["cmu"], ck["csd"]).to(dv).eval(); net.load_state_dict(ck["model"]); O = Outlook(st, st.wid[torch.cat([series(st, y) for y in ALL])], k, ys, seed=1); cap = G.pl.caps.float(); pt = torch.tensor(PL, device=dv); c = cap[pt]; fl = G.f[LEV]; need = P.SP_MEOH * P.M_MIN + 0.052 * P.GAMMA * P.M_MIN; L = 24 + STEP - 1; Z = torch.load(OO / f"courses_GMcf_{k}.pt"); T = torch.arange(0, 8760, STEP)[:16 if a.smoke else None]; dl = (fl[1:] - fl[:-1])[None, :, None]; e = torch.tensor(ENDS, device=dv); basis = None
    for y in FOLD[k][:1 if a.smoke else None]:
        r = series(st, y)[:1].repeat(5); n = st.n[r]; ix = lambda p, q: torch.arange(p, q, device=dv)[None] % n[:, None]; out = []
        for i, t in enumerate(T.tolist()):
            w, s = [x[i].to(dv).float()[None].expand(5, -1, -1)[..., :L] / 255 for x in Z[y]]; q, _ = pick17(w * c[:, :1, None] + s * c[:, 1:2, None], need); w, s = [x.gather(1, q[..., None].expand(-1, -1, L)) for x in (w, s)]; W, S = [torch.cat([x[r[:, None], ix(t - 46, t + 1)].float()[:, None].expand(-1, 17, -1), v], 2) for x, v in ((st.cf_wind, w), (st.cf_pv, s))]; wi, si = [torch.stack([x[..., j - 1:j + 47] for j in ENDS], 2).flatten(0, 2) for x in (W, S)]
            hh = [x[r[:, None], (t + e)[None] % n[:, None]][:, None].expand(-1, 17, -1).flatten() for x in (st.hod, st.doy)]; cp = c[:, None, None].expand(-1, 17, 3, 5).flatten(0, 2); tt = torch.full((1,), t, device=dv); p = O.S.pos[st.wid[r[:1]]]; ah = O(p, tt, torch.full((1,), 0.5, device=dv), torch.zeros_like(tt), O.S.real[p]).expand(len(cp), -1)
            z = net(window_of(wi, si, *hh), cp, ah); lev = torch.cat([torch.zeros_like(z[:, :1]), -(z[:, :NP] * dl).cumsum(1)], 1)                           # per kg of tank, relative to empty
            wm = torch.stack([(z[:, NP] + z[:, NP + 1]) * 100, z[:, NP + 1] * 100, torch.zeros_like(z[:, 0])], 1) / cp[:, 4:5, None]; out.append((lev[:, :, None] + wm[:, None]).flatten(1).view(5, 17, 3, -1))                    # [.., 11, 3, 6] per kg of tank
        X = torch.stack(out); D = X.flatten(0, 3); H = c[:, 4]
        if basis is None: m = D.mean(0); M = (D - m)[:: max(1, len(D) // 200000)]; basis = (m, torch.linalg.svd(M.T @ M / len(M))[2][:RK])
        m, C_ = basis; A = (D - m) @ C_.T; er = (m + A @ C_ - D).view(-1, 11, 3, 6); er = ((er[:, 1:] - er[:, :-1]) / dl[..., None]).abs(); sc = A.abs().amax(0) / 32767; f = OO / f"value_P_GMcf_{y}{'_smoke' if a.smoke else ''}.npz"
        # reader: mean + coef * comp + start_per_kg * tank; here everything is per kg of tank, so one file per plant scale: coef are multiplied by the tank
        q = A.view(X.shape[:4] + (RK,)) * H[None, :, None, None, None]; sc = q.abs().amax((0, 1, 2, 3)) / 32767; np.savez_compressed(f, coef=(q / sc).round().short().cpu().numpy(), scale=sc.cpu().numpy(), mean=np.zeros((11, 3, 6), np.float32), comp=C_.view(RK, 11, 3, 6).cpu().numpy(), start_per_kg=m.view(11, 3, 6).cpu().numpy(), tank_kg=H.cpu().numpy(), tank_share=fl.cpu().numpy(), warm_share=np.array([0, .5, 1.]), price=G.q.cpu().numpy(), lead_end=np.array(ENDS), issue_hour=T.numpy(), plants=np.array(PL), checkpoint=np.array(f"price_{k}")); print(f"{f.name}: slope error mean {er.mean():.4f}, 99.9 % {er.flatten()[:: max(1, er.numel() // 10 ** 6)].quantile(0.999):.3f} USD/kg, {f.stat().st_size / 2 ** 20:.1f} MB", flush=True)


def chance(a):
    """chance that the year ends short = Phi((owed - a S(day)) / (b (days left / 365)^c)); S = mean production still to come over all plants, as a share of the year; a, b, c per plant by the smallest squared error against 'the run made less than what is owed'"""
    o = torch.load(OUT / f"{a.table}.pt", map_location="cuda"); F = o["F"].double(); st = Store("cuda"); ys = st.source_year[o["rows"]]; D = F.shape[2]; days = torch.arange(D, device=F.device); left = (365 - days).clamp(min=1) / 365.0; yy = sorted(set(ys.tolist())); g = torch.Generator(device=F.device).manual_seed(0)
    def fit(tr_):
        S = (F[:, tr_].mean(1) / F[:, tr_, :1].mean(1)).mean(0); p = torch.stack([F[:, tr_, 0].mean(1), F[:, tr_, 0].std(1).clamp(min=20), torch.full((len(F),), 0.5, device=F.device, dtype=torch.float64)], 1); s0 = p.detach().clone(); q = torch.zeros_like(p).requires_grad_(True); opt = torch.optim.Adam([q], lr=0.02)
        for _ in range(600):
            d = torch.randint(0, D - 2, (4096,), generator=g, device=F.device); i = tr_[torch.randint(len(tr_), (4096,), generator=g, device=F.device)]; pr, sg = par(q, s0); w = pr[:, 0:1] * S[d][None] + sg[:, None] * left[d][None] ** pr[:, 2:3] * torch.randn(len(F), 4096, generator=g, device=F.device, dtype=torch.float64) * 1.5; w = w.detach(); l = ((cdf(w, d, pr, sg, S) - (F[:, i, d] < w).double()) ** 2).mean(); opt.zero_grad(); l.backward(); opt.step()
        return par(q.detach(), s0) + (S,)
    par = lambda q, s0: (torch.stack([s0[:, 0] * (1 + 0.1 * q[:, 0]), s0[:, 1] * q[:, 1].exp(), s0[:, 2] + 0.5 * q[:, 2]], 1), s0[:, 1] * q[:, 1].exp()); cdf = lambda w, d, pr, sg, S: 0.5 * (1 + torch.erf((w - pr[:, :1] * S[d][None]) / (sg[:, None] * left[d][None] ** pr[:, 2:3]) / math.sqrt(2)))
    e = [[], []]
    for y in yy:                                                                       # left-out source year: shape against the counted table
        tr_, te = torch.nonzero(ys != y).flatten(), torch.nonzero(ys == y).flatten(); pr, sg, S = fit(tr_); d = torch.randint(0, D - 2, (8192,), generator=g, device=F.device); i = te[torch.randint(len(te), (8192,), generator=g, device=F.device)]; w = pr[:, :1] * S[d][None] + sg[:, None] * left[d][None] ** pr[:, 2:3] * torch.randn(len(F), 8192, generator=g, device=F.device, dtype=torch.float64) * 1.5; z = (F[:, i, d] < w).double(); e[0].append(((cdf(w, d, pr, sg, S) - z) ** 2).mean(1)); e[1].append((((F[:, tr_][:, :, d] < w[:, None]).double().mean(1) - z) ** 2).mean(1))
    pr, sg, S = fit(torch.arange(len(ys), device=F.device)); print(f"{a.table}: squared error on the left-out source year, plants {PL}: shape {[round(v, 4) for v in torch.stack(e[0]).mean(0).tolist()]} counted table {[round(v, 4) for v in torch.stack(e[1]).mean(0).tolist()]}"); print("mean t/a, sd t/a, exponent", [[round(v, 2) for v in q] for q in pr.tolist()]); torch.save(dict(par=pr.cpu(), S=S.cpu(), table=a.table), OUT / f"price_chance_{a.fold}.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--fold", type=int, default=1); ap.add_argument("--n", type=int, default=1536); ap.add_argument("--B", type=int, default=64); ap.add_argument("--steps", type=int, default=12000); ap.add_argument("--batch", type=int, default=2048); ap.add_argument("--table", default="Ftable_c1E_u3500"); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--first", action="store_true", help="only time the first batch"); a = ap.parse_args(); dict(targets=targets, train=train, export=export, check=check, chance=chance)[a.cmd](a)
