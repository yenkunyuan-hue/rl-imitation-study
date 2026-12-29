"""Batch 7, 0d / 0e: foresight sweep (knows the whole year) played in the simulator, scored with the settled cost, next to E.
End value = tonne price x (H_start - H) / gamma. Tonne price per run from the dual max_q L(q) + req q (two price sweeps), then three prices near it are
stored and played; the best settled score of the three counts. All years cut to 8760 h.
usage: python -m rl1.fores --set val|train|held --part i/n [--bat] [--ck E_joint_snap]
--bat (0e): the battery is a 5-level state; 'rule' = surplus in, deficit out (what E does), 'free' = also full / half charge, nothing, half / full discharge."""
import argparse
import time

import torch

from . import params as P
from .grid import Grid, Plants, hour, NM, NA
from .hist import HELD, OUT
from .settle import settle
from .sim import Sim

NE = 5
LOW = 90.0
FULLREC = False        # also the battery and the load, saved as out/DIR/hours_*.pt by rl1/fuse.py and rl1/cfit.py
REC = None             # diagnosis: a list collects tank, load, unserved, cold starts of every hour


def start_value(G, V, H0, m0, A0, pl, d):
    """V [B,grid,q] -> value of the real start state [B,q]"""
    c = pl.caps[d].float(); i, fh = G.idx(H0.float()[:, None], c[:, 4:5]); x = m0.float().contiguous()
    mi = (torch.searchsorted(G.m, x, right=True) - 1).clamp(0, NM - 2)[:, None]; f2 = ((x[:, None] - G.m[mi]) / (G.m[mi + 1] - G.m[mi]))[..., None].clamp(0, 1); A = A0.float()[:, None]
    return (G.value(V, i, fh, mi, A, c[:, 2:3]) * (1 - f2) + G.value(V, i, fh, mi + 1, A, c[:, 2:3]) * f2)[:, 0].double()


def endv(G, pl, d, H0, qb):
    H = G.f[None] * pl.caps[d, 4:5].float()
    return (qb[:, None, :] * ((H0.float()[:, None] - H) / P.GAMMA / 1000.0)[:, :, None])[:, :, None, None, :].expand(-1, -1, NM, NA, -1).clone()


@torch.no_grad()
def sweepq(G, pl, d, W, S, H0, qb, keep):
    B, T = W.shape; V = endv(G, pl, d, H0, qb); off = torch.zeros(B, qb.shape[1], device=G.dev, dtype=torch.float64); out = torch.empty((T,) + V.shape, device=G.dev) if keep else None
    for t in range(T - 1, -1, -1):
        if keep: out[t] = V
        V = G.backup(d, W[:, t], S[:, t], V, qb); r = V[:, 0, 0, 0].clone(); off += r.double(); V = V - r[:, None, None, None]
    return out, V, off


@torch.no_grad()
def play(pl, d, W, S, s, pick):
    """pick(t, s) -> joint actions; -> dict of annual sums"""
    B, T = W.shape; sim = Sim(pl.caps[d], hard=True); H0 = s["H"].clone(); acc = {k: torch.zeros(B, device=W.device, dtype=torch.float64) for k in ("c_run", "c_uns", "c_cold", "m_MeOH", "n_up", "P_uns")}
    for t in range(T):
        s, i = sim.step(s, pick(t, s), W[:, t].double(), S[:, t].double())
        for k in acc: acc[k] += i[k]
        if REC is not None: REC.append(torch.stack([s["H"], i["m_MeOH"], i["P_uns"], i["n_up"]] + ([s["E"], s["m"], s["n_on"] + s["n_sb"]] if FULLREC else [])).float().cpu())
    made = acc["m_MeOH"] / 1000; req = float(T); sh = (req - made).clamp(min=0); plain = (acc["c_run"] + acc["c_uns"] + acc["c_cold"] + P.C_SHORT * sh) / req; dH = s["H"] - H0
    return dict(plain=plain, settled=settle(plain, made, req, dH), made=made, short=P.C_SHORT * sh / req, uns=acc["c_uns"] / req, coldc=acc["c_cold"] / req, run=acc["c_run"] / req, cold=acc["n_up"], H0=H0, dH=dH)


@torch.no_grad()
def price(G, pl, d, W, S, s0):
    """tonne price at which the year just reaches its requirement: maximum of the dual"""
    B, T = W.shape; dev = W.device; q = torch.linspace(0, 5000, 11, device=dev)[None].expand(B, -1)
    for it in range(3):
        _, V, off = sweepq(G, pl, d, W, S, s0["H"], q, False); D = start_value(G, V, s0["H"], s0["m"], s0["n_on"] + s0["n_sb"], pl, d) + off + T * q.double(); k = D.argmax(1); best = D.max(1).values
        if it < 2:
            lo, hi = q.gather(1, (k - 1).clamp(min=0)[:, None]), q.gather(1, (k + 1).clamp(max=10)[:, None]); q = lo + (hi - lo) * torch.linspace(0, 1, 11, device=dev)[None]
    return q.gather(1, k[:, None])[:, 0], (q[:, 1] - q[:, 0]), best / T


@torch.no_grad()
def foresight(G, pl, d, W, S, s0):
    B, T = W.shape; q, dq, dual = price(G, pl, d, W, S, s0)
    # stored prices: LOW (below the 97 USD/t an extra tonne costs), the dual price, one step above. As soon as the requirement is certain (made + tank above the start
    # + minimum load to the end), the plant runs with LOW: otherwise it overproduces, because at a price just above 97 it makes all it can.
    qb = torch.stack([q.clamp(max=LOW), q, (q + dq).clamp(max=5000)], 1); Vs, _, _ = sweepq(G, pl, d, W, S, s0["H"], qb, True)
    G1 = Grid(pl, G.nH, prices=(0.0,), joint=True); r2 = lambda x: x.repeat_interleave(2, 0); d2 = r2(d); W2, S2 = r2(W), r2(S); vq = qb[:, 1:].reshape(-1); vl = r2(qb[:, 0]); H0 = r2(s0["H"])
    def f(t, s):
        V = Vs[t]; done = s["prod"] + (s["H"] - H0) / P.GAMMA / 1000.0 + (P.M_MIN / 1000.0) * (T - t) >= T; Vq = V[..., 1:].movedim(-1, 1).flatten(0, 1); Vl = r2(V[..., 0])
        return G1.act(d2, s, W2[:, t], S2[:, t], torch.where(done.view(-1, 1, 1, 1), Vl, Vq)[..., None], torch.where(done, vl, vq)).double()
    o = play(pl, d2, W2, S2, {k: r2(v) for k, v in s0.items()}, f); k = o["settled"].view(B, 2).argmin(1)
    return {**{x: v.view(B, 2).gather(1, k[:, None])[:, 0] for x, v in o.items()}, "q": q, "dual": dual}


# ---------------- 0e: battery as a state ----------------
class Bat:
    def __init__(self, pl, nH, free):
        self.G, self.pl, self.free = Grid(pl, nH, prices=(0.0,), joint=True), pl, free; self.lev = torch.linspace(P.SOC_MIN, P.SOC_MAX, NE, device=pl.caps.device)
        self.no = 6 if free else 1

    def opts(self, d, E):
        """E [B] MWh -> requests (charge, discharge) [B,no] each and the forced flag"""
        Cb = self.pl.caps[d, 3].float(); Ek = (1 - P.LOSS) * E; bm = P.C_RATE * Cb
        ch = torch.minimum(bm, (P.SOC_MAX * Cb - Ek) / P.ETA_CH).clamp(min=0); di = torch.minimum(bm, P.ETA_DIS * (Ek - P.SOC_MIN * Cb)).clamp(min=0); return Ek, ch, di

    def hours(self, d, w, s, H, m, ncap, E):
        """all battery options: dict with a leading option axis"""
        Ek, ch, di = self.opts(d, E); L = []
        for o in range(self.no):
            if o == 0: h = hour(self.pl, d, w, s, H, m, ncap, bat=(ch, di)); b = h["b"]
            else:
                b0 = (ch, 0.5 * ch, 0 * ch, -0.5 * di, -di)[o - 1]; h = hourb(self.pl, d, w, s, H, m, ncap, b0); b = h["b"]
            E1 = Ek[:, None, None] + P.ETA_CH * b.clamp(min=0) - (-b).clamp(min=0) / P.ETA_DIS; h["E1"] = E1; L.append(h)
        return L

    def ev(self, V, d, E1):
        """V [B,NE,...]; index and weight of the battery level [B,nH,nm]"""
        x = ((E1 / self.pl.caps[d, 3].float().view(-1, 1, 1) - P.SOC_MIN) / (P.SOC_MAX - P.SOC_MIN) * (NE - 1)).clamp(0, NE - 1); j = x.floor().clamp(max=NE - 2).long(); return j, x - j

    def look(self, V, d, h, mi, fm=None):
        """value after the hour of every option [B,nH,nm,J,E]; V [B,NE,nH,NM,NA,1]"""
        G = self.G; B = len(d); c = self.pl.caps[d].float(); v5 = lambda x: x.view(-1, 1, 1, 1, 1); i, fh = G.idx(h["H1"], v5(c[:, 4])); A1 = h["n"] + h["nsb"]; j, fe = self.ev(V, d, h["E1"])
        # battery level folded into the row index: value() takes one row per batch element, so the gather is written out here
        x = (A1 / v5(c[:, 2])).float().clamp(0, 1) * (NA - 1); ja = x.floor().clamp(max=NA - 2).long(); fa = x - ja; F = V.reshape(-1); bi = torch.arange(B, device=V.device).view(-1, 1, 1, 1, 1)
        def at(jj, mm):
            k = (((bi * NE + jj[..., None, None]) * G.nH + i) * NM + mm) * NA + ja; s = NM * NA
            return (F[k] * (1 - fa) + F[k + 1] * fa) * (1 - fh) + (F[k + s] * (1 - fa) + F[k + s + 1] * fa) * fh
        g = lambda mm: at(j, mm) * (1 - fe[..., None, None]) + at(j + 1, mm) * fe[..., None, None]
        return g(mi) if fm is None else g(mi) * (1 - fm) + g(mi + 1) * fm

    @torch.no_grad()
    def backup(self, d, w, s, V, q):
        G = self.G; B = len(d); r = lambda x: x.repeat_interleave(NE, 0); c = self.pl.caps[d].float(); de, we, se = r(d), r(w), r(s); E = (self.lev[None] * c[:, 3:4]).reshape(-1); M = B * NE
        H = G.f[None] * c[:, 4:5]; A = G.fa[None] * c[:, 2:3]; L = self.hours(de, we, se, r(H), G.m[None].expand(M, NM), r(A), E); mi = torch.arange(NM, device=G.dev).view(1, 1, -1, 1, 1)
        Q, bad, n = [], [], []
        for h in L:                                                     # M = B x NE rows; the rows of V are the B paths
            Q.append(self._lookM(V, d, de, h, mi) + h["cost"] - (G.m / 1000).view(1, 1, -1, 1, 1) * r(q).view(-1, 1, 1, 1, 1)); bad.append(h["uns"] > 1e-3); n.append(h["n"])
        Q, bad, n = torch.stack(Q, -1), torch.stack(bad, -1), torch.stack(n, -1); out = torch.empty(M, G.nH, NM, NA, device=G.dev)
        for ia in range(NA):
            e = [0, 1, 2 + ia]; Y = (Q + P.C_COLD * (n - r(A)[:, ia].view(-1, 1, 1, 1, 1, 1)).clamp(min=0))[..., e, :]; ba = bad[..., e, :]
            Qs = torch.where(ba, torch.full_like(Y, 1e12), Y).amin((3, 4, 5)); Qa = Y.amin((3, 4, 5))
            for im in range(NM): out[:, :, im, ia] = torch.minimum(Qs[:, :, G.ok[im]].amin(2), Qa[:, :, G.mlo[im]])
        return out.view(B, NE, G.nH, NM, NA, 1)

    def _lookM(self, V, d, de, h, mi):
        G = self.G; M = len(de); c = self.pl.caps[de].float(); v5 = lambda x: x.view(-1, 1, 1, 1, 1); i, fh = G.idx(h["H1"], v5(c[:, 4])); j, fe = self.ev(V, de, h["E1"])
        x = ((h["n"] + h["nsb"]) / v5(c[:, 2])).float().clamp(0, 1) * (NA - 1); ja = x.floor().clamp(max=NA - 2).long(); fa = x - ja; F = V.reshape(-1); bi = (torch.arange(M, device=V.device) // NE).view(-1, 1, 1, 1, 1); s = NM * NA
        def at(jj):
            k = (((bi * NE + jj[..., None, None]) * G.nH + i) * NM + mi) * NA + ja; return (F[k] * (1 - fa) + F[k + 1] * fa) * (1 - fh) + (F[k + s] * (1 - fa) + F[k + s + 1] * fa) * fh
        return at(j) * (1 - fe[..., None, None]) + at(j + 1) * fe[..., None, None]

    @torch.no_grad()
    def act(self, d, s, w, sp, V, q, nl=21):
        G = self.G; B = len(d); c = self.pl.caps[d].float(); f = lambda x: x.float(); m0 = f(s["m"]); lo = (m0 - P.RAMP).clamp(min=P.M_MIN)[:, None]; hi = (m0 + P.RAMP).clamp(max=P.M_MAX)[:, None]
        m = torch.cat([lo, hi, torch.linspace(P.M_MIN, P.M_MAX, nl, device=G.dev)[None].expand(B, nl)], 1); ok = (m >= lo - 1e-3) & (m <= hi + 1e-3); A = f(s["n_on"] + s["n_sb"])[:, None]
        L = self.hours(d, w, sp, f(s["H"])[:, None], m, A, f(s["E"])); x = m.contiguous(); j = (torch.searchsorted(G.m, x, right=True) - 1).clamp(0, NM - 2); fm = ((x - G.m[j]) / (G.m[j + 1] - G.m[j])).clamp(0, 1).view(B, 1, -1, 1, 1); j = j.view(B, 1, -1, 1, 1)
        fl = torch.zeros_like(ok); fl[:, 0] = True; best = torch.full((B,), 1e30, device=G.dev); a = torch.zeros(B, 4, device=G.dev)
        for h in L:
            Q = h["cost"] + P.C_COLD * (h["n"] - A.view(-1, 1, 1, 1, 1)).clamp(min=0) - q.view(-1, 1, 1, 1, 1) * m.view(B, 1, -1, 1, 1) / 1000 + self.look(V, d, h, j, fm)
            Q = torch.where(~ok.view(B, 1, -1, 1, 1) | ((h["uns"] > 1e-3) & ~fl.view(B, 1, -1, 1, 1)), torch.full_like(Q, 1e30), Q); v, k = Q.reshape(B, -1).min(1)
            p = lambda y: y.expand_as(Q).reshape(B, -1).gather(1, k[:, None])[:, 0]
            x4 = torch.stack([p(h["P"]) / (P.M_PEM * c[:, 2]), p(m.view(B, 1, -1, 1, 1)), p(h["b"][..., None, None]) / (P.C_RATE * c[:, 3]), p(h["nsb"]) / c[:, 2]], -1); u = v < best; best = torch.where(u, v, best); a = torch.where(u[:, None], x4, a)
        return a.double()

    @torch.no_grad()
    def solve(self, d, W, S, s0, q):
        B, T = W.shape; G = self.G; V = endv(G, self.pl, d, s0["H"], q[:, None])[:, None].expand(-1, NE, -1, -1, -1, -1).clone(); Vs = torch.empty((T,) + V.shape, device=G.dev)
        for t in range(T - 1, -1, -1):
            Vs[t] = V; V = self.backup(d, W[:, t], S[:, t], V, q); V = V - V[:, :1, :1, :1, :1]
        return play(self.pl, d, W, S, dict(s0), lambda t, s: self.act(d, s, W[:, t], S[:, t], Vs[t], q))


def hourb(pl, d, cfw, cfp, H, m, ncap, b0):
    """hour() with a given battery power b0 [B] (+ = charge); charging never causes unserved power, it is cut to what is left"""
    c = pl.caps[d].to(H.dtype); v = lambda x: x.view(-1, 1, 1); sup = v(cfw) * v(c[:, 0]) + v(cfp) * v(c[:, 1]); left = sup - P.SP_MEOH * m[:, None, :] - pl.look(pl.tge, pl.gmax, d, (P.GAMMA * m[:, None, :] - H[:, :, None]).clamp(min=0))
    b = torch.where(v(b0) > 0, torch.minimum(v(b0), left.clamp(min=0)), v(b0).expand_as(left)); return hour(pl, d, cfw, cfp, H, m, ncap, bfix=b)


def main():
    from .data import load
    from .store import Store
    from .fair import virtual
    from .eval2 import run
    from .critic import Year, COUT
    from .vnet import VNet, VActor
    ap = argparse.ArgumentParser(); ap.add_argument("--set", default="val"); ap.add_argument("--part", default="0/1"); ap.add_argument("--bat", action="store_true"); ap.add_argument("--ck", default="E_joint_snap"); ap.add_argument("--nH", type=int, default=48); ap.add_argument("--B", type=int, default=48); ap.add_argument("--smoke", type=int, default=0); ap.add_argument("--redo", default="")
    a = ap.parse_args(); dev = "cuda"; pk = load(); real = torch.nonzero(pk["is_real"] & ~pk["is_val"]).flatten().tolist(); sy = pk["source_year"]
    st0 = Store(dev, pk); alld = torch.unique(st0.design); first = torch.stack([torch.nonzero(st0.design == x).flatten()[0] for x in alld]).cpu(); seen = [int(r) for r in first if int(pk["design_id"][r]) not in P.HELD_OUT]
    if a.set == "val": rows = torch.nonzero(pk["is_val"]).flatten(); st = st0
    else:
        wr = [r for r in real if (int(sy[r]) in HELD) == (a.set == "held") and int(sy[r]) not in (2014, 2015)]; dr = seen if a.set == "held" else seen[::3]
        v = virtual(pk, torch.tensor(wr), torch.tensor(dr))[0]; v["n_hours"] = v["n_hours"].clamp(max=8760); st = Store(dev, v); rows = torch.arange(len(st.n))
    i, n = [int(x) for x in a.part.split("/")]; rows = rows[i::n].to(dev)
    if a.smoke: rows = rows[:a.smoke]
    if a.redo:                                                  # only the runs of the first version that reach the requirement
        z = torch.load(OUT / a.redo, weights_only=False); rows = z["rows"][torch.cat([x["q"] for x in z["res"]]) < 4900].to(dev)
    caps = st.caps64[torch.stack([torch.nonzero(st.design == x).flatten()[0] for x in torch.unique(st.design)])]; ds = torch.unique(st.design); dmap = torch.full((int(ds.max()) + 1,), -1, device=dev); dmap[ds] = torch.arange(len(ds), device=dev); pl = Plants(caps); G = Grid(pl, a.nH, joint=True)
    prof = torch.load(P.ROOT / "out" / "eval_annual" / "_profile.pt"); yr = Year.from_state(st, torch.load(COUT / "year_F0_tb72_600.pt", map_location=dev)); ck = torch.load(OUT / f"{a.ck}.pt", map_location=dev); net = VNet(G, ck["model"]["cmu"], ck["model"]["csd"]).to(dev); net.load_state_dict(ck["model"]); net.eval()
    T = 8760 if not a.smoke else 1500; res = []; tag = f"fores{'_bat' if a.bat else ''}_{a.set}_{i}of{n}{'_redo' if a.redo else ''}"
    print(tag, len(rows), "runs, years", sorted(set(st.source_year[rows].tolist())), "E update", ck["u"], flush=True)
    if not a.smoke:
        o = run(st, VActor(st, G, net, yr, dmap), rows, prof["share"].to(dev), prof["rlo"], prof["rhi"]); E = dict(plain=o["cost_usd_t"].double(), settled=settle(o["cost_usd_t"], o["meoh_t"].double(), 8760.0, o["dH"]), made=o["meoh_t"].double(), short=P.C_SHORT * o["short_t"].double() / 8760, uns=o["uns_usd_t"].double(), coldc=o["cold_usd_t"].double(), run=o["run_usd_t"].double(), cold=o["cold"].double(), dH=o["dH"].double())
        print("E:       " + " ".join(f"{k} {E[k].mean():.1f}" for k in E), flush=True)
    for x in rows.split(a.B):
        tic = time.time(); d = dmap[st.design[x]]; W, S = st.cf_wind[x, :T], st.cf_pv[x, :T]; l = lambda k: getattr(st, k)[x, st.n[x] - 1].double(); s0 = dict(E=l("E_bess"), H=l("H_tank"), m=l("m_MeOH"), n_on=l("n_on"), n_sb=l("n_sb"), prod=torch.zeros(len(x), device=dev, dtype=torch.float64))
        if a.bat:
            q, _, _ = price(G, pl, d, W, S, s0); z = {}
            for nm, fr in (("rule", False), ("free", True)): z[nm] = {k: v.cpu() for k, v in Bat(pl, a.nH, fr).solve(d, W, S, s0, q).items()}; torch.cuda.empty_cache()
            z["design"] = st.design[x].cpu(); z["year"] = st.source_year[x].cpu(); z["Cb"] = pl.caps[d, 3].cpu(); z["q"] = q.cpu(); res.append(z); print(f"batch {len(x)}: battery {z['Cb'].tolist()} MWh; settled rule {z['rule']['settled'].mean():.2f} free {z['free']['settled'].mean():.2f}; differences {[round(float(y), 2) for y in z['rule']['settled'] - z['free']['settled']]} | {time.time() - tic:.0f} s", flush=True)
        else:
            z = {k: v.cpu() for k, v in foresight(G, pl, d, W, S, s0).items()}; torch.cuda.empty_cache(); z["design"] = st.design[x].cpu(); z["year"] = st.source_year[x].cpu(); res.append(z)
            print(f"batch {len(x)}: " + " ".join(f"{k} {z[k].double().mean():.1f}" for k in z if k not in ("design", "year")) + f" | peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB | {time.time() - tic:.0f} s", flush=True)
    if a.smoke: return
    torch.save(dict(res=res, E=E if not a.bat else None, rows=rows.cpu()), OUT / f"{tag}.pt")
    if not a.bat:
        F = {k: torch.cat([z[k] for z in res]) for k in res[0]}
        for y in sorted(set(F["year"].tolist())) + [None]:
            m = F["year"] == y if y else torch.ones_like(F["year"], dtype=torch.bool); print(f"{y or 'all'} n {int(m.sum())}: E settled {E['settled'][m].mean():.1f} (plain {E['plain'][m].mean():.1f}) foresight settled {F['settled'][m].mean():.1f} (plain {F['plain'][m].mean():.1f}) gap {(E['settled'] - F['settled'])[m].mean():.1f}: " + " ".join(f"{k} {(E[k] - F[k])[m].mean():+.1f}" for k in ("coldc", "short", "uns", "run", "cold")))


if __name__ == "__main__":
    main()
