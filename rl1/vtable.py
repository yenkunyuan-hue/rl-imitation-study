"""DESIGN4 step 0c: value table (no network, past-only information).
Expected cost-to-go by tank fill (21 levels), methanol load (9 levels), hour of the day, two-month season and weather state
(current wind class 5 x 3-h change 3 x 24-h mean wind 3), per plant design and for three tonne prices (1700, 3300, 5000 USD/t).
Fitted by backward sweeps (hour 23 -> 0, repeated) over sample paths of SYNTHETIC TRAIN weather with the cheap one-hour model of the
curve head (battery ignored in the table; the controller itself uses the real battery state and the dispatch layer).
build : python -m rl1.vtable build         -> out/vtable/table.pt
eval  : python -m rl1.vtable eval          -> val, annual settlement, as a controller with the dispatch layer
"""
import sys
import time

import torch

from . import params as P
from .store import Store
from .data import load
from .sim import Sim
from .heads import hour_model, dispatch, VAR_USD_T, NLOAD

VOUT = P.ROOT / "out" / "vtable"
NF, NLV = 21, 9
PRICES = (1700.0, 3300.0, 5000.0)
NPATH, PASSES = 48, 60
CHECK = "--check" in sys.argv


def classes(st, rows, t, edges):
    """weather state of hour t from the past only -> cell index z [B] in 0..44"""
    w3, _ = st.wx(rows, t, torch.tensor([0, -3], device=st.dev))
    w24, _ = st.wx(rows, t, torch.arange(-23, 1, device=st.dev))
    return zcell(w3[:, 0], w3[:, 0] - w3[:, 1], w24.mean(1), edges)


def zcell(now, chg, m24, edges):
    return torch.bucketize(now.contiguous(), edges["now"]) * 9 + torch.bucketize(chg.contiguous(), edges["chg"]) * 3 + torch.bucketize(m24.contiguous(), edges["m24"])


def usable(w, p, caps):
    """mean usable power of hours 1-6 and 7-24 as a share of the electrolyser limit; w, p [..., 24] -> two [...]"""
    lim = P.M_PEM * caps[2]
    u = torch.minimum(w * caps[0] + p * caps[1], lim) / lim
    return u[..., :6].mean(-1), u[..., 6:].mean(-1)


def kind_of():
    for k in ("fc", "true", "pred"):
        if f"--{k}" in sys.argv:
            return k
    return "past"


def table_file(kind):
    return VOUT / ("table.pt" if kind == "past" else f"table_{kind}.pt")


def cmd_build():
    kind = kind_of()
    if kind != "past":
        return cmd_build2(kind)
    dev = "cuda"; pk = load(); st = Store(dev, pk)
    syn = torch.nonzero(~pk["is_real"].to(dev) & ~st.is_val).flatten()
    syn = syn[torch.randperm(len(syn), generator=torch.Generator().manual_seed(0))[:NPATH].to(dev)]
    T = 8760
    w = st.cf_wind[syn, :T].float(); p = st.cf_pv[syn, :T].float()
    month = st.month[syn, :T]; hod = st.hod[syn, :T].long()
    chg = w - torch.roll(w, 3, 1)
    cs = torch.cat([torch.zeros(NPATH, 1, device=dev), torch.cat([w[:, -24:], w], 1).cumsum(1)], 1)
    m24 = (cs[:, 25:] - cs[:, 1:-24]) / 24.0                                              # mean of the 24 h ending now
    qs = lambda x, k: torch.quantile(x.flatten()[::7], torch.linspace(0, 1, k + 1, device=dev)[1:-1])
    edges = dict(now=qs(w, 5), chg=qs(chg, 3), m24=qs(m24, 3))
    z = zcell(w, chg, m24, edges)
    cell = (z * 6 + month // 2) * 24 + hod                                                # [NPATH,T]
    NC = 45 * 6 * 24
    prev = torch.roll(cell, 1, 1)                                                         # cell of the hour before
    designs = torch.unique(st.caps64, dim=0)
    print(f"value table: {NPATH} synthetic train paths x {T} h; {len(designs)} plant designs; cells {NC}, hours per cell median {torch.bincount(cell.flatten(), minlength=NC).float().median().item():.0f}; "
          f"edges wind now {[round(x, 3) for x in edges['now'].tolist()]}, 3-h change {[round(x, 3) for x in edges['chg'].tolist()]}, 24-h mean {[round(x, 3) for x in edges['m24'].tolist()]}", flush=True)
    fills = torch.linspace(0, 1, NF, device=dev, dtype=torch.float64)
    loads = torch.linspace(P.M_MIN, P.M_MAX, NLV, device=dev, dtype=torch.float64)
    ramp = (loads[:, None] - loads[None]).abs() <= P.RAMP + 1e-6                          # [prev, next]
    W = torch.zeros(len(designs), len(PRICES), NC, NF, NLV, device=dev)
    tic = time.time()
    hsel = [torch.nonzero(hod.flatten() == h).flatten() for h in range(24)]
    for di, caps in enumerate(designs):
        # one-hour model for every path hour, fill and load (battery ignored)
        M = NPATH * T
        U = torch.zeros(M, NF, NLV, device=dev); I0 = torch.zeros(M, NF, NLV, dtype=torch.long, device=dev); FR = torch.zeros(M, NF, NLV, device=dev)
        wf, pf = w.flatten().double(), p.flatten().double()
        for j in range(0, M, 20000):
            sl = slice(j, j + 20000); n = len(wf[sl])
            sim = Sim(caps[None].expand(n * NF, -1), hard=True)
            s = dict(H=(fills[None] * caps[4]).expand(n, NF).reshape(-1), E=torch.full((n * NF,), P.SOC_MIN * caps[3].item(), device=dev, dtype=torch.float64))
            s["E"] = s["E"] / (1 - P.LOSS)
            uns, H1 = hour_model(sim, s, loads[None].expand(n * NF, NLV), wf[sl][:, None].expand(n, NF).reshape(-1), pf[sl][:, None].expand(n, NF).reshape(-1))
            x = (H1 / caps[4]).clamp(0, 1) * (NF - 1)
            i0 = x.floor().clamp(max=NF - 2)
            U[sl], I0[sl], FR[sl] = uns.reshape(n, NF, NLV).float(), i0.reshape(n, NF, NLV).long(), (x - i0).reshape(n, NF, NLV).float()
        cf, pv = cell.flatten(), prev.flatten()
        for pi, price in enumerate(PRICES):
            c = P.C_UNS * U - ((price - VAR_USD_T) * loads.float() / 1000.0)[None, None]  # [M,NF,NLV]
            Wd = torch.zeros(NC, NF, NLV, device=dev)
            for it in range(PASSES):
                Wold = Wd.clone()
                for h in range(23, -1, -1):
                    ix = hsel[h]
                    Wc = Wd[cf[ix]]                                                       # [n,NF,NLV] value after the hour by (fill', load)
                    i0, fr = I0[ix], FR[ix]
                    q = c[ix] + torch.gather(Wc, 1, i0) * (1 - fr) + torch.gather(Wc, 1, i0 + 1) * fr     # cost of load l from fill f
                    v = torch.where(ramp[None, None], q[:, :, None, :], torch.full_like(q[:, :, None, :], 1e30)).amin(-1)   # [n,NF,prev load]
                    s_ = torch.zeros(NC, NF, NLV, device=dev).index_add_(0, pv[ix], v)
                    k_ = torch.zeros(NC, device=dev).index_add_(0, pv[ix], torch.ones(len(ix), device=dev))
                    has = k_ > 0
                    Wd[has] = s_[has] / k_[has][:, None, None]
                Wd = Wd - Wd.mean()
                if it in (0, 9, 29, PASSES - 2, PASSES - 1) and di == 0:
                    ses = lambda x: x.reshape(45, 6, 24, NF, NLV) - x.reshape(45, 6, 24, NF, NLV).mean((0, 2, 3, 4), keepdim=True)   # season means removed
                    mp = lambda x: (x[:, 1:] - x[:, :-1]) / (-(caps[4].item() / (NF - 1)))                                    # hydrogen price USD/kg
                    print(f"   v={int(price)} pass {it + 1}: mean absolute change of the table {(Wd - Wold).abs().mean().item():.1f} USD, with the season means removed "
                          f"{(ses(Wd) - ses(Wold)).abs().mean().item():.2f} USD, of the hydrogen price {(mp(Wd) - mp(Wold)).abs().mean().item():.4f} USD/kg (mean price {mp(Wd).mean().item():.2f})", flush=True)
            if CHECK and di == 0 and pi == len(PRICES) - 1:
                return
            W[di, pi] = Wd
        if di in (0, 1, 5, 15, len(designs) - 1):
            pr = (W[di, :, :, 1:, 4] - W[di, :, :, :-1, 4]).mean(1) / (-(caps[4].item() / (NF - 1)))    # USD/kg by fill segment, load 750
            print(f"   design {di}: {time.time() - tic:.0f} s; mean hydrogen price by fill 0-5 / 20-25 / 45-50 / 70-75 / 95-100 %: "
                  + " | ".join(f"v={int(v)}: " + " ".join(f"{pr[k, f].item():.1f}" for f in (0, 4, 9, 14, 19)) for k, v in enumerate(PRICES)), flush=True)
        del U, I0, FR
    VOUT.mkdir(parents=True, exist_ok=True)
    torch.save(dict(W=W.cpu(), designs=designs.cpu(), edges={k: v.cpu() for k, v in edges.items()}, prices=PRICES), VOUT / "table.pt")
    print("saved", VOUT / "table.pt", f"{time.time() - tic:.0f} s")


def one_hour(caps, wf, pf, fills, loads, dev):
    """cheap one-hour model for every path hour, fill and load (battery taken as empty) -> unserved [M,NF,NLV], fill index and fraction after the hour"""
    M = len(wf)
    U = torch.zeros(M, NF, NLV, device=dev); I0 = torch.zeros(M, NF, NLV, dtype=torch.uint8, device=dev); FR = torch.zeros(M, NF, NLV, device=dev)
    for j in range(0, M, 20000):
        sl = slice(j, j + 20000); n = len(wf[sl])
        sim = Sim(caps[None].expand(n * NF, -1), hard=True)
        s = dict(H=(fills[None] * caps[4]).expand(n, NF).reshape(-1), E=torch.full((n * NF,), P.SOC_MIN * caps[3].item() / (1 - P.LOSS), device=dev, dtype=torch.float64))
        uns, H1 = hour_model(sim, s, loads[None].expand(n * NF, NLV), wf[sl][:, None].expand(n, NF).reshape(-1), pf[sl][:, None].expand(n, NF).reshape(-1))
        x = (H1 / caps[4]).clamp(0, 1) * (NF - 1)
        i0 = x.floor().clamp(max=NF - 2)
        U[sl], I0[sl], FR[sl] = uns.reshape(n, NF, NLV).float(), i0.reshape(n, NF, NLV).to(torch.uint8), (x - i0).reshape(n, NF, NLV).float()
    return U, I0, FR


def sweep(c, I0, FR, cf, pv, hsel, ramp, NC, dev, passes=PASSES):
    """backward sweeps hour 23 -> 0; -> table [NC,NF,NLV] and the mean absolute change of the hydrogen price index (table difference
    between neighbouring fill levels) in the last pass, USD per fill step"""
    Wd = torch.zeros(NC, NF, NLV, device=dev)
    chg = 0.0
    for it in range(passes):
        Wold = Wd.clone()
        for h in range(23, -1, -1):
            ix = hsel[h]
            Wc = Wd[cf[ix]]
            i0, fr = I0[ix].long(), FR[ix]
            q = c[ix] + torch.gather(Wc, 1, i0) * (1 - fr) + torch.gather(Wc, 1, i0 + 1) * fr
            v = torch.where(ramp[None, None], q[:, :, None, :], torch.full_like(q[:, :, None, :], 1e30)).amin(-1)
            s_ = torch.zeros(NC, NF, NLV, device=dev).index_add_(0, pv[ix], v)
            k_ = torch.zeros(NC, device=dev).index_add_(0, pv[ix], torch.ones(len(ix), device=dev))
            has = k_ > 0
            Wd[has] = s_[has] / k_[has][:, None, None]
        Wd = Wd - Wd.mean()
        if it == passes - 1:
            chg = ((Wd[:, 1:] - Wd[:, :-1]) - (Wold[:, 1:] - Wold[:, :-1])).abs().mean().item()
    return Wd, chg


def cmd_build2(kind):
    """value table with the next 24 h in the weather state: wind now (5 classes) x usable power of hours 1-6 (5) x of hours 7-24 (5),
    classes per plant design. kind = fc: artificial forecasts (error library) on synthetic train weather; true: the true future (bench for T24)."""
    dev = "cuda"; pk = load(); st = Store(dev, pk)
    npath = 96
    syn = torch.nonzero(~pk["is_real"].to(dev) & ~st.is_val).flatten()
    syn = syn[torch.randperm(len(syn), generator=torch.Generator().manual_seed(0))[:npath].to(dev)]
    T = 8760
    w = st.cf_wind[syn, :T].float(); p = st.cf_pv[syn, :T].float()
    month = st.month[syn, :T]; hod = st.hod[syn, :T].long()
    rr = syn[:, None].expand(-1, T).reshape(-1); tt = torch.arange(T, device=dev)[None].expand(npath, -1).reshape(-1)
    FW = torch.zeros(npath * T, 24, device=dev, dtype=torch.float16); FP = torch.zeros_like(FW)
    if kind == "fc":
        from .fcst import Fc
        fc = Fc(st, "art", seed=5); fc.prepare(syn)
    if kind == "pred":
        from .qpred import load_qpred, window
        qp = load_qpred(dev)
    for j in range(0, npath * T, 100000 if kind != "pred" else 8192):
        sl = slice(j, j + (100000 if kind != "pred" else 8192))
        if kind == "pred":          # median of the own prediction module (past 48 h only), 3-hour blocks, flat within a block
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                q = qp(window(st, rr[sl], tt[sl]))[0].float()[..., 1]
            fw, fp = q[:, :, 0].repeat_interleave(3, 1), q[:, :, 1].repeat_interleave(3, 1)
        elif kind == "fc":
            fw, fp, _ = fc.hourly(rr[sl], tt[sl]); fw, fp = fw[:, 1:], fp[:, 1:]
        else:
            fw, fp = st.wx(rr[sl], tt[sl], torch.arange(1, 25, device=dev))
        FW[sl], FP[sl] = fw.half(), fp.half()
    qs = lambda x, k: torch.quantile(x.flatten()[::7].float(), torch.linspace(0, 1, k + 1, device=dev)[1:-1])
    e_now = qs(w, 5)
    NC = 125 * 6 * 24
    designs = torch.unique(st.caps64, dim=0)
    fills = torch.linspace(0, 1, NF, device=dev, dtype=torch.float64)
    loads = torch.linspace(P.M_MIN, P.M_MAX, NLV, device=dev, dtype=torch.float64)
    ramp = (loads[:, None] - loads[None]).abs() <= P.RAMP + 1e-6
    W = torch.zeros(len(designs), len(PRICES), NC, NF, NLV)
    E1, E2 = [], []
    hsel = [torch.nonzero(hod.flatten() == h).flatten() for h in range(24)]
    print(f"value table ({kind}): {npath} synthetic train paths x {T} h; {len(designs)} designs; cells {NC}", flush=True)
    tic = time.time()
    for di, caps in enumerate(designs):
        u1, u2 = usable(FW.float(), FP.float(), caps.float())
        e1, e2 = qs(u1, 5), qs(u2, 5)
        z = (torch.bucketize(w.flatten().contiguous(), e_now) * 5 + torch.bucketize(u1.contiguous(), e1)) * 5 + torch.bucketize(u2.contiguous(), e2)
        cf = (z * 6 + month.flatten() // 2) * 24 + hod.flatten()
        pv = torch.roll(cf.reshape(npath, T), 1, 1).flatten()
        U, I0, FR = one_hour(caps, w.flatten().double(), p.flatten().double(), fills, loads, dev)
        for pi, price in enumerate(PRICES):
            c = P.C_UNS * U - ((price - VAR_USD_T) * loads.float() / 1000.0)[None, None]
            Wd, chg = sweep(c, I0, FR, cf, pv, hsel, ramp, NC, dev)
            W[di, pi] = Wd.cpu()
            if di in (0, 15, len(designs) - 1):
                pr = (Wd[:, 1:, 4] - Wd[:, :-1, 4]).mean(0) / (-(caps[4].item() / (NF - 1)))
                print(f"   design {di}, v={int(price)}: {time.time() - tic:.0f} s; hydrogen price by fill 0-5 / 20-25 / 45-50 / 70-75 / 95-100 %: " + " ".join(f"{pr[f].item():.1f}" for f in (0, 4, 9, 14, 19))
                      + f" USD/kg; change of the price in the last sweep {chg / (caps[4].item() / (NF - 1)):.4f} USD/kg; hours per cell median {torch.bincount(cf, minlength=NC).float().median().item():.0f}", flush=True)
            del c
        E1.append(e1.cpu()); E2.append(e2.cpu())
        del U, I0, FR
    torch.save(dict(W=W, designs=designs.cpu(), e_now=e_now.cpu(), e1=torch.stack(E1), e2=torch.stack(E2), prices=PRICES, kind=kind), table_file(kind))
    print("saved", table_file(kind), f"{time.time() - tic:.0f} s")


class TableCtl:
    """controller: load = argmin over 41 loads of 2000 x unserved - (tonne price - 97) x tonnes + table value after the hour; then the dispatch layer"""

    def __init__(self, st, yr, kind="past", fc=None, fc_real=None):
        d = torch.load(table_file(kind), map_location=st.dev)
        self.st, self.yr, self.W, self.edges, self.kind, self.d, self.fc, self.fc_real = st, yr, d["W"], d.get("edges"), kind, d, fc, fc_real
        if kind == "pred":
            from .qpred import load_qpred
            self.qp = load_qpred(st.dev)
        self.dmap = (st.caps64[:, None] - d["designs"][None]).abs().sum(-1).argmin(1)
        self.prices = torch.tensor(d["prices"], device=st.dev)

    def wish(self, sim, s, rows, t, cfw, cfp, vt):
        st = self.st
        B = len(rows)
        di = self.dmap[rows]
        if self.kind == "past":
            z = classes(st, rows, t, self.edges)
        else:
            if self.kind == "true":
                fw, fp = st.wx(rows, t, torch.arange(1, 25, device=st.dev))
            elif self.kind == "pred":
                from .qpred import window
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    q = self.qp(window(st, rows, t))[0].float()[..., 1]
                fw, fp = q[:, :, 0].repeat_interleave(3, 1), q[:, :, 1].repeat_interleave(3, 1)
            else:
                fc = self.fc_real if (self.fc_real is not None and bool(st.is_val[rows].all())) else self.fc
                fw, fp, _ = fc.hourly(rows, t); fw, fp = fw[:, 1:], fp[:, 1:]
            lim = P.M_PEM * st.caps[rows, 2:3]
            u = torch.minimum(fw.float() * st.caps[rows, 0:1] + fp.float() * st.caps[rows, 1:2], lim) / lim
            c1 = (u[:, :6].mean(1)[:, None] > self.d["e1"][di]).sum(1); c2 = (u[:, 6:].mean(1)[:, None] > self.d["e2"][di]).sum(1)
            z = (torch.bucketize(st.cf_wind[rows, t].float().contiguous(), self.d["e_now"]) * 5 + c1) * 5 + c2
        cell = (z * 6 + st.month[rows, t] // 2) * 24 + st.hod[rows, t].long()
        k = torch.bucketize(vt.float().contiguous(), self.prices[1:-1].contiguous())      # price interval 0 or 1
        a = ((vt.float() - self.prices[k]) / (self.prices[k + 1] - self.prices[k])).clamp(0, 1)
        Wc = self.W[di, k, cell].float() * (1 - a)[:, None, None] + self.W[di, k + 1, cell].float() * a[:, None, None]          # [B,NF,NLV]
        grid = torch.linspace(P.M_MIN, P.M_MAX, NLOAD, device=st.dev, dtype=torch.float64)[None].expand(B, NLOAD)
        m0 = s["m"]
        ok = (grid >= (m0 - P.RAMP).clamp(min=P.M_MIN)[:, None] - 1e-6) & (grid <= (m0 + P.RAMP).clamp(max=P.M_MAX)[:, None] + 1e-6)
        uns, H1 = hour_model(sim, s, grid, cfw, cfp)
        x = (H1 / sim.Ch[:, None]).clamp(0, 1) * (NF - 1); i0 = x.floor().clamp(max=NF - 2).long(); fr = (x - i0).float()
        y = (grid - P.M_MIN) / (P.M_MAX - P.M_MIN) * (NLV - 1); j0 = y.floor().clamp(max=NLV - 2).long(); gr = (y - j0).float()
        g = lambda i, j: Wc.reshape(B, -1).gather(1, i * NLV + j)
        val = (g(i0, j0) * (1 - fr) + g(i0 + 1, j0) * fr) * (1 - gr) + (g(i0, j0 + 1) * (1 - fr) + g(i0 + 1, j0 + 1) * fr) * gr
        cost = P.C_UNS * uns - (vt.double()[:, None] - VAR_USD_T) * grid / 1000.0 + val.double()
        cost = torch.where(ok, cost, torch.full_like(cost, 1e30))
        return grid.gather(1, cost.argmin(1, keepdim=True))[:, 0]

    def __call__(self, roll, k):
        st, rows, s = self.st, roll.rows, roll.s
        t = roll.t(k)
        cfw, cfp = st.cf_wind[rows, t], st.cf_pv[rows, t]
        made = (roll.acc["m_MeOH"] / 1000.0).float()
        vt = P.C_SHORT * self.yr.Pshort(st.caps[rows], t, self.yr.req[rows] - made)
        w = self.wish(roll.sim, s, rows, t, cfw, cfp, vt)
        done = roll.acc["m_MeOH"] / 1000.0 >= st.n[rows].double() * P.D_MEOH / 1000.0
        w = torch.where(done, torch.full_like(w, P.M_MIN), w)
        return dispatch(roll.sim, s, w, cfw, cfp)


def cmd_eval():
    from .b4check import year_table
    from .policy import pools
    from .eval2 import run, AOUT, ann
    from .tables import EOUT
    dev = "cuda"; st = Store(dev); pk = load()
    prof = torch.load(P.ROOT / "out" / "eval_annual" / "_profile.pt"); share, rlo, rhi = prof["share"].to(dev), prof["rlo"], prof["rhi"]
    va = torch.nonzero(st.is_val).flatten()
    tr, _, _ = pools(st)
    kind = kind_of()
    fc = fcr = None
    if kind == "fc":
        from .fcst import Fc
        fc = Fc(st, "art", seed=123); fc.prepare(torch.arange(st.n.shape[0], device=dev)); fcr = None if "--art" in sys.argv else Fc(st, "real")
    ctl = TableCtl(st, year_table(st, tr), kind, fc, fcr)
    print(f"table kind: {kind}" + ("" if kind != "fc" else (" | val runs: artificial forecasts" if fcr is None else " | val runs: archived REAL forecasts; train runs: artificial forecasts")))
    real = torch.nonzero(pk["is_real"].to(dev) & ~st.is_val).flatten()
    lab = torch.load(EOUT / "label.pt", weights_only=False, map_location="cpu"); labc, labs = ann(lab); tshort = torch.tensor(labs > 1.0)
    print("value table as a controller + dispatch layer v2 (year price from the F0 year table); annual settlement")
    print("runs | cost | cost without start costs | shortage t | unserved MWh | of it tank < 1 % / 1-5 % / above | cold | empty h | unserved at 10000 | teacher short / not short")
    for name, rows in (("14 real train run-years", real), ("val, 93 run-years", va)):
        o = run(st, ctl, rows, share, rlo, rhi, 1.0)
        m = lambda k: o[k].double().mean().item(); c = o["cost_usd_t"].double()
        ts = f"{c[tshort].mean():6.1f} / {c[~tshort].mean():6.1f}" if len(rows) == len(va) else ""
        print(f"{name:26s} | {m('cost_usd_t'):6.1f} | {m('cost_usd_t') - m('cold_usd_t'):6.1f} | {m('short_t'):6.1f} | {m('uns_mwh'):6.1f} | {m('bal_uns_f0'):5.1f} / {m('bal_uns_f1'):5.1f} / {m('bal_uns_f5'):5.1f} | "
              f"{m('cold'):6.1f} | {m('empty_h'):6.1f} | {m('cost_usd_t') + 4.0 * m('uns_usd_t'):6.1f} | {ts}", flush=True)
        if len(rows) == len(va):
            torch.save(o, AOUT / ("b4_vtable_v2.pt" if kind == "past" else f"b4_vtable_{kind}{'_art' if '--art' in sys.argv else ''}_v2.pt"))


if __name__ == "__main__":
    {"build": cmd_build, "eval": cmd_eval}[sys.argv[1]]()
