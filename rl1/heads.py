"""DESIGN4: the fixed dispatch layer and the value-curve head. No learned parameters in this file.

dispatch(sim, s, wish, cfw, cfp) -> actions [B,4] for Sim.step. Given the wished methanol load:
  1 load: clip to the ramp and 250-1250 kg/h; lowered so that methanol's own electricity is covered by wind + PV + available battery
    discharge, never below the minimum (ramp / 250); lowered once more if the hydrogen at hand plus this hour's production is not enough;
  2 battery: charged first from the surplus, discharged only against a deficit;
  3 standby: up to 3 idle modules are kept on standby if power is left, otherwise off;
  4 electrolyser: takes the remaining power up to its limit and the tank space (exact inversion of the module curve and the compressor
    by the simulator's own routines).
Gradients: through min / max where they bind; the number of standby modules is a constant (rounded, no gradient).

Value curve: price of hydrogen (USD/kg) at 9 fill knots, decreasing by construction; value of the tank = integral of the price over the
fill x capacity (piecewise quadratic, strictly concave). curve_wish picks the load by a one-hour minimisation over 41 loads.
"""
import torch
import torch.nn.functional as F

from . import params as P

KN = [0.0, 0.02, 0.05, 0.10, 0.20, 0.35, 0.55, 0.80, 1.0]          # 8 fill segments, narrower near empty
INC0 = [25.0, 40.0, 22.0, 6.0, 7.0, 4.5, 6.5, 3.5, 5.5]           # price steps from one knot to the next (last = price of a full tank)
# -> knot prices 120, 95, 55, 33, 27, 20, 15.5, 9, 5.5 USD/kg; means over fill 0-5 / 5-15 / 15-35 / 35-65 / 65-100 %: 88 / 38 / 25 / 17 / 9
C_SP = 0.5413248546129181                                          # softplus(C_SP) = 1
NLOAD = 41
VAR_USD_T = 97.0                                                   # running cost of a tonne (DESIGN4)
SB_KEEP = 3.0


def _st(x, lo, hi):
    return x + (torch.minimum(torch.maximum(x, lo), hi) - x).detach()


def _bat(sim, s):
    Ek = (1 - P.LOSS) * s["E"]
    bmax = P.C_RATE * sim.Cb
    ch_max = torch.minimum(bmax, (P.SOC_MAX * sim.Cb - Ek) / P.ETA_CH).clamp(min=0)
    dis_max = torch.minimum(bmax, P.ETA_DIS * (Ek - P.SOC_MIN * sim.Cb)).clamp(min=0)
    return bmax, ch_max, dis_max


FORCED = True      # False = the layer exactly as DESIGN4 words it (battery only against methanol's own electricity)


def dispatch(sim, s, wish, cfw, cfp):
    dt = sim.Cw.dtype
    wish, cfw, cfp = wish.to(dt), cfw.to(dt), cfp.to(dt)
    N, Ch = sim.N, sim.Ch
    H0, m0, A = s["H"], s["m"], s["n_on"] + s["n_sb"]
    sup = cfw * sim.Cw + cfp * sim.Cpv
    bmax, ch_max, dis_max = _bat(sim, s)
    m_lo = (m0 - P.RAMP).clamp(min=P.M_MIN).detach(); m_hi = (m0 + P.RAMP).clamp(max=P.M_MAX).detach()
    Pmax = P.M_PEM * N
    cd = sim._cand(A, None)
    unit = P.F_SB * P.M_PEM

    def rest(m):
        gm = P.GAMMA * m
        # electrolysis that this load forces because the tank cannot cover its hydrogen: part of the deficit the battery works against
        Preq = sim._minP_g_ge((gm - H0).clamp(min=0), cd) if FORCED else torch.zeros_like(m)
        left = sup - P.SP_MEOH * m - Preq
        ch = torch.minimum(left.clamp(min=0), ch_max)
        b = ch - torch.minimum((-left).clamp(min=0), dis_max)
        spare = (left - ch).clamp(min=0)
        rem = (sup - P.SP_MEOH * m - b).clamp(min=0)
        nsb = torch.minimum(torch.full_like(rem, SB_KEEP), torch.floor(spare.detach() / unit + 1e-9))
        nsb = torch.minimum(nsb, N)
        T = Ch - H0 + gm
        for _ in range(2):                                         # second pass: standby only for the modules that are really idle
            Pp = sim._maxP_phi_le(rem - unit * nsb, Pmax, gm, cd)
            Pp = sim._maxP_g_le(T, Pp, cd)
            if sim.hard:
                Pp = torch.where(Pp < P.P_MOD_MIN * (1 - 1e-4), torch.zeros_like(Pp), Pp)
            n_on = sim.n_of(Pp, A, None)
            nsb = torch.minimum(nsb, (N - n_on.detach()).clamp(min=0))
            if sim.hard:
                nsb = torch.floor(nsb + 1e-9)
        return b, Pp, nsb, sim.g(Pp, sim.n_of(Pp, A, None))

    m = _st(wish, m_lo, m_hi)
    m = torch.maximum(m_lo, torch.minimum(m, (sup + dis_max) / P.SP_MEOH))
    if FORCED:                                                     # with a nearly empty tank: the largest load whose own power and forced electrolysis fit
        m = torch.maximum(m_lo, torch.minimum(m, torch.maximum(sim._solve_m(sup + dis_max, H0, cd), ((H0 / P.GAMMA).detach()))))
    b, Pp, nsb, g = rest(m)
    lack = P.GAMMA * m - H0 - g                                    # hydrogen missing for this load
    m2 = torch.maximum(m_lo, torch.minimum(m, (H0 + g) / P.GAMMA))
    if bool((lack > 1e-9).any()):
        m = torch.where(lack > 1e-9, m2, m)
        b, Pp, nsb, g = rest(m)
    return torch.stack([Pp / Pmax, m, b / bmax, nsb / N], -1)


# ---------------- value curve ----------------
CURVE_SCALE = 0.5   # 0b: of 0.35 / 0.5 / 0.7 / 1 / 1.4 the lowest annual cost on 214 train run-years (247.8; x1: 277.8)


def knot_prices(delta=None, dev="cpu", dtype=torch.float32):
    """delta [B,9] network correction (0 = the initial curve) -> prices at the 9 knots [B,9], decreasing in fill"""
    inc = torch.tensor(INC0, device=dev, dtype=dtype)[None]
    if delta is not None:                                           # network path: start = the initial curve x CURVE_SCALE (scale chosen on train runs)
        inc = CURVE_SCALE * inc.to(delta.device) * F.softplus(delta.to(dtype) + C_SP)
    return torch.flip(torch.cumsum(torch.flip(inc, [1]), 1), [1])


def price_at(pk, f):
    """pk [B,9], f [B,...] -> price USD/kg at fill f"""
    k = torch.tensor(KN, device=pk.device, dtype=pk.dtype)
    shape = f.shape
    f = f.reshape(shape[0], -1).clamp(0, 1)
    i = torch.searchsorted(k[1:-1].contiguous(), f.contiguous(), right=True)
    k0, k1 = k[i], k[i + 1]
    p0, p1 = pk.gather(1, i), pk.gather(1, i + 1)
    return (p0 + (p1 - p0) * (f - k0) / (k1 - k0)).reshape(shape)


def tank_value(pk, f):
    """integral of the price from fill 0 to f, USD per kg of capacity; pk [B,9], f [B,J]"""
    k = torch.tensor(KN, device=pk.device, dtype=pk.dtype)
    w = (k[1:] - k[:-1])[None, None]                               # [1,1,8]
    x = (f.clamp(0, 1)[..., None] - k[:-1][None, None]).clamp(min=0)
    x = torch.minimum(x, w)
    p0, p1 = pk[:, None, :-1], pk[:, None, 1:]
    return (p0 * x + (p1 - p0) / (2 * w) * x * x).sum(-1)


def hour_model(sim, s, m, cfw, cfp):
    """cheap model of one hour for candidate loads m [B,J]: unserved MWh and tank content after the hour (concave envelope of the
    electrolyser curve with all modules, one compressor iteration). Used only to pick the load."""
    dt = sim.Cw.dtype
    N, Ch = sim.N[:, None], sim.Ch[:, None]
    H0 = s["H"][:, None]
    sup = (cfw.to(dt) * sim.Cw + cfp.to(dt) * sim.Cpv)[:, None]
    bmax, ch_max, dis_max = _bat(sim, s)
    a4, b4 = sim.a4, sim.b4
    s0 = a4[0] + b4[0] * P.M_PEM / P.P_MOD_MIN
    s4 = (a4 + b4).amin()
    genv = lambda Pp: torch.minimum(s0 * Pp, (a4 * Pp[..., None] + P.M_PEM * b4 * N[..., None]).amin(-1))
    dfc = P.SP_MEOH * m - sup
    uns = (dfc - dis_max[:, None]).clamp(min=0)
    left = (-dfc).clamp(min=0)
    ch = torch.minimum(left, ch_max[:, None])
    bud = (left - ch - torch.minimum(left - ch, P.F_SB * P.M_PEM * torch.minimum(torch.full_like(N, SB_KEEP), N))).clamp(min=0)
    gm = P.GAMMA * m
    Pp = torch.minimum(bud, P.M_PEM * N)
    g = genv(Pp)
    Pp = torch.minimum((bud - P.SP_COMP * (g - gm).clamp(min=0)).clamp(min=0), P.M_PEM * N)
    g = torch.minimum(genv(Pp), (Ch - H0 + gm).clamp(min=0))
    H1 = H0 + g - gm
    uns = uns + (-H1).clamp(min=0) / s4                            # hydrogen below zero: the electricity to make it counts as unserved power
    return uns, H1.clamp(min=0)


def curve_wish(sim, s, pk, cfw, cfp, vt, tau=None):
    """load = argmin over 41 loads of 2000 x unserved - (tonne price - 97) x tonnes - value of the tank after the hour.
    tau = None: hard minimum (evaluation); tau > 0 (USD): soft minimum, weights exp(-cost / tau) (training). -> wish [B], cost [B,J]"""
    dt = sim.Cw.dtype
    grid = torch.linspace(P.M_MIN, P.M_MAX, NLOAD, device=sim.Cw.device, dtype=dt)[None].expand(len(sim.Cw), NLOAD)
    m0 = s["m"].detach()
    ok = (grid >= (m0 - P.RAMP).clamp(min=P.M_MIN)[:, None] - 1e-6) & (grid <= (m0 + P.RAMP).clamp(max=P.M_MAX)[:, None] + 1e-6)
    sd = {q: v.detach() for q, v in s.items()}
    uns, H1 = hour_model(sim, sd, grid, cfw, cfp)
    cost = P.C_UNS * uns - (vt.to(dt)[:, None] - VAR_USD_T) * grid / 1000.0 - sim.Ch[:, None] * tank_value(pk.to(dt), H1 / sim.Ch[:, None])
    cost = torch.where(ok, cost, torch.full_like(cost, 1e30))
    if tau is None:
        return grid.gather(1, cost.argmin(1, keepdim=True))[:, 0], cost
    w = torch.softmax(-(cost - cost.amin(1, keepdim=True).detach()) / tau, 1)
    return (w * grid).sum(1), cost
