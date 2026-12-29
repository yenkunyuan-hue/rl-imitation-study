"""Settled annual cost: plain cost + correction for the change of the tank over the year.
m = (H_start - H_end) / 0.19576 / 1000 t of methanol; shortage = max(0, req - made + m) x 5000; the part of m that does not change the shortage at 97 USD/t."""
from . import params as P
C_MORE = 97.0


def settle(plain, made, req, dH):
    """plain cost USD/t required, made t, req t, dH = H_end - H_start kg -> settled cost USD/t"""
    m = -dH.double() / P.GAMMA / 1000.0; S0 = (req - made).clamp(min=0); S1 = (req - made + m).clamp(min=0)
    return plain.double() + (P.C_SHORT * (S1 - S0) + C_MORE * (m - (S1 - S0))) / req


def of(o, req=8760.0):
    """result dict of eval2.run (non-leap years)"""
    return settle(o["cost_usd_t"], o["meoh_t"].double(), req, o["dH"])
