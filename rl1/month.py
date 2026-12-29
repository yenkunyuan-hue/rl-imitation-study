"""Batch 9, T: is a known energy of the next 30 days worth anything in the price of a tonne? Evaluation only, with a finished E (or other network) of a fold.
Normal: price = 5000 x share of the own training runs whose production from today on is below what is owed.
Month:  every training run s is moved by b x (energy of the next 30 days now - the same number of run s) (b per plant, slope of the tonnes of 30 days on the energy, fitted on the
        training runs; the 30 days stay within 0.25 to 1.25 t/h), then the same share. The scatter that energy does not explain stays in, and without information (same number for all) it is the
        normal price. (First version, fixed tonnes for the 30 days, dropped: it hid that scatter and was 28 USD/t worse even without any new information.)
usage: python -m rl1.month --ck c2E --fold 2 [--module]   (--module: energy from the own outlook M instead of the truth; real years only)"""
import argparse

import torch

from . import params as P
from .common import table, ALL, FOLD, KEYS, Own, PL, Plants_caps, grid_run, netval, series
from .grid import Grid, Plants
from .hist import OUT
from .store import Store

ND = 30


def energy(st, R, caps):
    """mean available power, MW, of the next 30 days [plant, series, day], and the hours left in them; the year ends at 8760 h"""
    p = st.cf_wind[R, :8760].double()[None] * caps[:, 0, None, None] + st.cf_pv[R, :8760].double()[None] * caps[:, 1, None, None]; c = torch.cat([torch.zeros(p.shape[:2] + (1,), device=p.device, dtype=p.dtype), p.cumsum(2)], 2); a = torch.arange(366, device=p.device) * 24; b = (a + 24 * ND).clamp(max=8760); a = a.clamp(max=8760); h = b - a
    return ((c[:, :, b] - c[:, :, a]) / h.clamp(min=1)).float(), h


class Month(Own):
    def __init__(self, F, ys, E, Es, h, b, pos, y, ser):
        super().__init__(F, ys, pos, y); self.E, self.Es, self.h, self.b, self.ser = E, Es, h, b, ser

    def __call__(self, day, need):
        p, h = self.pos, float(self.h[day]); f, g = self.F[p, :, day], self.F[p, :, min(day + ND, self.F.shape[2] - 1)]; m = f - g; new = m + self.b[p][:, None] * h * (self.E[p, self.ser, day][:, None] - self.Es[p, :, day]); new = torch.maximum(torch.minimum(new, torch.maximum(m, torch.full_like(m, 1.25 * h))), torch.minimum(m, torch.full_like(m, 0.25 * h)))
        return torch.where(need > 0, (self.w * (g + new < need[:, None])).sum(1) / self.w.sum(1), torch.zeros_like(need))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ck", required=True); ap.add_argument("--fold", type=int, required=True); ap.add_argument("--module", action="store_true"); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args(); st = Store("cuda"); dev = st.dev; k = a.fold; G = Grid(Plants(Plants_caps(st)), 48, joint=True); val, ck = netval(st, G, a.ck, k)
    ys_ = [int(y) for y in ck["years"].split(",")]; assert not set(ys_) & set(FOLD[k]); m = 1 if a.smoke else 11; tr, te = torch.cat([series(st, y)[:m] for y in ys_]), torch.cat([series(st, y)[:m] for y in FOLD[k]]); pt = torch.tensor(PL, device=dev); ys = st.source_year[tr]; T = 8760
    F = table(st, G, val, pt, tr, a.ck + ("_smoke" if a.smoke else ""))
    Et, h = energy(st, tr, G.pl.caps[pt]); Ee, _ = energy(st, te, G.pl.caps[pt]); d = torch.arange(0, 336, device=dev); q = ((F[:, :, d] - F[:, :, d + ND]) / (24 * ND * 1.0)).flatten(1).double(); x = Et[:, :, d].flatten(1).double(); b = ((x - x.mean(1, keepdim=True)) * (q - q.mean(1, keepdim=True))).sum(1) / ((x - x.mean(1, keepdim=True)) ** 2).sum(1); fit = ((q.mean(1) - b * x.mean(1)).float(), b.float())
    r2 = 1 - ((q - fit[0][:, None] - fit[1][:, None] * x) ** 2).mean(1) / q.var(1); print("tonnes per hour = a + b x MW:", [(p, round(u, 3), round(v, 4), round(w, 2)) for p, u, v, w in zip(PL, fit[0].tolist(), fit[1].tolist(), r2.tolist())], "(last: explained share)", flush=True)
    res = {"normal": grid_run(st, G, val, pt, te, (F, ys), 512, T, "test, normal price")}; L = {"true month": (Ee, Et)}
    if a.module: from .n4 import month_outlook; L["own outlook"] = (month_outlook(st, te, G.pl.caps[pt], k, ys_), month_outlook(st, tr, G.pl.caps[pt], k, ys_))
    for nm, (e, es) in L.items():
        mk = lambda pos, y, ser, e=e, es=es: Month(F, ys, e, es, h, fit[1], pos, y, ser); res[nm] = grid_run(st, G, val, pt, te, mk, 512, T, "test, " + nm)
    if a.smoke: return
    torch.save(dict(rows=te.cpu(), res={n: {q: o[q] for q in KEYS} for n, o in res.items()}), OUT / f"month_{a.ck}.pt"); Y = st.source_year[te].cpu()
    for nm in L:
        df = res[nm]["settled"] - res["normal"]["settled"]; print(f"{nm} minus normal: {torch.stack([df[:, Y == y].mean() for y in FOLD[k]]).mean():+.2f} USD/t, by year {dict((y, round(df[:, Y == y].mean().item(), 2)) for y in FOLD[k])}, by plant {dict((p, round(df[i].mean().item(), 2)) for i, p in enumerate(PL))}, real years only {df[:, ::m].mean():+.2f}")


if __name__ == "__main__":
    main()
