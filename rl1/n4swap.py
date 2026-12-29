"""N4 (or any method of common.py) with F's tonne price table: evaluation only, the 70 real years. The tables come from rl1/whyE.py swap (whyE_{k}.pt, saved plant by plant); only the price of a missing tonne changes.
Result in the shape of common_*.pt (other series: nan), so scripts/rows70.py reads it as N4F. usage: python -m rl1.n4swap --fold k --ck c1N4_u3500 --out N4F [--src module]"""
import argparse, torch
from . import common as C
from .common import FOLD, KEYS, Own, PL, Plants_caps, series, train_years
from .grid import Grid, Plants
from .hist import OUT
from .store import Store


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--fold", type=int, required=True); ap.add_argument("--ck", required=True); ap.add_argument("--out", default="N4F"); ap.add_argument("--src", default="module"); a = ap.parse_args(); C.SRC = a.src
    st = Store("cuda"); dv = st.dev; k = a.fold; T = 8760; G = Grid(Plants(Plants_caps(st)), 48, joint=True); val, ck = C.netval(st, G, a.ck, k); assert not set(int(y) for y in ck["years"].split(",")) & set(FOLD[k]); ys = st.source_year[torch.cat([series(st, y) for y in train_years(k)])]; FF = torch.load(OUT / f"whyE_{k}.pt")["FF"]; n = len(FOLD[k]); te = torch.cat([series(st, y)[:1] for y in FOLD[k]]); res = {q: torch.full((5, n, 11), float("nan"), dtype=torch.float64) for q in KEYS}
    i_ = [i for i in range(5) if i in FF]; F = torch.cat([FF[i] for i in i_]).to(dv); assert F.shape[1] == len(ys); pos = torch.arange(len(i_), device=dv).repeat_interleave(n); r = te.repeat(len(i_)); d = torch.tensor([PL[i] for i in i_], device=dv).repeat_interleave(n); o = C.operate(st, G, val, r, d, Own(F, ys, pos, st.source_year[r]), T)
    for q in KEYS: res[q][i_, :, 0] = o[q].double().cpu().view(len(i_), n)
    torch.save(dict(test={q: v.flatten() for q, v in res.items()}), OUT / f"common_{a.out}_{k}.pt"); b = torch.load(OUT / f"common_N4_{k}.pt")["test"]; s = {q: b[q].view(5, n, 11)[i_, :, 0] for q in KEYS}; g = lambda x, q: (x[q].view(len(i_), n) if x is s else x[q].cpu().view(len(i_), n))
    print(f"fold {k} plants {[PL[i] for i in i_]}: N4 {s['settled'].mean():.1f}, with F's table {o['settled'].mean():.1f}; by year {dict(zip(FOLD[k], [round(v, 1) for v in (g(o, 'settled') - s['settled']).mean(0).tolist()]))} by plant {[round(v, 1) for v in (g(o, 'settled') - s['settled']).mean(1).tolist()]}; missing t {s['short'].mean() * 1.752:.1f} -> {o['short'].mean() * 1.752:.1f}, unserved MWh {s['uns'].mean() * 4.38:.2f} -> {o['uns'].mean() * 4.38:.2f}", flush=True)


if __name__ == "__main__":
    main()
