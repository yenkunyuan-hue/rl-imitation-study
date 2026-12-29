"""one row per real plant-year of the common test: python scripts/rows70.py OUT.csv F foresight [E N4 ..]"""
import sys, torch
from rl1 import common as C
def settled_split(v):
    """rl1/settle.py by cost type: tank change as missing tonnes (USD 5000/t) and the rest as running cost; running + shortage + unserved + coldstart = settled"""
    from rl1 import params as P; from rl1.settle import C_MORE
    m = -v["dH"] / P.GAMMA / 1000; a, b = max(8760 - v["made"], 0), max(8760 - v["made"] + m, 0); return v["short"] + P.C_SHORT * (b - a) / 8760, v["run"] + C_MORE * (m - (b - a)) / 8760


O = C.OUT; out = ["method,year,plant,running_usd_t,shortage_usd_t,unserved_usd_t,coldstart_usd_t,plain_usd_t,settled_usd_t,made_t,shortage_t,unserved_MWh,cold_starts,tank_end_minus_start_kg,shortage_settled_usd_t,running_settled_usd_t"]
for nm in sys.argv[2:]:
    r = {q: torch.full((5, 14), float("nan"), dtype=torch.float64) for q in C.KEYS}
    if nm == "foresight":
        for i in (0, 1):
            x = torch.load(O / f"common_fore_{i}of2.pt"); a = x["idx"]; ok = a % 11 == 0
            for q in C.KEYS: r[q][a[ok] // 154, a[ok] % 154 // 11] = x["res"][q][ok].double()
    else:
        for k, ys in C.FOLD.items():
            f = O / (f"{nm}_{k}.pt" if nm.startswith("reserve") else f"common_{nm}_{k}.pt")
            if not f.exists(): continue
            o = torch.load(f)["test"]
            for i, y in enumerate(ys):
                for q in C.KEYS: r[q][:, C.ALL.index(y)] = o[q].double().view(5, len(ys), 11)[:, i, 0]
    for j, y in enumerate(C.ALL):
        for i, p in enumerate(C.PL):
            v = {q: r[q][i, j].item() for q in C.KEYS}
            if v["settled"] == v["settled"]: out.append(",".join([nm, str(y), str(p)] + [f"{v[q]:.4f}" for q in ("run", "short", "uns", "coldc", "plain", "settled", "made")] + [f"{v['short'] * 1.752:.3f}", f"{v['uns'] * 4.38:.4f}", f"{v['cold']:.0f}", f"{v['dH']:.1f}"] + [f"{q:.4f}" for q in settled_split(v)]))
open(sys.argv[1], "w").write("\n".join(out) + "\n"); print(len(out) - 1, "rows")
