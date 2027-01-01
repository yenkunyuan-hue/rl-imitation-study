"""Price table of the changed plants, exactly the recipe of rl1/n4table.py ('now'): N4 on the fold's training series, first at 5000 USD/t, then with the table of the first pass.
python -m rl1.gapmap.table --fold 2 --part 0/2   -> out/gapmap/table_{fold}_{part}.pt    (--base: the base plants again, against the stored table)"""
import argparse, torch
from .. import common as C, params as P
from ..common import FOLD, series, train_years
from ..grid import Grid, Plants
from ..hist import OUT
from ..store import Store
from ..p15 import STOP
from . import plants as Q

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--fold", type=int, required=True); ap.add_argument("--part", default="0/2"); ap.add_argument("--base", action="store_true"); ap.add_argument("--noext", action="store_true"); ap.add_argument("--wide", action="store_true", help="Ew plays its own training years, all 30 plants -> tablew_{k}_{i}of{n}.pt"); a = ap.parse_args(); i, n = [int(v) for v in a.part.split("/")]
    if a.wide:
        from .wide import years
        with torch.no_grad():
            st = Store("cuda"); k = a.fold; G = Grid(Plants(Q.caps(st)), 48, joint=True); val, ck = C.netval(st, G, f"c{k}Ew_u{STOP[k]}", k); Y = years(k); assert sorted(int(y) for y in ck["years"].split(",")) == Y; rows = Q.ROW[i::n]; pt = torch.tensor(rows, device=st.dev); tr = torch.cat([series(st, y) for y in Y]); ys = st.source_year[tr]
            full = C.grid_run(st, G, val, pt, tr, None, 512, 8760, "Ew, training years, price 5000")["F"].to(st.dev); now = C.grid_run(st, G, val, pt, tr, (full, ys), 512, 8760, "Ew, training years, table of full price")["F"]
            torch.save(dict(full=full.cpu(), now=now.cpu(), plants=rows, rows=tr.cpu(), years=ys.cpu()), P.ROOT / "out" / "gapmap" / f"tablew_{k}_{i}of{n}.pt"); print("table saved", rows, flush=True); raise SystemExit
    with torch.no_grad():
        st = Store("cuda"); dv = st.dev; k = a.fold; G = Grid(Plants((C.Plants_caps if a.noext else Q.caps)(st)), 48, joint=True); val, ck = C.netval(st, G, f"c{k}N4_u{STOP[k]}", k); assert not set(int(y) for y in ck["years"].split(",")) & set(FOLD[k]); rows = list(C.PL) if a.noext else list(Q.BASE) if a.base else Q.ROW[3:][i::n]; pt = torch.tensor(rows, device=dv); tr = torch.cat([series(st, y) for y in train_years(k)]); ys = st.source_year[tr]; old = torch.load(OUT / f"twotables_c{k}N4_u{STOP[k]}.pt", map_location=dv); assert torch.equal(old["rows"], tr)
        x = C.grid_run(st, G, val, pt, tr, None, 512, 8760, "training years, price 5000"); full = x["F"].to(dv); now = C.grid_run(st, G, val, pt, tr, (full, ys), 512, 8760, "training years, table of full price")["F"].to(dv)
        if a.base: j = [list(C.PL).index(b) for b in rows]; print("base plants against the stored tables, largest difference in tonnes: full %.4f now %.4f" % ((full - old["full"][j]).abs().max(), (now - old["now"][j]).abs().max()), "| mean %.4f %.4f, share of entries off by more than 1 t: %.4f %.4f" % ((full - old["full"][j]).abs().mean(), (now - old["now"][j]).abs().mean(), ((full - old["full"][j]).abs() > 1).float().mean(), ((now - old["now"][j]).abs() > 1).float().mean()), "| mean signed %.4f %.4f" % ((full - old["full"][j]).mean(), (now - old["now"][j]).mean()), "by plant now", (now - old["now"][j]).abs().mean((1, 2)).tolist(), "series with any gap", ((now - old["now"][j]).abs().amax(2) > 1).sum(1).tolist())
        else: torch.save(dict(full=full.cpu(), now=now.cpu(), plants=rows, rows=tr.cpu(), years=ys.cpu()), P.ROOT / "out" / "gapmap" / f"table_{k}_{i}of{n}.pt"); print("table saved", rows, flush=True)
