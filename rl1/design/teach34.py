"""Batch 34, teacher on real weather. python -m rl1.design.teach34 check | run --part 0/4 | rows"""
import argparse
import torch
from . import plants as Q
from .clean34 import C, O, real
from .teach33 import play
from .years34 import DESIGN, guard
N = 128


def weather(ys): w = torch.stack([real(y) for y in ys]).cuda(); return w[:, 0], w[:, 1]


def check():
    old = {(q["plant"], q["year"]): q["settled"] for q in torch.load(Q.O / "exam_F.pt")}; W, S = weather([2005, 2010]); o = play(Q.table()[[157, 128]], W, S)["settled"]; e = o - torch.tensor([[old[p, y] for y in (2005, 2010)] for p in (301, 128)]); print("teacher, plants 301 and 0, years 2005 and 2010, minus the stored rows:", e.tolist(), "2005 at 301:", o[0, 0].item(), flush=True); assert e.abs().max() < .02, "STOP"; (C / "teach_ok").write_text("ok\n"); print("CHECK OK")


def run(i, n): assert (C / "teach_ok").exists(); guard("teacher, stage 1", (), DESIGN, "design"); q = list(range(N))[i::n]; W, S = weather(DESIGN); torch.save(dict(res=play(Q.table()[q], W, S, 72), pos=q, years=DESIGN), C / f"T1_{i}.pt"); print("RUN DONE", i)


def rows():
    f = [torch.load(C / f"T1_{i}.pt") for i in range(4)]; R = {p: {k: v[j] for k, v in o["res"].items()} for o in f for j, p in enumerate(o["pos"])}; assert sorted(R) == list(range(N)); T = Q.table(); fx = Q.fixed(T[:N]); K = ("run", "short", "uns", "coldc", "settled", "made"); L = ["plant,year,running_USD_per_t,shortage_USD_per_t,unserved_USD_per_t,cold_start_USD_per_t,settled_operating_USD_per_t,methanol_t,fixed_USD_per_t,wind_MW,PV_MW,modules,battery_MWh,tank_t"]
    for p in range(N):
        for i, y in enumerate(DESIGN): L.append(f"{p},{y}," + ",".join(f"{R[p][k][i]:.4f}" for k in K) + f",{fx[p]:.4f}," + ",".join(f"{v:.5g}" for v in T[p, :4].tolist()) + f",{T[p, 4] / 1000:.5g}")
    g = O / "d34_rows_teacher_S1.csv"; g.write_text("\n".join(L) + "\n"); m = torch.stack([R[p]["settled"].double().mean() for p in range(N)]) + fx; o = m.argsort()[:8].tolist(); print("lowest mean totals:", [(p, round(m[p].item(), 1), [round(v, 1) for v in T[p].tolist()]) for p in o]); import hashlib; print(hashlib.sha256(g.read_bytes()).hexdigest(), len(L) - 1, "rows\nROWS DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--part"); a = ap.parse_args(); run(*map(int, a.part.split("/"))) if a.cmd == "run" else dict(check=check, rows=rows)[a.cmd]()
