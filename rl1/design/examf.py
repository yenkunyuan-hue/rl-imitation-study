"""Batch 24, final exam, teacher only: the 14 real left-out years in the teacher's frozen plant 301, the rolling LP's plant 300 and plant 0 (128). Rules of the stored exam rows (out/p15/exam_F_{k}_rlow.pt: B1, start and settling of the common test). Once.
P15=p15wh3_b100 python -m rl1.design.examf"""
import torch
from . import plants as Q
Q.install()
from .. import fores, params as P
from ..common import FOLD, KEYS, start as start_state
from ..grid import Grid
from ..p15 import World
from ..store import D0
NO = {301: 143, 300: 142, 128: 128}; F = Q.O / "exam_F.pt"


@torch.no_grad()
def main():
    assert not F.exists(), "the exam is played once"; Grid.LOW = True; fores.FULLREC = True; R = []; T = 8760; c = Q.table()
    assert torch.allclose(c[143], torch.tensor([29.7, 18.7, 11, 1., 8800.], dtype=c.dtype)) and torch.allclose(c[142], torch.tensor([29.7, 18.7, 11, 1., 10100.], dtype=c.dtype)) and torch.allclose(c[128], torch.tensor(D0, dtype=c.dtype), rtol=1e-6)
    for k in FOLD:
        W = World(k, courses=False); st, dv = W.st, W.dv; yn = list(FOLD[k]); y = torch.tensor([W.years.index(v) for v in yn], device=dv).repeat(3); assert not {2021, 2022, 2023, 2024, 2025} & set(yn); r = W.row[y]; d = torch.tensor([Q.FIRST + p for p in NO.values()], device=dv).repeat_interleave(len(yn))
        o = {z: q.cpu() for z, q in fores.foresight(W.G6, W.G.pl, d, st.cf_wind[r, :T], st.cf_pv[r, :T], start_state(W.G.pl.caps[d])).items() if z in KEYS}
        s = torch.load(Q.P.ROOT / "out" / "p15" / f"exam_F_{k}_rlow.pt"); assert list(s["years"]) == yn; n = len(yn); g = (o["settled"][2 * n:] - s["res"]["settled"][:n]).tolist(); print(f"fold {k} {yn}: plant 0 minus its stored rows", [round(v, 4) for v in g], flush=True)
        R += [dict(plant=p, year=v, fold=k, **{z: float(q[i * n + j]) for z, q in o.items()}) for i, p in enumerate(NO) for j, v in enumerate(yn)]; del W; torch.cuda.empty_cache()
    torch.save(R, F); K = [z for z in KEYS if z in R[0]]; L = ["plant,year,fold," + ",".join(K)] + [f"{q['plant']},{q['year']},{q['fold']}," + ",".join(f"{q[z]:.4f}" for z in K) for q in sorted(R, key=lambda q: (q["plant"], q["year"]))]; (Q.P.ROOT / "out" / "share" / "design" / "d24_exam_rows_F.csv").write_text("\n".join(L) + "\n")
    m = {p: torch.tensor([q["settled"] for q in sorted(R, key=lambda q: q["year"]) if q["plant"] == p], dtype=torch.float64) for p in NO}
    for p, i in NO.items(): f = Q.fixed(c[i:i + 1]).item(); e = m[p] + f - m[128] - Q.fixed(c[128:129]).item(); print(f"plant {p}: fixed {f:.2f}, operating {m[p].mean():.2f}, total {f + m[p].mean():.2f}; total minus plant 0 {e.mean():+.2f} +- {e.std() / len(e) ** .5:.2f}, lower in {int((e < 0).sum())}/{len(e)} years")
    print("EXAM SAVED", K)


if __name__ == "__main__": main()
