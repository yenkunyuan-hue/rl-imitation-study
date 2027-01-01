"""Batch 32: teacher on the 14 exam years in plant 401 (position 151), beside it 301 (157) as a check against the stored rows of batch 24/27. As rl1/design/examf.py. -> out/design/d32_exam_F.pt"""
import torch
from . import plants as Q
Q.install()
from .. import fores
from ..common import FOLD, KEYS, start as start_state
from ..grid import Grid
from ..p15 import World
F = Q.O / "d32_exam_F.pt"; PS = [151, 157]


@torch.no_grad()
def main():
    assert not F.exists(); Grid.LOW = True; fores.FULLREC = True; R = {}; c = Q.table(); print("plant 151:", c[151].tolist(), "157:", c[157].tolist()); assert torch.allclose(c[151], torch.tensor([30.8, 17.3, 11, 1., 8200.], dtype=c.dtype), rtol=5e-3)
    old = {(q["plant"], q["year"]): q["settled"] for q in torch.load(Q.O / "exam_F.pt")}
    for k in FOLD:
        W = World(k, courses=False); st, dv = W.st, W.dv; yn = list(FOLD[k]); n = len(yn); y = torch.tensor([W.years.index(v) for v in yn], device=dv).repeat(2); r = W.row[y]; assert st.source_year[r].tolist() == yn * 2 and bool(st.is_real[r].all()); d = torch.tensor([Q.FIRST + p for p in PS], device=dv).repeat_interleave(n)
        o = {z: q.cpu() for z, q in fores.foresight(W.G6, W.G.pl, d, st.cf_wind[r, :8760], st.cf_pv[r, :8760], start_state(W.G.pl.caps[d])).items() if z in KEYS}
        print(f"fold {k} {yn}: 301 minus its stored rows", [round(float(o['settled'][n + j]) - old[301, v], 4) for j, v in enumerate(yn)], flush=True); R.update({v: {z: float(q[j]) for z, q in o.items()} for j, v in enumerate(yn)}); del W; torch.cuda.empty_cache()
    torch.save(R, F); print("EXAM F 401 SAVED", len(R))


if __name__ == "__main__": main()
