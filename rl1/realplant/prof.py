import time, torch
from .. import params as P
from ..common import PL, start
from ..grid import Grid, Plants, NM, NA
from .plan import *
from .plant import *
from .run import data, Know
with torch.no_grad():
    tic = time.time(); W, S, d, y, f, c25 = data((2,)); print("data", time.time() - tic, flush=True); two = lambda v: v.repeat_interleave(4, 0); W, S, d = two(W), two(S), two(d); c = c25[d]; B = len(d); G = Grid(Plants(c25), 48, prices=(0.,)); R = RPlant(c, params("middle", (1, 2, 3, 4)), d); s = R.begin(start(c)); Grid.LOW = True; rank = torch.arange(NX, device=d.device)[None].expand(B, -1)
    def tm(n, f, k=30): f(); torch.cuda.synchronize(); t = time.time(); [f() for _ in range(k)]; torch.cuda.synchronize(); print(f"{n}: {(time.time() - t) / k * 1000:.1f} ms", flush=True)
    K = Know("B", R, 1., None); v = K.view(R.gains(s, 0)); bel = Belief(v[0], v[1], R.N); M = Free(G, c, bel, .2); M0 = Tied(G, c, d); print("runs", B)
    tm("Belief", lambda: Belief(v[0], v[1], R.N), 5)
    for q in (2, 11): V = torch.zeros(B, 48, NM, NA, q, device=d.device); qb = torch.ones(B, q, device=d.device) * 2000; tm(f"backup R0, {q} prices", lambda: M0.backup(W[:, 5], S[:, 5], V, qb)); tm(f"backup B, {q} prices", lambda: M.backup(W[:, 5], S[:, 5], V, qb)); M.cold = 0; tm(f"backup R1, {q} prices", lambda: M.backup(W[:, 5], S[:, 5], V, qb)); M.cold = .2
    V = V[..., :1]; vt = qb[:, 0]; A = s["warm"].sum(1).double(); a = M.act(s, A, W[:, 5], S[:, 5], V, vt); Z = torch.rand(B, 48, NM, NA, 2, device=d.device) * 1e4; print("same as grid.py:", [(M0.backup(W[:, t], S[:, t], Z, qb[:, :2]) - G.backup(d, W[:, t], S[:, t], Z, qb[:, :2])).abs().max().item() for t in (5, 900, 4000)]); tm("act R0", lambda: M0.act(s, A, W[:, 5], S[:, 5], V, vt)); tm("act B", lambda: M.act(s, A, W[:, 5], S[:, 5], V, vt)); tm("step", lambda: R.step(s, a, rank, 5, W[:, 5].double(), S[:, 5].double()))
