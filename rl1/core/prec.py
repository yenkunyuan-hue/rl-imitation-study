"""Does rounding cost J anything? J 24 h / 17 courses on withheld years, played as rl1/core/play.py does, with other arithmetic after E's network.
--mode f32: as stored | f64: closing value (large constant + basis), sweep and comparison of the actions in double | ref: single precision, closing value counted from the first state of the grid before anything is added
f64 also looks every 19 hours at the same state in single precision: size of the numbers, other action or not, what the other action costs by the double table
usage: P15=p15wh3_b100 python -m rl1.core.prec --mode f64 --fold 2 --sub 1,3 [--smoke]"""
import argparse, inspect, time, types
import torch
from .. import fast, fuse as F, grid, vnet
from ..common import *  # noqa
from ..p15 import PO, STEP
from ..qpred import window_of
from . import play as PLAY

dbl = lambda s: s.replace(".float()", ".double()").replace("torch.float32", "torch.float64")
def module(src, name, **kw):
    m = types.ModuleType(name); m.__package__ = "rl1"; m.__dict__.update(kw); exec(compile(src, name, "exec"), m.__dict__); return m

g64 = module(dbl(inspect.getsource(grid)), "rl1.grid64")
f64 = module(dbl(inspect.getsource(fast)).replace("from .grid import NA, NM, hour", ""), "rl1.fast64", NA=grid.NA, NM=grid.NM, hour=g64.hour)
LOG, TIC = [], {}
old_renew, old_act = F.Roll.renew, grid.Grid.act


def table(E, win, caps, mode):
    """E's table: network in single precision, the large constant and the basis added in `mode`"""
    x = torch.cat([E.enc(E.inp(win) + E.pos)[:, -1], (caps.float() - E.cmu) / E.csd], 1); co = E.coef(x); B = E.basis(E.xy).T; c0 = caps[:, 4:5].float() * E.c0
    if mode == "f64": co, B, c0 = co.double(), B.double(), caps[:, 4:5].double() * E.c0.double()
    if mode == "ref": g = lambda z: (z.view((-1,) + E.shape) - z.view((-1,) + E.shape)[:, :1, :1, :1]).reshape(z.shape); B, c0 = g(B), g(c0)
    return (vnet.SV * (co @ B) + c0).view((-1,) + E.shape)


def at64(W, V, vt):
    q = W.G6.q.double(); i = torch.bucketize(vt.contiguous(), q[1:-1].contiguous()); u = ((vt - q[i]) / (q[i + 1] - q[i])).clamp(0, 1).view(-1, 1, 1, 1); a = torch.arange(len(V), device=W.dv); return V[a, ..., i] * (1 - u) + V[a, ..., i + 1] * u


def renew(self, y, t, d, vt, part=24, mode="f64"):
    """Roll.renew of rl1/fuse.py without its side arms, in the arithmetic of `mode`"""
    wide = mode == "f64"; fl = (lambda x: x.double()) if wide else (lambda x: x.float()); W = self.W; G = self.G64 if wide else W.G6; hr = f64.hours if wide else fast.hours; L = self.hours + STEP - 1; w, s, wt = F.chosen(W, y, t, d, self.nc); w, s = w[..., :L], s[..., :L]; part = max(1, 17 * part // w.shape[1]); K = w.shape[1]; wf = fl(wt); pm = fl(F.odds(F.energy(W, d, w, s), wt, self.r, "floor")); out = []
    for i in torch.arange(len(y), device=W.dv).split(part):
        B = len(i); m = B * K; rp = lambda x: x[i].repeat_interleave(K, 0); pw, ps = W.past(y[i], t[i], 47); f = lambda p, x: torch.cat([p[:, None].expand(-1, K, -1), x[i]], 2).flatten(0, 1); XW, XS = f(pw, w), f(ps, s); dd, pr, q = rp(d), rp(fl(vt)), W.row[rp(y)]; e = (rp(t) + L) % W.st.n[q]
        V = table(W.E, window_of(XW[:, L - 1:], XS[:, L - 1:], W.st.hod[q, e], W.st.doy[q, e]), W.cap[dd], mode); V = at64(W, V, pr) if wide else W.at(V, pr); J = []; self.close = V
        for b in range(L, 0, -9):
            a = max(0, b - 9); n = b - a; h = hr(G, dd.repeat_interleave(n), XW[:, 47 + a:47 + b].flatten(), XS[:, 47 + a:47 + b].flatten()); h = {c: v.view((m, n) + v.shape[1:]) if torch.is_tensor(v) else v for c, v in h.items()}
            for j in range(n - 1, -1, -1):
                V = F.least2(G, {c: v[:, j] if torch.is_tensor(v) else v for c, v in h.items()}, V, torch.einsum("bkj,bjhma->bkhma", pm[i, a + j], V.view((B, K) + V.shape[1:])).flatten(0, 1), pr); V = V - V[:, :1, :1, :1]
                if a + j < STEP: J.append(V.view((B, K) + V.shape[1:]))
        out.append(torch.stack(J[::-1]))
    return (torch.cat(out, 1) * wf[None, :, :, None, None, None]).sum(2)


def patch(mode):
    def new_renew(self, y, t, d, vt, part=24):
        if not hasattr(self, "G64"):
            torch.set_default_dtype(torch.float64); self.G64 = g64.Grid(g64.Plants(self.W.G6.pl.caps), 48, joint=True); self.G1 = g64.Grid(self.G64.pl, 48, prices=(0.0,), joint=True); torch.set_default_dtype(torch.float32); g64.Grid.LOW = True
            a, b = old_renew(self, y, t, d, vt, part=part), renew(self, y, t, d, vt, part, "f32"); print("   check: rewritten sweep in single precision against rl1/fuse.py, largest difference", (a - b).abs().max().item(), "USD", flush=True)
            for md in ("f32", "ref", "f64"):
                torch.cuda.synchronize(); c = time.time(); [renew(self, y, t, d, vt, part, md) for _ in range(5)]; torch.cuda.synchronize(); print(f"   one hour of the sweep, {len(y)} plants, {md}: {(time.time() - c) / 5:.3f} s, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        J = renew(self, y, t, d, vt, part, mode); self.now = self.W.G; grid.Grid.me = self; self.J32 = None
        if int(t[0]) % 19 == 7: self.J64 = J if mode == "f64" else renew(self, y, t, d, vt, part, "f64"); J_ = self.J64; c64 = self.close; self.J32 = renew(self, y, t, d, vt, part, "f32")[0]; c32 = self.close; self.Jr = renew(self, y, t, d, vt, part, "ref")[0]; self.sz = [c64.abs().max().item(), c64.abs().mean().item(), ((c32.double() - c32[:, :1, :1, :1].double()) - (c64 - c64[:, :1, :1, :1])).abs().mean().item(), (self.J32.double() - J_[0]).abs().mean().item(), (self.Jr.double() - J_[0]).abs().mean().item(), J_[0].abs().max().item()]
        return J
    def new_act(self, d, s, cfw, cfp, V, vt, **kw):
        me = grid.Grid.me; G1 = me.G1; a = (G1.act if mode == "f64" else lambda *x: old_act(self, *x))(d, s, cfw, cfp, V, vt)
        if me.J32 is not None:
            V = me.J64[0][..., None]; c = G1.act(d, s, cfw, cfp, V, vt, table=V)[0]; b, k = c.min(1); far = torch.where(c > b[:, None] + 1e-6, c, torch.full_like(c, 1e30)).amin(1); one = lambda U: old_act(self, d, s, cfw, cfp, U[..., None], vt, table=U[..., None])[0]
            r = []
            for U in (me.J32, me.Jr): c2 = one(U); k2 = c2.argmin(1); r += [(k2 != k).double(), c.gather(1, k2[:, None])[:, 0].clamp(max=1e6) - b]
            LOG.append((me.sz, torch.stack([b.abs(), far - b] + r).cpu()))
        return a
    F.Roll.renew = new_renew; grid.Grid.act = new_act


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", default="f64"); ap.add_argument("--fold", type=int, default=2); ap.add_argument("--sub", default="1,3"); ap.add_argument("--smoke", action="store_true"); b = ap.parse_args(); patch(b.mode)
    a = argparse.Namespace(arm="J", fold=b.fold, name="prec" + b.mode, part=25, off=False, bands=False, smoke=b.smoke, exam=False, nc=17, sub=b.sub, hours=24); PLAY.play(a)
    if LOG:
        Z = torch.tensor([l[0] for l in LOG], dtype=torch.float64); X = torch.stack([l[1] for l in LOG]); torch.save(dict(sizes=Z, hours=X), PO / f"prec_{b.fold}_{b.mode}{'_smoke' if b.smoke else ''}.pt")
        print(f"closing value |V|: largest {Z[:, 0].max():.4g}, mean {Z[:, 1].mean():.4g} USD, one single-precision step there {Z[:, 0].max() * 2 ** -23:.3g} | error of the closing value (counted from the first state) {Z[:, 2].mean():.3g} | error of the table used by the action: f32 {Z[:, 3].mean():.3g}, ref {Z[:, 4].mean():.3g} USD, largest entry {Z[:, 5].max():.4g}")
        q = lambda v: [round(x, 5) for x in v.flatten().quantile(torch.tensor([.01, .05, .25, .5, .75], dtype=v.dtype)).tolist()]
        print(f"comparison of the actions ({X.shape[0] * X.shape[2]} states): |cost| of the best, median {X[:, 0].median():.4g} USD; next different cost above it, quantiles 1 5 25 50 75 %: {q(X[:, 1])} USD"); [print(f"   {n}: other action in {100 * X[:, 2 + 2 * j].mean():.2f} % of the states, costs {X[:, 3 + 2 * j].mean():.5f} USD per hour = USD/t at 1 t per hour, by plant-year {[round(v, 4) for v in X[:, 3 + 2 * j].mean(0).tolist()]}") for j, n in enumerate(("f32", "ref"))]
