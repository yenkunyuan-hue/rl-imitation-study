"""Arm C of batch 22: S1-min over 17 courses, 24 h, closed by E, but what a course knows ahead is charged.
W_k,u+1(s) = min_a [c + E(s')] on the weather of hour u+1 of course k, E with the course's own past = value of state s when hour u+1 has just been seen.
charge after hour u: pay_k,u(s) = W_k,u+1(s) - sum_j p_kj(u) W_j,u+1(s), p = arm J's odds (what is known on course k after hour u). sum_k w_k p_kj = w_j, so the weighted mean of the charge over the courses is 0 for every state and hour, by construction.
U_k,u(s) = min_a [c + U_k,u+1(s') - pay_k,u+1(s')], end U = E. Charge 0 = S1-min exactly.
usage: P15=p15wh3_b100 python -m rl1.core.pay test --fold 2 | play --fold 2 [--scale 1] [--name payC] [--smoke]          files as rl1/fuse.py score: out/DIR/held_S_{k}_r{name}.pt"""
import argparse, time
import torch
from .. import fuse as F
from ..fast import hours as hours_, least1
from ..p15 import STEP
from ..qpred import window_of


class Pay(F.Roll):
    SCALE = 1.0; TEST = None

    def __init__(self, W, r=None, pay=0.0, one=False, nc=17, lam=1.0, calm=None): super().__init__(W, None, nc=nc); self.rr = torch.load(F.FAM / f"fuse_{W.k}.pt")["r"]

    def renew(self, y, t, d, vt, part=24):
        assert STEP == 1; L = self.hours; W, G = self.W, self.W.G6; w, s, wt = F.chosen(W, y, t, d, self.nc); w, s = w[..., :L], s[..., :L]; out = []; K = w.shape[1]; self.wt = wt.float(); pm = F.odds(F.energy(W, d, w, s), wt, self.rr, "floor").float(); part = max(1, 17 * part // K); LG = []
        for i in torch.arange(len(y), device=W.dv).split(part):
            B = len(i); m = B * K; rp = lambda x: x[i].repeat_interleave(K, 0); pw, ps = W.past(y[i], t[i], 47); f = lambda p, x: torch.cat([p[:, None].expand(-1, K, -1), x[i]], 2).flatten(0, 1); XW, XS = f(pw, w), f(ps, s); dd, pr, q = rp(d), rp(vt.float()), W.row[rp(y)]; tt = rp(t)
            def E(u): e = (tt + u) % W.st.n[q]; return W.at(W.E(window_of(XW[:, u - 1:u + 47], XS[:, u - 1:u + 47], W.st.hod[q, e], W.st.doy[q, e]), W.cap[dd]), pr)          # after hour u of the course
            cen = lambda V: V - V[:, :1, :1, :1]; V = E(L); ev = V; Wn = None
            for b in range(L, 0, -9):
                a = max(0, b - 9); n = b - a; h = hours_(G, dd.repeat_interleave(n), XW[:, 47 + a:47 + b].flatten(), XS[:, 47 + a:47 + b].flatten()); h = {c: v.view((m, n) + v.shape[1:]) if torch.is_tensor(v) else v for c, v in h.items()}
                for j in range(n - 1, -1, -1):
                    u = a + j; hj = {c: v[:, j] if torch.is_tensor(v) else v for c, v in h.items()}          # hour u + 1; V, ev: after it
                    if Wn is not None and self.SCALE:
                        z = Wn.view((B, K) + Wn.shape[1:]); p_ = z - torch.einsum("bkj,bjhma->bkhma", pm[i, u], z)
                        if self.TEST is not None: LG.append(((p_ * self.wt[i][:, :, None, None, None]).sum(1).abs().max().item(), p_.std().item()))
                        V = V - self.SCALE * p_.flatten(0, 1)
                    V = cen(least1(G, hj, V, pr))
                    if u > 0 and self.SCALE: Wn = cen(least1(G, hj, ev, pr)); ev = E(u)
            out.append(V.view((B, K) + V.shape[1:]))
        self.Jk = torch.cat(out)[None]; self.log = LG; return (self.Jk * self.wt[None, :, :, None, None, None]).sum(2)


@torch.no_grad()
def test(a):
    W = F.World(a.fold); W.nets(); g = torch.Generator(device=W.dv).manual_seed(5); fit, _ = F.pools(W); y, t, d, vt = F.draw(W, 25, g, fit); R = {}
    for nm, sc, cl in (("S1-min", 0, F.Roll), ("charge 0", 0., Pay), ("charge 1", 1., Pay), ("J", None, F.Roll)):
        me = cl(W, torch.load(F.FAM / f"fuse_{a.fold}.pt")["r"] if nm == "J" else None); me.SCALE = sc; me.TEST = 1
        for _ in range(2): torch.cuda.synchronize(); tic = time.time(); V = me.renew(y, t, d, vt); torch.cuda.synchronize()
        R[nm] = V; ca = W.cap[d, 4].view(1, -1, 1, 1); f = W.G6.f.float(); sl = lambda i, j: ((V[:, :, i] - V[:, :, j]) / ((f[j] - f[i]) * ca)).mean().item(); e = (V - R["S1-min"]).abs(); print(f"{nm:9s} against S1-min: largest {e.max():.3f} USD, mean {e.mean():.3f} | hydrogen price between tank levels 0-8, 8-24, 24-47: {sl(0, 8):.3f} {sl(8, 24):.3f} {sl(24, 47):.3f} USD/kg | {time.time() - tic:.2f} s for 25 rows, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB" + (f" | weighted mean of the charge, largest {max(x[0] for x in me.log):.4f} USD, spread {sum(x[1] for x in me.log) / len(me.log):.2f}" if getattr(me, 'log', None) else ""), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--fold", type=int, default=2); ap.add_argument("--scale", type=float, default=1.); ap.add_argument("--name", default="payC"); ap.add_argument("--part", type=int, default=25); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
    if a.cmd == "test": test(a)
    else: Pay.SCALE = a.scale; F.Roll = Pay; F.score(argparse.Namespace(cmd="score", fold=a.fold, smoke=a.smoke, where="held", arm="S", name=a.name, r=None, pay=0.0, ref=None, by="d", low=True, ages=False, calm="", batt=0, nc=17, lam=1.0, n=60, seed=0, form="", part=a.part))
