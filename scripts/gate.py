"""Gate of the course files, before any cost: how often the true power lies below ALL courses, spread / error in the first hours, dead calm (cf < .02) at hour 1. Exam years, no cost.
P15=p15|p15_b000 python scripts/gate.py [export]   -> logs; with export: 17 re-picked by the 24-h deficit only -> out/share/{level}_pick24/courses17_new_{year}.npz
sets: all 256 | the 17 as used (two deficits, mean kept) | the same 17 without the shift to the mean | 65 | 17 re-picked by the 24-h deficit (mean kept) | the same without the shift | GMcf / GMLf 256 and 17"""
import sys
import numpy as np, torch
from rl1 import params as P
from rl1.common import FOLD, PL
from rl1.fuse import chosen
from rl1.outlook import OUT as OO
from rl1.p15 import HC, NMIN, World
from rl1.p15gen import NC, PO, STEP
from rl1.s1 import pick17

H = (1, 2, 3, 12, 24); A = {}


def add(name, w, s, wt, c, tw, ts, d):
    """w, s [B,K,>=24], wt [B,K]; power of the plant summed over the next h hours, as a share of capacity"""
    C = c[:, :2].sum(1); f = lambda a, b: (a * c[:, :1, None] + b * c[:, 1:2, None]) / C[:, None, None]; g = f(w[..., :24], s[..., :24]).double(); y = f(tw[:, None, :24], ts[:, None, :24])[:, 0].double(); wt = wt.double() / wt.sum(1, keepdim=True).double(); r = []
    for h in H:
        x, z = g[..., :h].mean(2), y[:, :h].mean(1); m = (x * wt).sum(1); o = x.argsort(1); q = x.gather(1, o); cu = wt.gather(1, o).cumsum(1); hi = q.gather(1, (cu >= .9 - 1e-9).double().argmax(1)[:, None])[:, 0]; lo = q.gather(1, (cu >= .1 - 1e-9).double().argmax(1)[:, None])[:, 0]
        r += [(z < q[:, 0]).double(), (z < lo).double(), (z > hi).double(), (wt * (x - m[:, None]) ** 2).sum(1), (m - z) ** 2]
    r += [((w[..., 0] < .02) * wt).sum(1), (tw[:, 0] < .02).double()]; r = torch.stack(r, 1)
    for p in range(5): k = d == p; e = A.setdefault((name, p), [0, 0]); e[0] = e[0] + r[k].sum(0); e[1] += int(k.sum())


def repick(W, y, t0, d, keep=True, full=False):
    """17 of the same 256 by the deepest shortfall within 24 h only, recipe and weights of the old files (rl1/s1.py pick17); keep: hourly mean of the 256 kept as in World.issued"""
    B, j, dv, x, c = len(y), t0 // STEP, W.dv, W.st.cf_pv, W.cap[d]; w = W.Hw[y, j].float() / 255; ix = W.Sx[y, j].long(); r = W.tr[ix // 31]; h0 = (t0[:, None, None] + 1 + 24 * torch.arange(7, device=dv) + 24 * (ix % 31 - 15)) % 8760; s3 = x[r[:, :, :3, None], (h0[:, :, :3, None] + torch.arange(24, device=dv)) % 8760].float().flatten(2)
    k, wt = pick17((w * c[:, :1, None] + s3 * c[:, 1:2, None])[..., :24], NMIN); wt = wt.float().expand(B, -1); f = lambda v: v.gather(1, k[..., None].expand(-1, -1, v.shape[2])); a, b = f(w), f(s3)
    if full: w4 = W.Dw[y, j].float()[:, :, 3:] / 255; s4 = W.cum[1][ix[:, :, 3:] // 31, h0[:, :, 3:] + 24]; a, b, w = torch.cat([a, f(w4)], 2), torch.cat([b, f(s4)], 2), torch.cat([w, w4], 2)
    if keep:
        for _ in range(2): a = (a + w.mean(1, keepdim=True) - (a * wt[..., None]).sum(1, keepdim=True)).clamp(0, 1)
    return a, b, wt


def unshifted(W, y, t0, d):
    """the 17 as used, before they are moved to the mean of the 256"""
    w, s, wt = chosen(W, y, t0, d, -17); a, b, _ = chosen(W, y, t0, d, 256); i = ((s[:, :, None, :24] - b[:, None, :, :24]).abs().sum(3)); q = (w[:, :, None] - a[:, None]); q = (q - q.mean(3, keepdim=True)).abs().mean(3) + 1e3 * i; k = q.argmin(2); return a.gather(1, k[..., None].expand(-1, -1, 72)), s, wt


@torch.no_grad()
def main():
    ex = "export" in sys.argv; old = "GMLf" if PO.name.endswith("b000") else "GMcf"; share = P.ROOT / "out" / "share" / f"{PO.name}_pick24"; share.mkdir(exist_ok=True); T0 = torch.arange(0, 8760 - 27, STEP, device="cuda")
    for k in FOLD:
        W = World(k); dv = W.dv; pt = torch.tensor(PL, device=dv); Z = torch.load(OO / f"courses_{old}_{k}.pt")
        for i, yy in enumerate(FOLD[k]):
            iy = len(W.train) + i; O = [[], [], []]
            for T in T0.split(24):
                n = len(T); y = torch.full((5 * n,), iy, device=dv); t = T.repeat_interleave(5); q = torch.arange(5, device=dv).repeat(n); d = pt.repeat(n); c = W.cap[d]; tw, ts = W.truth(y, t, 24); go = lambda nm, v: add(nm, v[0], v[1], v[2], c, tw, ts, q)
                go("256 all", chosen(W, y, t, d, 256)); go("17 as used", chosen(W, y, t, d, 17)); go("17 as used, mean not kept", unshifted(W, y, t, d)); go("65", chosen(W, y, t, d, 64)); go("17 by 24 h", repick(W, y, t, d)); go("17 by 24 h, mean not kept", repick(W, y, t, d, False))
                a, b = [Z[yy][m][(T // STEP).cpu()].to(dv).float().repeat_interleave(5, 0) / 255 for m in (0, 1)]; go(old + " 256", (a, b, torch.ones(5 * n, NC, device=dv))); kk, wt = pick17((a * c[:, :1, None] + b * c[:, 1:2, None])[..., :24], NMIN); g = lambda v: v.gather(1, kk[..., None].expand(-1, -1, 72)); go(old + " 17", (g(a), g(b), wt.expand(5 * n, -1)))
            if ex:
                for T in torch.arange(0, 8760, STEP, device=dv).split(24): n = len(T); [o.append(v.view((n, 5) + v.shape[1:]).cpu()) for o, v in zip(O, repick(W, torch.full((5 * n,), iy, device=dv), T.repeat_interleave(5), pt.repeat(n), True, True))]
                w, s, wt = [torch.cat(o) for o in O]; f8 = lambda x: (x * 250).round().byte().numpy(); np.savez_compressed(share / f"courses17_new_{yy}.npz", wind=f8(w[..., :72]), sun=f8(s[..., :72]), wind_day4_7=f8(w[..., 72:]), sun_day4_7=f8(s[..., 72:]), weight=wt.float().numpy(), issue_hour=np.arange(0, 8760, STEP), lead_hours=np.arange(1, 73), plants=np.array(PL), scale=250, axes=np.array(["renewal", "plant", "course", "lead"]))
        del W, Z; torch.cuda.empty_cache(); print("fold", k, "done", flush=True)
    names = list(dict.fromkeys(n for n, _ in A))
    for ttl, ps in (("plant 0", [0]), ("five plants", range(5))):
        print(f"\n{PO.name}, 14 exam years, {ttl}\n{'':28s} truth below all courses, %           | below 10 % line, %  | above 90 % line, % | spread / error           | error 1 h, 24 h | dead calm h 1, courses / truth %\n{'hours':28s} " + " ".join(f"{h:5d}" for h in H) + "       |     1     3    24    |     1     3    24  | " + " ".join(f"{h:4d}" for h in H))
        for n in names: v = sum(A[n, p][0] for p in ps) / sum(A[n, p][1] for p in ps); e = v[:-2].view(len(H), 5); r = (e[:, 3] / e[:, 4]).sqrt(); f = lambda x: " ".join(f"{100 * u:5.1f}" for u in x.tolist()); print(f"{n:28s} {f(e[:, 0])}       | {f(e[[0, 2, 4], 1])}    | {f(e[[0, 2, 4], 2])}  | " + " ".join(f"{u:4.2f}" for u in r.tolist()) + f" | {e[0, 4] ** .5:.3f} {e[4, 4] ** .5:.3f} | {100 * v[-2]:.1f} / {100 * v[-1]:.1f}", flush=True)


main()
