"""Batch 13 B2: learned value C at the end of each of the 17 fixed courses, for the scenario LP (A4).
For every renewal (3 h), plant and course: C after hour t + e, e = 24, 25, 26 leads, with the course's own last 48 h as past (E), and N5's outlook moved on as in S1N.
Written for 11 tank levels x warm share 0 / .5 / 1 x tonne price 0, 1000 .. 5000 USD/t at load 750 kg/h, value minus the value at the empty tank, all modules warm.
C is linear in 64 coefficients, so the table is stored as mean + coefficients x components (principal components of the wanted part, scaled per kg), rank chosen so that the slope is exact to `TOL`.
usage: python -m rl1.cfile --fold k --ck c1E_u3500 [--gen GMcf]"""
import argparse, time
import numpy as np, torch
from . import params as P
from .common import ALL, FOLD, PL, Plants_caps, hours, series, train_years
from .grid import Grid, Plants
from .hist import OUT
from .qpred import window_of
from .s1 import OO, STEP, pick17, shifted
from .store import Store
LEV = [0, 5, 9, 14, 19, 24, 28, 33, 38, 42, 47]; ENDS = (24, 25, 26); RK = 14


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--fold", type=int, required=True); ap.add_argument("--ck", required=True); ap.add_argument("--gen", default="GMcf"); a = ap.parse_args()
    from .vnet import SV, VNet
    st = Store("cuda"); dv = st.dev; k = a.fold; G = Grid(Plants(Plants_caps(st)), 48, joint=True); ck = torch.load(OUT / f"{a.ck}.pt", map_location=dv); two = bool(ck.get("two")); assert not ck.get("long") and not ck.get("seven") and (two or not ck.get("own")); net = VNet(G, ck["model"]["cmu"], ck["model"]["csd"], False, 109 if two else 0).to(dv); net.load_state_dict(ck["model"]); net.eval(); assert not set(int(y) for y in ck["years"].split(",")) & set(FOLD[k])
    cap = G.pl.caps.float(); pt = torch.tensor(PL, device=dv); need = P.SP_MEOH * P.M_MIN + 0.052 * P.GAMMA * P.M_MIN; L = 24 + STEP - 1; name = "N5" if two else "E"
    if two:
        from .n5 import Outlook
        O = Outlook(st, st.wid[torch.cat([series(st, y) for y in ALL])], k, train_years(k), seed=1)
        def own(r, t): tt = hours(r, t); p = O.S.pos[st.wid[r]]; return O(p, tt, torch.full((len(r),), 0.5, device=dv), torch.zeros_like(tt), O.S.real[p])
    # the wanted part of the grid, load 750 half way between 625 and 875
    cut = lambda V: (0.5 * (V[..., 2, :, :] + V[..., 3, :, :]))[..., LEV, :, :][..., [0, 2, 4], :]           # [..., 48, 6, 5, 6] -> [..., 11, 3, 6]
    B0 = net.basis(net.xy).T.view((-1,) + G.shape) * SV; B0 = cut(B0); B0 = (B0 - B0[:, :1, 2:3]).reshape(len(B0), -1); c0 = cut(net.c0.view(G.shape)); c0 = (c0 - c0[:1, 2:3]).reshape(-1)
    fl = G.f[LEV]
    def coef(win, cp, ah):
        x = [net.enc(net.inp(win) + net.pos)[:, -1], (cp - net.cmu) / net.csd]
        if two: x.append(net.infut(ah))
        return net.coef(torch.cat(x, 1))
    Z = torch.load(OO / f"courses_{a.gen}_{k}.pt"); T = torch.arange(0, 8760, STEP); comp = {}; tic = time.time()
    for y in FOLD[k]:
        r0 = series(st, y)[:1]; r = r0.repeat(5); n = st.n[r]; c = cap[pt]; ix = lambda p, q: torch.arange(p, q, device=dv)[None] % n[:, None]; out = []
        for i, t in enumerate(T.tolist()):
            w, s = [x[i].to(dv).float()[None].expand(5, -1, -1)[..., :L] / 255 for x in Z[y]]; q, wt = pick17(w * c[:, :1, None] + s * c[:, 1:2, None], need); w, s = [x.gather(1, q[..., None].expand(-1, -1, L)) for x in (w, s)]
            pw, ps = [x[r[:, None], ix(t - 46, t + 1)].float()[:, None].expand(-1, 17, -1) for x in (st.cf_wind, st.cf_pv)]; W, S = torch.cat([pw, w], 2), torch.cat([ps, s], 2); e = torch.tensor(ENDS, device=dv)
            wi = torch.stack([W[..., j - 1:j + 47] for j in ENDS], 2).flatten(0, 2); si = torch.stack([S[..., j - 1:j + 47] for j in ENDS], 2).flatten(0, 2)              # last hour = lead j
            hh = [x[r[:, None], (t + e)[None] % n[:, None]][:, None].expand(-1, 17, -1).flatten() for x in (st.hod, st.doy)]; cp = c[:, None, None].expand(-1, 17, 3, 5).flatten(0, 2); ah = None
            if two:
                z = Z[y][0][i].to(dv).float()[None] / 255; f = shifted((own(r[:1], t) + 1) / 3, z.mean(1), torch.quantile(z, torch.tensor([.1, .9], device=dv), dim=1).permute(1, 2, 0), L) * 3 - 1; ah = f[:, e - 1][:, None].expand(5, 17, 3, -1).flatten(0, 2)
            out.append(coef(window_of(wi, si, *hh), cp, ah).view(5, 17, 3, -1))
            if t == 24 * 30:                                                                                                       # the full network says the same
                g = torch.arange(0, len(cp), 7, device=dv); V = cut(net(window_of(wi, si, *hh)[g], cp[g], *([ah[g]] if two else []))); V = (V - V[:, :1, 2:3]).flatten(1); d = (coef(window_of(wi, si, *hh), cp, ah)[g] @ B0 + cp[g, 4:5] * c0 - V).abs().max().item(); print(f"{y}: short way against the full network, largest difference {d:.2f} USD of {V.abs().max().item():.0f}", flush=True)
        X = torch.stack(out).float(); D = X.flatten(0, 3)                                                                          # [N,64]
        if not comp:                                                                                                               # components from the first year of the fold, one basis per fold
            m = D.mean(0); M = (D - m)[:: max(1, len(D) // 200000)] @ B0; U, sv, Vh = torch.linalg.svd(M.T @ M / len(M)); C_ = Vh[:RK]; comp.update(m=m @ B0, C=C_, sv=sv)
        A = (D - m) @ (B0 @ comp["C"].T); H = cap[pt, 4]; ch = H[None, :, None, None].expand(X.shape[:4]).flatten(); j = torch.arange(0, len(D), 97, device=dv); tr = D[j] @ B0; ap_ = comp["m"] + A[j] @ comp["C"]; sl = lambda v: (v.view(-1, 11, 3, 6)[:, 1:] - v.view(-1, 11, 3, 6)[:, :-1]) / ((fl[1:] - fl[:-1])[None, :, None, None] * ch[j].view(-1, 1, 1, 1)); full = tr + ch[j][:, None] * c0; dl = (sl(tr) - sl(ap_)).abs()
        sc = A.abs().amax(0) / 32767; q = (A / sc).round().short().view(X.shape[:4] + (RK,)).cpu().numpy(); f = OO / f"value_{name}_{a.gen}_{y}.npz"
        sF = sl(full)[..., 1, 5]; print(f"{y}: rank {RK}, slope error USD/kg mean {dl.mean():.4f}, 99.9 % {dl.flatten()[::11].quantile(0.999):.3f}, largest {dl.max():.3f} | slope at price 5000, half warm, by tank level {[round(v, 1) for v in (-sF).mean(0).tolist()]}, spread over all {[round(v, 1) for v in sF.std(0).tolist()]} | warm all minus none, tank half {(full.view(-1, 11, 3, 6)[:, 5, 2, 5] - full.view(-1, 11, 3, 6)[:, 5, 0, 5]).mean():.0f} USD | {time.time() - tic:.0f} s", flush=True)
        np.savez_compressed(f, coef=q, scale=sc.cpu().numpy(), mean=comp["m"].view(11, 3, 6).cpu().numpy(), comp=comp["C"].view(RK, 11, 3, 6).cpu().numpy(), start_per_kg=c0.view(11, 3, 6).cpu().numpy(), tank_kg=H.cpu().numpy(), tank_share=fl.cpu().numpy(), warm_share=np.array([0, .5, 1.]), price=G.q.cpu().numpy(), lead_end=np.array(ENDS), issue_hour=T.numpy(), plants=np.array(PL), axes=np.array(["renewal", "plant", "course", "lead_end", "component"]), checkpoint=np.array(a.ck)); print(f.name, q.shape, f"{f.stat().st_size / 2 ** 20:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
