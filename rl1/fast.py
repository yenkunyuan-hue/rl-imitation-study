"""Same numbers as Grid.follow, with fewer and larger steps on the card. The action of an hour is chosen with C (known before the sweep), so
the choice can be made for many hours at once (`plan`); only booking the value along the path has to go hour by hour, and that is one look-up (`walk`).
`sweep` = the target loop of rl1/vnet.py. `hours` / `least`: the best action along the course itself (V chooses and books), for the ceiling test.
check: python -m rl1.fast"""
import time

import torch

from . import params as P
from .grid import NA, NM, hour


def hours(G, d, w, s):
    """everything of the hour that does not depend on a value; w, s [B]"""
    c = G.pl.caps[d].float(); B = len(d); N = c[:, 2]; v5 = lambda x: x.view(-1, 1, 1, 1, 1); H = G.f[None] * c[:, 4:5]; A = G.fa[None] * N[:, None]; h = hour(G.pl, d, w, s, H, G.m[None].expand(B, NM), ncap=A)
    i, fh = G.idx(h["H1"], v5(c[:, 4])); mi = torch.arange(NM, device=G.dev).view(1, 1, -1, 1, 1); x = ((h["n"] + h["nsb"]) / v5(N)).float().clamp(0, 1) * (NA - 1); j = x.floor().clamp(max=NA - 2).long(); sh = i.shape
    cold = P.C_COLD * (h["n"][..., None] - A.view(B, 1, 1, 1, 1, NA)).clamp(min=0)                                              # [B,nH,NM,J,E,ia]
    f = lambda y: y.expand(sh).flatten(3); k = (i * NM + mi) * NA + j; return dict(k=f(k), fh=f(fh), fa=f(x - j), cost=f(h["cost"]) - (0.0), cold=cold.expand(sh + (NA,)).flatten(3, 4), bad=f(h["uns"] > 1e-3), J=sh[3], E=sh[4])


def look(G, V, k, fh, fa):
    """V [B,nH,NM,NA,nq], k [B,...] corner, -> [B,...,nq]"""
    B = V.shape[0]; W = V.reshape(-1, V.shape[-1]); s = NM * NA; q = k + (torch.arange(B, device=G.dev) * (G.nH * s)).view((-1,) + (1,) * (k.dim() - 1)); fa, fh = fa[..., None], fh[..., None]
    return (W[q] * (1 - fa) + W[q + 1] * fa) * (1 - fh) + (W[q + s] * (1 - fa) + W[q + s + 1] * fa) * fh


def choose(G, h, V):
    """-> index [B,nH,im,ia,nq] of the chosen action in NM x K, K = J x E; same order of comparison as Grid.follow"""
    X = look(G, V, h["k"], h["fh"], h["fa"]) + h["cost"][..., None] - (G.m / 1000.0).view(1, 1, -1, 1, 1) * G.q; B, nH, _, K, nq = X.shape; J, E = h["J"], h["E"]; out = torch.empty(B, nH, NM, NA, nq, dtype=torch.long, device=G.dev); val = torch.empty(B, nH, NM, NA, nq, device=G.dev); pm = torch.arange(NM, device=G.dev).view(1, 1, -1, 1) * K; ok = G.ok[None, None, :, :, None]
    for ia in range(NA):
        e = (torch.arange(J, device=G.dev)[:, None] * E + torch.tensor([0, 1, 2 + ia], device=G.dev)).flatten(); Q = X[:, :, :, e] + h["cold"][:, :, :, e, ia][..., None]; v1, k1 = torch.where(h["bad"][:, :, :, e][..., None], torch.full_like(Q, 1e12), Q).min(3); v2, k2 = Q.min(3); a1, a2 = pm + e[k1], pm + e[k2]
        w, k = torch.where(ok, v1[:, :, None], torch.full_like(v1[:, :, None], 1e30)).min(3); a = a1.gather(2, k); f2, b2 = v2[:, :, G.mlo], a2[:, :, G.mlo]; u = w <= f2; out[:, :, :, ia] = torch.where(u, a, b2); val[:, :, :, ia] = torch.where(u, w, f2)
    return out, val


def plan(G, d, w, s, C):
    """the policy C in the hours of the batch: where every state goes and what it costs"""
    h = hours(G, d, w, s); a, _ = choose(G, h, C); B, nH = a.shape[:2]; K = h["k"].shape[3]; f = a.reshape(B, nH, -1); g = lambda y: y.flatten(2).gather(2, f).view(a.shape); ia = torch.arange(NA, device=G.dev).view(1, 1, 1, -1, 1).expand_as(a)
    cold = h["cold"].flatten(2, 3).flatten(2).gather(2, (a * NA + ia).reshape(B, nH, -1)).view(a.shape); m = (G.m / 1000.0)[a // K]; iq = torch.arange(G.nq, device=G.dev)
    return dict(k=g(h["k"]) * G.nq + iq, fh=g(h["fh"]), fa=g(h["fa"]), c=g(h["cost"]) - m * G.q + cold)


def walk(G, p, V):
    """V [B,grid] after the hour -> before the hour, under the plan"""
    B = V.shape[0]; W = V.reshape(-1); s = NM * NA * G.nq; q = p["k"] + (torch.arange(B, device=G.dev) * (G.nH * s)).view(-1, 1, 1, 1, 1); fa, fh = p["fa"], p["fh"]
    return (W[q] * (1 - fa) + W[q + G.nq] * fa) * (1 - fh) + (W[q + s] * (1 - fa) + W[q + s + G.nq] * fa) * fh + p["c"]


def least(G, h, V): return choose(G, h, V)[1]


def least1(G, h, V, price):
    """as `least` for ONE tonne price per row, all warm states at once: V [B,nH,NM,NA] after the hour, price [B] -> before the hour"""
    X = look(G, V[..., None], h["k"], h["fh"], h["fa"])[..., 0] + h["cost"] - (G.m / 1000.0).view(1, 1, -1, 1) * price.view(-1, 1, 1, 1); J, E = h["J"], h["E"]; ia = torch.arange(NA, device=G.dev); j = torch.arange(J, device=G.dev)[:, None, None] * E; e = (j + torch.stack([ia * 0, ia * 0 + 1, ia + 2])[None]).flatten(0, 1)          # [3J, NA]
    Q = X[:, :, :, e] + h["cold"][:, :, :, e, ia[None].expand_as(e)]; v2 = Q.amin(3); v1 = torch.where(h["bad"][:, :, :, e], torch.full_like(Q, 1e12), Q).amin(3); w = torch.where(G.ok[None, None, :, :, None], v1[:, :, None], torch.full_like(v1[:, :, None], 1e30)).amin(3); return torch.minimum(w, v2[:, :, G.mlo])


@torch.no_grad()
def sweep(G, d, W, S, C, J, chunk=12):
    """targets of vnet: W, S [B,L], C [B,L,grid] detached, J [B,grid] value after the last hour -> Y [B,L,grid]"""
    B, L = W.shape; Y = torch.empty_like(C); r = d[:, None].expand(B, chunk)
    for b in range(L, 0, -chunk):
        a = max(0, b - chunk); n = b - a; p = plan(G, r[:, :n].reshape(-1), W[:, a:b].reshape(-1), S[:, a:b].reshape(-1), C[:, a:b].flatten(0, 1)); p = {k: v.view((B, n) + v.shape[1:]) for k, v in p.items()}
        for t in range(n - 1, -1, -1): Y[:, a + t] = J; J = walk(G, {k: v[:, t] for k, v in p.items()}, J); J = J - J[:, :1, :1, :1]
    return Y


def main():
    from .common import Plants_caps, netval
    from .grid import Grid, Plants
    from .store import Store
    st = Store("cuda"); G = Grid(Plants(Plants_caps(st)), 48, joint=True); val, _ = netval(st, G, "c1E_u4500", 1); g = torch.Generator(device="cuda").manual_seed(0); B, L = 8, 168; w = st.w_run[torch.randint(st.W, (B,), generator=g, device="cuda")]; d = torch.randint(25, (B,), generator=g, device="cuda"); t0 = torch.randint(8000, (B,), generator=g, device="cuda")
    with torch.no_grad():
        T = (t0[:, None] + torch.arange(L, device="cuda")) % st.n[w][:, None]; W, S = st.cf_wind[w[:, None], T], st.cf_pv[w[:, None], T]; C = torch.stack([val(w, d, T[:, t]) for t in range(L)], 1); J0 = C[:, -1] + 50 * torch.randn_like(C[:, -1])
        for rep in range(2):
            torch.cuda.synchronize(); a = time.time(); Y = torch.empty_like(C); J = J0
            for t in range(L - 1, -1, -1): Y[:, t] = J; J = G.follow(d, W[:, t], S[:, t], C[:, t], J); J = J - J[:, :1, :1, :1]
            torch.cuda.synchronize(); b = time.time(); Z = sweep(G, d, W, S, C, J0); torch.cuda.synchronize(); c = time.time(); e = (Y - Z).abs(); print(f"old {b - a:.2f} s, new {c - b:.2f} s | largest difference {e.max():.4g} USD, mean {e.mean():.3g}, share of entries off by more than 1 USD {(e > 1).float().mean():.2e}, spread of the values {Y.std():.4g}", flush=True)
        V = J0; o = G.follow(d, W[:, 5], S[:, 5], V, V); n = least(G, hours(G, d, W[:, 5], S[:, 5]), V); print("best along the course: largest difference", (o - n).abs().max().item(), "peak GB", torch.cuda.max_memory_allocated() / 1e9)
        for B in (32,):
            r = lambda x: x.repeat((4,) + (1,) * (x.dim() - 1)); C2, W2, S2, d2, J2 = r(C), r(W), r(S), r(d), r(J0); torch.cuda.synchronize(); a = time.time(); J = J2
            for t in range(L - 1, -1, -1): J = G.follow(d2, W2[:, t], S2[:, t], C2[:, t], J); J = J - J[:, :1, :1, :1]
            torch.cuda.synchronize(); b = time.time()
            for ch in (6, 12, 24): torch.cuda.reset_peak_memory_stats(); q = time.time(); sweep(G, d2, W2, S2, C2, J2, ch); torch.cuda.synchronize(); print(f"32 paths: old {b - a:.2f} s, new with {ch} hours at once {time.time() - q:.2f} s, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
