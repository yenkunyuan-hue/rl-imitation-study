"""Batch 11, N6: N5 (two-level outlook as input) with the battery level as a state, keep-warm from the battery, and the value as a sum of three heads by cost type:
0 unserved energy + cold starts | 1 missing tonnes (tonne price x tonnes) | 2 running cost. Each head has its own target from the same on-policy sweep (rl1/bat4.py) and its own loss scale (its share of explained target differences); the decision uses the sum.
Everything else as N5: same series, plants, outlooks, 168 h, slow copy, learning rate over 8850 updates, checkpoints every 500. 16 paths per update instead of 32 (the state is four times as large).
usage: python -m rl1.n6 --fold 1 --tag c1N6 [--stop 5000] [--smoke]"""
import argparse
import copy
import math
import time

import torch
import torch.nn as nn

from . import params as P
from .bat4 import NE, NHD, Bat
from .grid import Grid, Plants
from .hist import OUT
from .qpred import window
from .store import Store
from .vnet import K, SV, VNet, step_ema

DIM = 109


class N6(VNet):
    def __init__(self, G, cmu, csd):
        super().__init__(G, cmu, csd, False, DIM); n = self.xy.shape[0]; e = torch.linspace(0, 1, NE).repeat_interleave(n)[:, None]; self.register_buffer("xe", torch.cat([self.xy.repeat(NE, 1), e, e * e, e * self.xy.repeat(NE, 1)[:, 2:3], e * self.xy.repeat(NE, 1)[:, 7:8]], 1))      # tank level, load, warm modules, price as before; battery level alone, with an empty tank, with warm modules
        self.coef = nn.Sequential(nn.LayerNorm(133 + 64), nn.Linear(133 + 64, 384), nn.GELU(), nn.Linear(384, 256), nn.GELU(), nn.Linear(256, NHD * K)); self.basis = nn.Sequential(nn.Linear(15, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, NHD * K)); nn.init.normal_(self.coef[-1].weight, std=0.02); nn.init.zeros_(self.coef[-1].bias)

    def forward(self, win, caps, ahead, both=False):
        x = torch.cat([self.enc(self.inp(win) + self.pos)[:, -1], (caps.float() - self.cmu) / self.csd, self.infut(ahead)], 1); R = len(x); C = SV * torch.einsum("rhk,ghk->rhg", self.coef(x).view(R, NHD, K), self.basis(self.xe).view(-1, NHD, K)); C = C.view((R, NHD, NE) + self.shape)
        c0 = (caps[:, 4:5].float() * self.c0).view((R, 1, 1) + self.shape); return torch.cat([C[:, :1], C[:, 1:2] + c0, C[:, 2:]], 1)


def parts(V, f, Ch, Cb):
    """V [R,3,NE,nH,NM,NA,nq] -> differences along tank (20 USD/kg), load (200 USD), warm modules (100 USD), battery (300 USD per MWh), times the root of E's loss weights"""
    dH = (f[1:] - f[:-1])[None, None, None, :, None, None, None] * Ch.view(-1, 1, 1, 1, 1, 1, 1); dE = ((P.SOC_MAX - P.SOC_MIN) / (NE - 1) * Cb).view(-1, 1, 1, 1, 1, 1, 1); d = lambda k: V.narrow(k, 1, V.shape[k] - 1) - V.narrow(k, 0, V.shape[k] - 1); return d(3) / dH / 20.0, d(4) / 200.0 * 0.02 ** 0.5, d(5) / 100.0 * 0.005 ** 0.5, d(2) / dE / 300.0 * 0.05 ** 0.5


def main():
    from .common import Plants_caps, series, train_years
    from .n5 import Outlook
    from . import vnet
    ap = argparse.ArgumentParser(); ap.add_argument("--fold", type=int, required=True); ap.add_argument("--tag", required=True); ap.add_argument("--updates", type=int, default=8850); ap.add_argument("--stop", type=int, default=5000); ap.add_argument("--B", type=int, default=16); ap.add_argument("--H", type=int, default=48); ap.add_argument("--L", type=int, default=168); ap.add_argument("--ema", type=float, default=0.99); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args(); dev = "cuda"; torch.manual_seed(0); st = Store(dev); vnet.QTAG = f"Qc{a.fold}"; ys = train_years(a.fold)
    caps = Plants_caps(st); alld = torch.unique(st.design); dmap = torch.full((int(alld.max()) + 1,), -1, device=dev); dmap[alld] = torch.arange(len(alld), device=dev); trd = dmap[torch.unique(st.design[~st.is_val])]; capf = caps.float(); G = Grid(Plants(caps), 48, joint=True); X = Bat(G); wid = torch.nonzero(~st.w_val & torch.isin(st.source_year[st.w_run], torch.tensor(ys, device=dev))).flatten(); print("trains on the source years", sorted(set(st.source_year[st.w_run[wid]].tolist())), len(wid), "series,", len(trd), "plants", flush=True)
    net = N6(G, capf[trd].mean(0), capf[trd].std(0).clamp(min=1e-6)).to(dev); ema = copy.deepcopy(net).requires_grad_(False); O = Outlook(st, wid, a.fold, ys); rw = wid[O.S.real]; enc = [p for n, p in net.named_parameters() if n.startswith(("enc", "inp", "pos"))]; rest = [p for n, p in net.named_parameters() if not n.startswith(("enc", "inp", "pos"))]; opt = torch.optim.Adam([dict(params=enc, lr=1e-4), dict(params=rest, lr=1e-3)]); base = [1e-4, 1e-3]; gen = torch.Generator(device=dev).manual_seed(0); print(f"{a.tag}: {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters, {a.B} paths x {a.L} h, states {X.shape}, {len(rw)} real series on a quarter of the paths", flush=True)
    B, L, M = a.B, a.L, a.L - 24; pw = None; acc = []; t0 = time.time(); u = 0; every = 5 if a.smoke else 50; rnd = lambda n, m: torch.randint(m, (n,), generator=gen, device=dev); sh = (B, L, NHD) + X.shape
    while u < (10 if a.smoke else a.stop):
        for g, b in zip(opt.param_groups, base): g["lr"] = b * min(1.0, (u + 1) / 100) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * u / a.updates)))
        n_ = B // 4; w = torch.cat([rw[rnd(n_, len(rw))], wid[rnd(B - n_, len(wid))]]); r = st.w_run[w]; d = trd[rnd(B, len(trd))]; ts = (torch.rand(B, generator=gen, device=dev) * st.n[r]).long(); T = (ts[:, None] + torch.arange(L, device=dev)[None]) % st.n[r][:, None]; rr = r[:, None].expand_as(T); cp = capf[d]; e_ = lambda x: x[:, None].expand((B, L) + x.shape[1:]).flatten(0, 1)
        win = window(st, rr.reshape(-1), T.reshape(-1)); ah = O(O.S.pos[e_(w)], T.reshape(-1), e_(torch.rand(B, generator=gen, device=dev)), e_(rnd(B, 8760)), e_(torch.arange(B, device=dev) < n_)); 
        with torch.no_grad(): Cd = net(win, e_(cp), ah).view(sh); J = ema(win.view(B, L, 48, 6)[:, -1], cp, ah.view(B, L, -1)[:, -1]); Y = X.sweep(d, st.cf_wind[rr, T], st.cf_pv[rr, T], Cd, J)
        q_ = torch.rand(B, M, generator=gen, device=dev).topk(a.H, 1).indices; j = (torch.arange(B, device=dev)[:, None] * L + q_).flatten(); ch, cb = [cp[:, None, q].expand(B, a.H).reshape(-1) for q in (4, 3)]; x, y = parts(net(win[j], e_(cp)[j], ah[j]), G.f, ch, cb), parts(Y.flatten(0, 1)[j], G.f, ch, cb)                # a third of the hours carries the gradient: neighbouring hours say the same, and the grids are large
        hd = (0, 2, 3, 4, 5, 6); E = torch.stack([((p - q) ** 2).mean(hd) for p, q in zip(x, y)])                       # [4 directions, 3 heads]
        with torch.no_grad(): now = torch.stack([(q - q.mean(0, keepdim=True)).pow(2).mean(hd) for q in y]).sum(0) + 1e-6; pw = now if pw is None else 0.98 * pw + 0.02 * now                       # how much the target of the head changes from hour to hour and plant to plant: its own scale
        loss = (E.sum(0) / pw).sum() * 0.3; opt.zero_grad(set_to_none=True); loss.backward(); gn = nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); u += 1; step_ema(ema, net, a, u); acc.append(torch.cat([E.sum(0) / pw, E[:, :].sum(1), pw, gn[None]]).detach())
        if u % every == 0:
            m = torch.stack(acc).mean(0).tolist(); acc = []; S = Cd.sum(2); hv = ((S[:, :, 1, 0, 0, 0, -1] - S[:, :, 1, 12, 0, 0, -1]).mean() / (G.f[12] * cp[:, 4].mean())).item(); bv = ((S[:, :, 0, 0, 0, 0, -1] - S[:, :, -1, 0, 0, 0, -1]).mean() / ((P.SOC_MAX - P.SOC_MIN) * cp[:, 3].mean())).item()
            print(f"u {u} unexplained share: unserved + starts {m[0]:.3f} tonnes {m[1]:.3f} running {m[2]:.3f} | loss tank {m[3]:.4f} load {m[4]:.4f} warm {m[5]:.4f} battery {m[6]:.4f} | scale of the heads {m[7]:.4f} {m[8]:.4f} {m[9]:.4f} |g| {m[10]:.2f} | value at price 5000: hydrogen {hv:.1f} USD/kg, battery at an empty tank {bv:.0f} USD/MWh | {(time.time() - t0) / u:.2f} s/update, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        if u % 500 == 0 or a.smoke and u == 10: torch.save(dict(model=ema.state_dict(), u=u, years=",".join(map(str, ys)), long=0, own=a.fold, two=True, bat=True), OUT / f"{a.tag}_u{u}.pt")
    print("done", u, f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
