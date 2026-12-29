"""Arm A of batch 22: the net of the gain curve A(x, z). Loss (A^ - A)^2 / se^2 (se with a floor) + cross-entropy of the first event + its hour. Five nets, each leaves out one fifth of the YEARS and stops where its loss on them is least; in play their mean decides.
usage: P15=p15wh3_b100 python -m rl1.core.train --fold 2 [--files game_...]"""
import argparse, glob, time
import torch
import torch.nn as nn
from ..p15 import PO
from .game import ZS
from .lines import O

NX = 9 + 5 + 96 + 12; I0 = ZS.index(0.)


class Net(nn.Module):
    def __init__(self, D=256, p=.2): super().__init__(); self.register_buffer("m", torch.zeros(NX)); self.register_buffer("s", torch.ones(NX)); self.register_buffer("sc", torch.ones(len(ZS))); self.f = nn.Sequential(nn.Linear(NX, D), nn.GELU(), nn.Dropout(p), nn.Linear(D, D), nn.GELU(), nn.Dropout(p), nn.Linear(D, 64), nn.GELU()); self.o = nn.Linear(64, len(ZS)); self.e = nn.Linear(64, 6)
    def forward(self, x): h = self.f(((x - self.m) / self.s).clamp(-5, 5)); A = self.o(h); A = (A - A[:, I0:I0 + 1]) * self.sc; e = self.e(h); return A, e[:, :5], e[:, 5]


def fit(a, name=None):
    fs = sorted(glob.glob(str(O / f"game_{PO.name}_{a.fold}_[0-9]{a.tag}.pt"))); Z = [torch.load(f) for f in fs]; z = {k: torch.cat([q[k] for q in Z]).cuda() for k in Z[0]}; x, A, se = z["x"].float(), z["A"], z["se"]; ys = z["year"].unique(); g = torch.randperm(len(ys), generator=torch.Generator().manual_seed(3)); grp = torch.zeros(len(x), dtype=torch.long, device="cuda")
    for j, i in enumerate(g.tolist()): grp[z["year"] == ys[i]] = j % 5
    fl = se.median(0).values.clamp(min=1.); var = se ** 2 + (.5 * fl) ** 2; sc = (A ** 2).mean(0).sqrt().clamp(min=1.); nets = []; OUT_ = torch.zeros_like(A); tic = time.time()
    for q in range(5):
        torch.manual_seed(q); tr, te = torch.nonzero(grp != q).flatten(), torch.nonzero(grp == q).flatten(); net = Net().cuda(); net.m.copy_(x[tr].mean(0)); net.s.copy_(x[tr].std(0).clamp(min=1e-3)); net.sc.copy_(sc); op = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=.05); best = (1e9, None, 0); L = []
        def loss(i): p, e, h = net(x[i]); u = ((p - A[i]) ** 2 / var[i])[:, [j for j in range(len(ZS)) if j != I0]].clamp(max=400).mean(); return u + .3 * -(z["ev"][i] * e.log_softmax(1)).sum(1).mean() + .1 * ((h - z["hour"][i] / 12) ** 2).mean(), u, p
        for s in range(3001):
            if s % 100 == 0:
                net.eval()
                with torch.no_grad(): l, u, p = loss(te)
                net.train(); L.append(u.item())
                if u < best[0]: best = (u.item(), {k: v.clone() for k, v in net.state_dict().items()}, s)
            l, _, _ = loss(tr[torch.randint(len(tr), (512,), device="cuda")]); op.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); op.step()
        net.load_state_dict(best[1]); net.eval(); nets.append({k: v.cpu() for k, v in best[1].items()})
        with torch.no_grad(): OUT_[te] = net(x[te])[0]
        print(f"net {q}: loss on its left-out years {best[0]:.3f} after {best[2]} updates (at the start {L[0]:.3f}, last {L[-1]:.3f}; A = 0 gives {(A[te] ** 2 / var[te])[:, [j for j in range(len(ZS)) if j != I0]].clamp(max=400).mean():.3f})", flush=True)
    j = OUT_.argmin(1); got = A.gather(1, j[:, None])[:, 0]; yr = torch.stack([got[z["year"] == v].mean() for v in ys]); f = lambda m: f"{got[m].mean():+.1f} USD (chosen {[round((j[m] == q).float().mean().item(), 2) for q in range(len(ZS))]})"; tk = x[:, 0]
    print(f"{PO.name} fold {a.fold}: {len(x)} nodes, {len(ys)} years. On left-out years the chosen stance changes the cost of a node by {got.mean():+.2f} +- {yr.std() / len(ys) ** .5:.2f} USD; the net expects {OUT_.min(1).values.mean():+.1f}\n   always the same z: " + ", ".join(f"{v:+.0f}: {A[:, q].mean():+.1f}" for q, v in enumerate(ZS)) + "\n   by tank " + "; ".join(f"{lo}-{hi}: {f((tk >= lo) & (tk < hi))}" for lo, hi in ((0, .05), (.05, .2), (.2, .45), (.45, .8), (.8, 1.01))) + f"\n   lines above 25 % of a tank in > 20 %: {f(z['sev'] > .2)}; else {f(z['sev'] <= .2)}", flush=True)
    torch.save(dict(nets=nets, files=fs), O / f"gamenet_{PO.name}_{a.fold}.pt")


BANDS = (.05, .2, .45, .8)


class Lean(nn.Module):
    """round 1b (29 Dec): the stance is a number between -3 and 3 USD/kg, not one of six. The gain curve of a node is the parabola through z = -2, 0, 2; the net gives z and its loss is the cost of that z"""
    def __init__(self, D=64, p=.4): super().__init__(); self.register_buffer("m", torch.zeros(NX)); self.register_buffer("s", torch.ones(NX)); self.f = nn.Sequential(nn.Linear(NX, D), nn.GELU(), nn.Dropout(p), nn.Linear(D, D), nn.GELU(), nn.Dropout(p), nn.Linear(D, 2))
    def forward(self, x): return 3 * torch.tanh(self.f(((x - self.m) / self.s).clamp(-4, 4))[:, 0] / 3)


def lean(a, steps=300):
    fs = sorted(glob.glob(str(O / f"game_{PO.name}_{a.fold}_[0-9]{a.tag}.pt"))); Z = [torch.load(f) for f in fs]; z = {k: torch.cat([q[k] for q in Z]).cuda() for k in Z[0]}; x, A = z["x"].float(), z["A"].float(); q2, q1 = (A[:, 2] + A[:, 0]) / 8, (A[:, 2] - A[:, 0]) / 4; assert ZS[0] == -2 and ZS[2] == 2; ys = z["year"].unique(); g = torch.randperm(len(ys), generator=torch.Generator().manual_seed(3)); grp = torch.zeros(len(x), dtype=torch.long, device="cuda"); nets = []; OUT_ = torch.zeros(len(x), device="cuda"); cost = lambda v, i: q2[i] * v ** 2 + q1[i] * v
    for j, i in enumerate(g.tolist()): grp[z["year"] == ys[i]] = j % 5
    for q in range(5):
        tr, te = torch.nonzero(grp != q).flatten(), torch.nonzero(grp == q).flatten(); sa = q2[tr].mean()
        for sd in range(3):
            torch.manual_seed(10 * q + sd); n = Lean().cuda(); n.m.copy_(x[tr].mean(0)); n.s.copy_(x[tr].std(0).clamp(min=1e-3)); op = torch.optim.AdamW(n.parameters(), lr=1e-3, weight_decay=.05)
            for _ in range(steps): i = tr[torch.randint(len(tr), (512,), device="cuda")]; l = cost(n(x[i]), i).mean() / sa; op.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(n.parameters(), 1.); op.step()
            n.eval(); nets.append({k: v.cpu() for k, v in n.state_dict().items()})
            with torch.no_grad(): OUT_[te] += n(x[te]) / 3
    al = torch.arange(len(x), device="cuda"); v = cost(OUT_, al); yr = torch.stack([v[z["year"] == u].mean() for u in ys]); tk = x[:, 0]
    print(f"{PO.name} fold {a.fold}: {len(x)} nodes, {len(ys)} years. On left-out years the stance changes the cost of a node by {v.mean():+.2f} +- {yr.std() / len(ys) ** .5:.2f} USD ({int((yr < 0).sum())}/{len(ys)} years); mean z {OUT_.mean():+.2f}, spread {OUT_.std():.2f}\n   by tank " + "; ".join(f"{lo}-{hi}: {v[m].mean():+.1f} (z {OUT_[m].mean():+.2f})" for lo, hi in ((0, .05), (.05, .2), (.2, .45), (.45, .8), (.8, 1.01)) for m in ((tk >= lo) & (tk < hi),)) + f"\n   deep lines (> 25 % of a tank) in > 5 % of the lines: {v[z['sev'] > .05].mean():+.1f} (z {OUT_[z['sev'] > .05].mean():+.2f}), else {v[z['sev'] <= .05].mean():+.1f} (z {OUT_[z['sev'] <= .05].mean():+.2f})", flush=True); bd = torch.bucketize(tk.contiguous(), torch.tensor(BANDS, device='cuda')); zb = [-(q1[bd == j].mean() / 2 / q2[bd == j].mean()).clamp(-3, 3).item() for j in range(5)]; print('   constant per tank band (control):', [round(v, 2) for v in zb]); torch.save(dict(lean=nets, bands=zb, files=fs), O / f"gamenet_{PO.name}_{a.fold}.pt")


if __name__ == "__main__": ap = argparse.ArgumentParser(); ap.add_argument("--fold", type=int, default=2); ap.add_argument("--tag", default=""); ap.add_argument("--onlybands", action="store_true"); ap.add_argument("--six", action="store_true"); a_ = ap.parse_args(); (fit if a_.six else lean)(a_)
