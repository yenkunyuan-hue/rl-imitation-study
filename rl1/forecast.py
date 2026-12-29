"""Line A: prediction module. Standing at hour t (cf of hour t known), distribution of hours t+1..t+H, coarse to fine.

Tokens of the decoder: token 0 = mean of the whole horizon; then one token per split of a block into two halves
(H -> H/2 -> ... -> 3 h). Every token gives, for wind and for PV, a softmax over 32 bins:
  root : 32 quantile bins of the horizon mean;
  split: share of the first half in the block sum; bin 0 = share 0, bin 31 = share 1, 30 quantile bins in between.
A split token gets the mean of its own block as input (true value in training, sampled value when sampling),
so the distribution is a proper coarse-to-fine chain; a token only attends to tokens of the same or a coarser level.
Splits with a zero parent are masked in the loss.

usage:  python -m rl1.forecast train  --H 24 [--steps N] [--smoke]
        python -m rl1.forecast export --H 24 --shard 0 --nshard 4
        python -m rl1.forecast report --H 24
"""
import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import params as P
from .store import Store, PAST, block_index

NB = 32
KQ = 48          # samples per hour used for the saved quantiles
NPATH = 8
QS = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
OUT = P.ROOT / "out" / "forecast"


def split_nodes(H):
    """[(start, length, level)] of the split tokens, coarse to fine"""
    out, L, lev = [], H, 1
    while L >= 6:
        out += [(s, L, lev) for s in range(0, H, L)]
        L //= 2
        lev += 1
    return out


class Forecaster(nn.Module):
    def __init__(self, H, d=128, enc_layers=3, dec_layers=2, heads=4):
        super().__init__()
        self.H = H
        self.nodes = split_nodes(H)
        self.nt = 1 + len(self.nodes)
        level = torch.tensor([0] + [n[2] for n in self.nodes])
        self.register_buffer("level", level)
        self.register_buffer("mask", level[None, :] > level[:, None])     # True = may not attend
        self.inp = nn.Linear(6, d)
        self.pos = nn.Parameter(torch.zeros(PAST, d))
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 2 * d, 0.0, "gelu", batch_first=True, norm_first=True), enc_layers)
        self.node = nn.Parameter(torch.zeros(self.nt, d))
        self.val = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d))
        self.dec = nn.TransformerDecoder(nn.TransformerDecoderLayer(d, heads, 2 * d, 0.0, "gelu", batch_first=True, norm_first=True), dec_layers)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * NB))
        nn.init.normal_(self.pos, std=0.02); nn.init.normal_(self.node, std=0.02)
        # bin edges, filled by fit_bins
        self.register_buffer("e_root", torch.zeros(2, NB + 1))
        self.register_buffer("e_split", torch.zeros(self.nt, 2, NB - 1))   # 31 edges of the 30 inner bins, per token (row 0 unused)

    def encode(self, past):
        return self.enc(self.inp(past) + self.pos)

    def decode(self, mem, bm):
        """bm [B,nt,2]: block mean of every token's own block (row 0 ignored) -> logits [B,nt,2,NB]"""
        x = self.node + torch.cat([torch.zeros_like(bm[:, :1, :1]).expand(-1, 1, self.node.shape[1]), self.val(bm[:, 1:])], 1)
        y = self.dec(x, mem, tgt_mask=self.mask)
        return self.out(y).reshape(bm.shape[0], self.nt, 2, NB)

    # ----- targets -----
    def blocks_of(self, fut):
        """fut [B,H,2] -> root mean [B,2], per split token: parent mean [B,ns,2], share [B,ns,2], valid [B,ns,2]"""
        root = fut.mean(1)
        pm, sh, ok = [], [], []
        for s, L, _ in self.nodes:
            a = fut[:, s:s + L // 2].sum(1); b = fut[:, s + L // 2:s + L].sum(1)
            tot = a + b
            v = tot > 1e-5 * L
            pm.append(tot / L); sh.append(torch.where(v, a / tot.clamp(min=1e-9), torch.full_like(a, 0.5))); ok.append(v)
        return root, torch.stack(pm, 1), torch.stack(sh, 1), torch.stack(ok, 1)

    def bins_of(self, root, sh):
        rb = torch.stack([torch.bucketize(root[:, v].contiguous(), self.e_root[v, 1:-1].contiguous()) for v in range(2)], -1)   # [B,2]
        sb = torch.zeros_like(sh, dtype=torch.long)
        for j in range(sh.shape[1]):
            for v in range(2):
                x = sh[:, j, v].contiguous()
                inner = 1 + torch.bucketize(x, self.e_split[j + 1, v, 1:-1].contiguous())      # 1..30
                sb[:, j, v] = torch.where(x <= 1e-4, torch.zeros_like(inner), torch.where(x >= 1 - 1e-4, torch.full_like(inner, NB - 1), inner))
        return rb, sb

    def loss(self, past, fut):
        root, pm, sh, ok = self.blocks_of(fut)
        rb, sb = self.bins_of(root, sh)
        bm = torch.cat([root[:, None], pm], 1)
        lg = self.decode(self.encode(past), bm).float()
        l_root = F.cross_entropy(lg[:, 0].reshape(-1, NB), rb.reshape(-1), reduction="none").reshape(-1, 2).sum(1)
        l_sp = F.cross_entropy(lg[:, 1:].reshape(-1, NB), sb.reshape(-1), reduction="none").reshape(sh.shape) * ok
        return (l_root + l_sp.sum((1, 2))).mean()

    # ----- sampling -----
    @torch.no_grad()
    def sample(self, past, K):
        """-> 3-h block means [B,K,H/3,2]"""
        B = past.shape[0]
        mem = self.encode(past).repeat_interleave(K, 0)
        n = B * K
        bm = torch.zeros(n, self.nt, 2, device=past.device)
        mean = {}                                              # (start, length) -> [n,2]
        u = lambda: torch.rand(n, 2, device=past.device)
        for lev in range(int(self.level.max()) + 1):
            lg = self.decode(mem, bm).float()
            for j in torch.nonzero(self.level == lev).flatten().tolist():
                k = torch.distributions.Categorical(logits=lg[:, j]).sample()                  # [n,2]
                if j == 0:
                    lo = torch.stack([self.e_root[v][k[:, v]] for v in range(2)], -1)
                    hi = torch.stack([self.e_root[v][k[:, v] + 1] for v in range(2)], -1)
                    mean[(0, self.H)] = (lo + (hi - lo) * u()).clamp(0, 1)
                    continue
                s, L, _ = self.nodes[j - 1]
                kk = (k - 1).clamp(0, NB - 3)
                lo = torch.stack([self.e_split[j, v][kk[:, v]] for v in range(2)], -1)
                hi = torch.stack([self.e_split[j, v][kk[:, v] + 1] for v in range(2)], -1)
                share = lo + (hi - lo) * u()
                share = torch.where(k == 0, torch.zeros_like(share), torch.where(k == NB - 1, torch.ones_like(share), share))
                pm = mean[(s, L)]
                left = torch.minimum(torch.maximum(2 * share * pm, (2 * pm - 1).clamp(min=0)), (2 * pm).clamp(max=1))
                mean[(s, L // 2)], mean[(s + L // 2, L // 2)] = left, 2 * pm - left
            for j in torch.nonzero(self.level == lev + 1).flatten().tolist():
                s, L, _ = self.nodes[j - 1]
                bm[:, j] = mean[(s, L)]
        out = torch.stack([mean[(s, 3)] for s in range(0, self.H, 3)], 1)                       # [n,H/3,2]
        return out.reshape(B, K, self.H // 3, 2)


def all_blocks(x3):
    """3-h block means [...,H/3,2] -> all hierarchical block means [...,nb,2] in block_index order"""
    out, x = [], x3
    while True:
        out.append(x)
        if x.shape[-2] == 1:
            break
        x = x.reshape(*x.shape[:-2], x.shape[-2] // 2, 2, 2).mean(-2)
    return torch.cat(out[::-1], -2)


class Windows:
    """past / future windows per weather trajectory"""

    def __init__(self, st, H):
        self.st, self.H = st, H
        self.po = torch.arange(-PAST + 1, 1, device=st.dev)
        self.fo = torch.arange(1, H + 1, device=st.dev)

    def past(self, rows, t):
        w, p = self.st.wx(rows, t, self.po)
        hod = (self.st.hod[rows, t][:, None] + self.po[None]) * (2 * math.pi / 24)
        doy = (self.st.doy[rows, t] * (2 * math.pi / 365.25))[:, None].expand(-1, PAST)
        return torch.stack([w, p, hod.sin(), hod.cos(), doy.sin(), doy.cos()], -1)

    def fut(self, rows, t):
        w, p = self.st.wx(rows, t, self.fo)
        return torch.stack([w, p], -1)

    def rand(self, wids, B, gen):
        w = wids[torch.randint(len(wids), (B,), generator=gen, device=self.st.dev)]
        rows = self.st.w_run[w]
        t = (torch.rand(B, generator=gen, device=self.st.dev) * self.st.n[rows]).long()
        return rows, t


@torch.no_grad()
def fit_bins(model, win, wids, gen):
    roots, shares, oks = [], [], []
    for _ in range(40):
        rows, t = win.rand(wids, 16384, gen)
        r, _, sh, ok = model.blocks_of(win.fut(rows, t))
        roots.append(r); shares.append(sh); oks.append(ok)
    r, sh, ok = torch.cat(roots), torch.cat(shares), torch.cat(oks)
    q = torch.linspace(0, 1, NB + 1, device=r.device)
    for v in range(2):
        e = torch.quantile(r[:, v], q)
        e[0], e[-1] = 0.0, 1.0
        model.e_root[v] = e
    q = torch.linspace(0, 1, NB - 1, device=r.device)
    for j in range(sh.shape[1]):
        for v in range(2):
            x = sh[:, j, v][ok[:, j, v] & (sh[:, j, v] > 1e-4) & (sh[:, j, v] < 1 - 1e-4)]
            e = torch.quantile(x[:1_000_000], q) if len(x) > 100 else q.clone()
            e[0], e[-1] = 0.0, 1.0
            model.e_split[j + 1, v] = e


def train(a):
    dev = "cuda"
    torch.manual_seed(0)
    st = Store(dev)
    win = Windows(st, a.H)
    gen = torch.Generator(device=dev).manual_seed(0)
    w_tr, w_va = torch.nonzero(~st.w_val).flatten(), torch.nonzero(st.w_val).flatten()
    model = Forecaster(a.H).to(dev)
    fit_bins(model, win, w_tr, gen)
    vg = torch.Generator(device=dev).manual_seed(1)
    val = [win.rand(w_va, 4096, vg) for _ in range(6)]
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    scaler = torch.amp.GradScaler()
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"A{a.H}" + ("_smoke" if a.smoke else "")
    best, bad, t0, log = 1e9, 0, time.time(), []
    print(f"{tag}: params {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M, tokens {model.nt}, train weather years {len(w_tr)}, val {len(w_va)}", flush=True)
    for step in range(1, a.steps + 1):
        rows, t = win.rand(w_tr, a.bs, gen)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model.loss(win.past(rows, t), win.fut(rows, t))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        if step % a.eval_every == 0 or step == a.steps:
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                vl = sum(model.loss(win.past(r, tt), win.fut(r, tt)).item() for r, tt in val) / len(val)
            model.train()
            el = time.time() - t0
            log.append(dict(step=step, train=loss.item(), val=vl, sec=el))
            print(f"step {step} train {loss.item():.4f} val {vl:.4f}  {step / el:.1f} it/s  {el:.0f} s", flush=True)
            if vl < best - 1e-4:
                best, bad = vl, 0
                torch.save(dict(model=model.state_dict(), H=a.H, step=step, val=vl), OUT / f"{tag}.pt")
            else:
                bad += 1
                if bad >= a.patience:
                    print("early stop: val did not improve for", bad, "evaluations"); break
    json.dump(log, open(OUT / f"{tag}_log.json", "w"))
    print(f"done {tag}: best val {best:.4f}, {time.time() - t0:.0f} s, {step / (time.time() - t0):.2f} it/s")


def load_model(H, dev, smoke=False):
    ck = torch.load(OUT / (f"A{H}" + ("_smoke" if smoke else "") + ".pt"), map_location=dev)
    m = Forecaster(H).to(dev)
    m.load_state_dict(ck["model"])
    return m.eval()


@torch.no_grad()
def export(a):
    """quantiles and sampled paths for every hour of every weather year (train + val), uint8 (cf * 255)"""
    dev = "cuda"
    torch.manual_seed(100 + a.shard)
    st = Store(dev)
    win = Windows(st, a.H)
    model = load_model(a.H, dev, a.smoke)
    wids = torch.arange(st.W, device=dev)
    if a.smoke:
        wids = torch.cat([torch.nonzero(st.w_val).flatten(), torch.nonzero(~st.w_val).flatten()[:2]])
    wids = wids[a.shard::a.nshard]
    nb = len(block_index(a.H))
    tag = f"A{a.H}" + ("_smoke" if a.smoke else "") + f"_s{a.shard}of{a.nshard}"
    Q = np.lib.format.open_memmap(OUT / f"q_{tag}.npy", mode="w+", dtype=np.uint8, shape=(len(wids), st.T, nb, 2, 9))
    Pth = np.lib.format.open_memmap(OUT / f"paths_{tag}.npy", mode="w+", dtype=np.uint8, shape=(len(wids), st.T, NPATH, a.H // 3, 2))
    qs = QS.to(dev)
    t0, done = time.time(), 0
    for i, w in enumerate(wids.tolist()):
        row = st.w_run[w]
        n = int(st.n[row])
        for s in range(0, n, a.bs):
            t = torch.arange(s, min(n, s + a.bs), device=dev)
            rows = row.expand(len(t))
            with torch.autocast("cuda", dtype=torch.float16):
                x3 = model.sample(win.past(rows, t), KQ)                       # [B,K,H/3,2]
            q = torch.quantile(all_blocks(x3), qs, dim=1).permute(1, 2, 3, 0)    # [B,nb,2,9]
            Q[i, s:s + len(t)] = (q * 255).round().clamp(0, 255).byte().cpu().numpy()
            Pth[i, s:s + len(t)] = (x3[:, :NPATH] * 255).round().clamp(0, 255).byte().cpu().numpy()
        done += n
        if i % 20 == 0:
            el = time.time() - t0
            print(f"weather {i + 1}/{len(wids)}  {done / el:.0f} hours/s  eta {(len(wids) - i - 1) * el / (i + 1) / 60:.1f} min", flush=True)
    Q.flush(); Pth.flush()
    np.save(OUT / f"wids_{tag}.npy", wids.cpu().numpy())
    print(f"export {tag} done in {time.time() - t0:.0f} s, {done / (time.time() - t0):.0f} hours/s")


class Pred:
    """saved predictions on the GPU, indexed by run and hour"""

    def __init__(self, st, H, smoke=False, paths=False):
        tag = f"A{H}" + ("_smoke" if smoke else "")
        import re
        files = sorted(f for f in OUT.glob(f"wids_{tag}_s*of*.npy") if re.fullmatch(rf"wids_{re.escape(tag)}_s\d+of\d+\.npy", f.name))
        assert files, "no exported predictions for " + tag
        self.slot = torch.full((st.W,), -1, dtype=torch.long, device=st.dev)
        qs, ps, off = [], [], 0
        for f in files:
            w = torch.from_numpy(np.load(f)).to(st.dev)
            self.slot[w] = off + torch.arange(len(w), device=st.dev)
            off += len(w)
            qs.append(torch.from_numpy(np.load(str(f).replace("wids_", "q_"))))
            if paths:
                ps.append(torch.from_numpy(np.load(str(f).replace("wids_", "paths_"))))
        self.q = torch.cat(qs).to(st.dev)                                       # [W',T,nb,2,9] uint8
        self.p = torch.cat(ps).to(st.dev) if paths else None
        self.st = st

    def has(self, rows):
        return self.slot[self.st.wid[rows]] >= 0

    def quant(self, rows, t):
        return self.q[self.slot[self.st.wid[rows]], t].float() / 255.0          # [B,nb,2,9]

    def paths(self, rows, t):
        return self.p[self.slot[self.st.wid[rows]], t].float() / 255.0          # [B,8,H/3,2]


@torch.no_grad()
def report(a):
    """val: skill of the median against persistence and the season-and-hour average, coverage of the 10-90 % interval"""
    dev = "cuda"
    st = Store(dev)
    pred = Pred(st, a.H, a.smoke)
    blocks = block_index(a.H)
    leads = [(0, 3), (3, 3), (6, 6), (12, 12)] + ([(24, 24)] if a.H == 48 else [])
    # season-and-hour average from the train weather
    tr = st.w_run[torch.nonzero(~st.w_val).flatten()]
    clim = torch.zeros(2, 12, 24, device=dev); cnt = torch.zeros(12, 24, device=dev)
    for r in tr.tolist():
        n = int(st.n[r]); key = st.month[r, :n] * 24 + st.hod[r, :n].long()
        cnt.view(-1).scatter_add_(0, key, torch.ones(n, device=dev))
        clim[0].view(-1).scatter_add_(0, key, st.cf_wind[r, :n]); clim[1].view(-1).scatter_add_(0, key, st.cf_pv[r, :n])
    clim = clim / cnt
    res = {}
    va = st.w_run[torch.nonzero(st.w_val).flatten()]
    acc = {L: torch.zeros(2, 7, device=dev) for L in leads}
    tot = 0
    for r in va.tolist():
        n = int(st.n[r]); t = torch.arange(n, device=dev); rows = torch.full((n,), r, device=dev)
        q = pred.quant(rows, t)                                                 # [n,nb,2,9]
        for (s, L) in leads:
            offs = torch.arange(s + 1, s + L + 1, device=dev)
            w, p = st.wx(rows, t, offs)
            truth = torch.stack([w.mean(1), p.mean(1)], 0)                       # [2,n]
            qb = q[:, blocks.index((s, L))].permute(1, 2, 0)                     # [2,9,n]
            idx = (t[:, None] + offs[None]) % n
            cl = torch.stack([clim[v][st.month[r, idx], st.hod[r, idx].long()].mean(1) for v in range(2)], 0)
            back = 24 * math.ceil((s + L) / 24)
            wp, pp = st.wx(rows, t, offs - back)
            pers = torch.stack([st.cf_wind[r, :n], pp.mean(1)], 0)               # wind: value now; PV: same hours one (two) day(s) before
            pin = sum(torch.maximum(QS[k] * (truth - qb[:, k]), (QS[k] - 1) * (truth - qb[:, k])) for k in range(9)) / 9
            acc[(s, L)] += torch.stack([(qb[:, 4] - truth).abs().sum(1), (pers - truth).abs().sum(1), (cl - truth).abs().sum(1),
                                        ((truth >= qb[:, 0]) & (truth <= qb[:, 8])).float().sum(1), pin.sum(1),
                                        (qb[:, 8] - qb[:, 0]).sum(1), truth.sum(1)], 1)
        tot += n
    print(f"A{a.H} on val (real 2021-2023, {tot} hours). MAE of block-mean capacity factor; skill = 1 - MAE/MAE_reference.")
    print("persistence: wind = value of the current hour; PV = same hours of the previous day (two days for the 24-48 h block).")
    print("var   lead     MAE_model  MAE_persist  MAE_season-hour  skill_vs_persist  skill_vs_season-hour  coverage_10-90  mean_width  pinball")
    for v, name in enumerate(["wind", "pv"]):
        for (s, L) in leads:
            m = (acc[(s, L)][v] / tot).tolist()
            res[f"{name}_{s}-{s + L}"] = m
            print(f"{name:5s} {s:2d}-{s + L:2d} h  {m[0]:.4f}     {m[1]:.4f}       {m[2]:.4f}           {1 - m[0] / m[1]:+.3f}            {1 - m[0] / m[2]:+.3f}                {m[3]:.3f}         {m[5]:.3f}      {m[4]:.4f}")
    json.dump(res, open(OUT / (f"A{a.H}" + ("_smoke" if a.smoke else "") + "_report.json"), "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("--H", type=int, default=24)
    ap.add_argument("--steps", type=int, default=40000); ap.add_argument("--bs", type=int, default=0)
    ap.add_argument("--lr", type=float, default=5e-4); ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--patience", type=int, default=6); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "train":
        a.bs = a.bs or 2048
        if a.smoke:
            a.steps, a.eval_every = min(a.steps, 600), 200
        train(a)
    elif a.cmd == "export":
        a.bs = a.bs or 512
        export(a)
    else:
        report(a)
