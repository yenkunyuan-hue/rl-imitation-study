"""Batch 28: the grid of the value network with finer tank levels near the full tank, for training only. The network is a function of the level, so it is saved with the usual 48 levels."""
import torch
from ..grid import Grid


class Fine(Grid):
    def __init__(self, pl, nH, cut=.8, k=4, joint=True):
        super().__init__(pl, nH, joint=joint); f = self.f.double(); i0 = int((f < cut).sum()) - 1; top = f[i0:]; u = torch.arange(k, device=self.dev, dtype=f.dtype) / k
        self.f = torch.cat([f[:i0], (top[:-1, None] + (top[1:] - top[:-1])[:, None] * u).flatten(), top[-1:]]).float(); self.nH = len(self.f); self.shape = (self.nH,) + self.shape[1:]; n = self.nH
        self.wi = torch.ones(n - 1, device=self.dev); self.wi[i0:] = 1 / k; self.wl = torch.ones(n, device=self.dev); self.wl[i0 + 1:] = 1 / k; self.wi, self.wl = self.wi / self.wi.mean(), self.wl / self.wl.mean(); self.i0 = i0          # weights that give the top its old share of the loss

    def idx(self, H1, Ch):
        x = (H1 / Ch).to(self.f.dtype).clamp(0, 1); i = (torch.searchsorted(self.f, x.contiguous(), right=True) - 1).clamp(0, self.nH - 2); f0, f1 = self.f[i], self.f[i + 1]; return i, ((x - f0) / (f1 - f0)).clamp(0, 1)
