"""Everything the trainings need, on the GPU: labels, weather, calendar, month bookkeeping. Cyclic time indexing (mod n_hours)."""
import math
import torch

from . import params as P
from .data import load

PAST = 48
PLAN = 24
D0 = (31.70327757955618, 14.196660010784656, 11.0, 0.9978731141640504, 8525.673518264017)  # design 0


def block_index(H):
    """hierarchical blocks over a horizon of H hours: (start, length) from coarse to fine, down to 3 h"""
    out, L = [], H
    while L >= 3:
        out += [(s, L) for s in range(0, H, L)]
        L //= 2
    return out


class Store:
    def __init__(self, dev, pk=None):
        pk = pk or load()
        self.dev = dev
        f = lambda k: pk[k].to(dev)
        self.n = f("n_hours")                       # [R]
        self.R = len(self.n)
        self.caps = f("caps").float()               # [R,5]
        self.caps64 = f("caps")
        self.is_val = f("is_val")
        self.source_year, self.is_real = f("source_year"), f("is_real")
        self.design = f("design_id")
        held = torch.tensor(P.HELD_OUT, device=dev)
        self.unseen = (self.design[:, None] == held[None]).any(1)
        self.fixed = f("fixed_usd_y")
        for k in ["cf_wind", "cf_pv", "P_PEM", "m_MeOH", "P_ch", "P_dis", "n_sb", "n_on", "E_bess", "H_tank", "P_uns"]:
            setattr(self, k, f(k))
        self.month, self.hod, self.doy = f("month").long(), f("hod").float(), f("doy").float()
        T = self.cf_wind.shape[1]
        self.T = T
        valid = torch.arange(T, device=dev)[None] < self.n[:, None]
        # weather ids: runs of one trajectory share the weather
        ids = {}
        self.wid = torch.tensor([ids.setdefault(t, len(ids)) for t in pk["traj_id"]], device=dev)
        self.W = len(ids)
        first = torch.zeros(self.W, dtype=torch.long, device=dev)
        first[self.wid.flip(0)] = torch.arange(self.R - 1, -1, -1, device=dev)
        self.w_run = first                          # a run that carries weather w
        self.w_val = self.is_val[first]
        # label actions [R,T,4] in sim units and normalised [0,1]
        N, Cb = self.caps[:, 2:3], self.caps[:, 3:4]
        self.act = torch.stack([self.P_PEM / (P.M_PEM * N), self.m_MeOH, (self.P_ch - self.P_dis) / (P.C_RATE * Cb), self.n_sb / N], -1)
        # months: requirement r per run and month, production so far, hours left
        mo = self.month.clamp(min=0)
        oh = torch.zeros(self.R, 12, device=dev)
        hrs = oh.clone().scatter_add_(1, mo, valid.float())
        prod = oh.clone().scatter_add_(1, mo, self.m_MeOH / 1000.0 * valid)
        mean = prod / hrs
        short_y = (self.n.float() * P.D_MEOH / 1000.0 - prod.sum(1)).clamp(min=0)
        self.r_label = torch.where((short_y[:, None] > 1.0) & (mean < 1.0), torch.ones_like(mean), mean)   # [R,12]
        self.m_hours = hrs
        start = torch.cat([torch.zeros(self.R, 1, device=dev), hrs.cumsum(1)[:, :-1]], 1).long()
        self.m_start = start
        t = torch.arange(T, device=dev)[None].expand(self.R, T)
        self.h_in_month = (t - start.gather(1, mo)).float()                 # hours of the month before t
        self.m_len = hrs.gather(1, mo)
        cs = torch.cumsum(self.m_MeOH / 1000.0 * valid, 1)
        cs0 = torch.cat([torch.zeros(self.R, 1, device=dev), cs], 1)
        self.prod_before = cs0[:, :-1] - cs0.gather(1, start.gather(1, mo))  # label production in the month before t
        self.r_hour = self.r_label.gather(1, mo)

    # ---------- gathers ----------
    def wx(self, rows, t, offs):
        """cf_wind, cf_pv at hours t+offs (cyclic). rows [B], t [B], offs [K] -> [B,K] each"""
        idx = (t[:, None] + offs[None]) % self.n[rows][:, None]
        return self.cf_wind[rows[:, None], idx], self.cf_pv[rows[:, None], idx]

    def cal(self, rows, t):
        h, d = self.hod[rows, t], self.doy[rows, t]
        a, b = 2 * math.pi * h / 24.0, 2 * math.pi * d / 365.25
        return torch.stack([a.sin(), a.cos(), b.sin(), b.cos()], -1)

    def true_blocks(self, rows, t, H):
        """true means of the hierarchical blocks over hours t+1..t+H: [B,nb,2]"""
        offs = torch.arange(1, H + 1, device=self.dev)
        w, p = self.wx(rows, t, offs)
        x = torch.stack([w, p], -1)                 # [B,H,2]
        out, L = [], H
        while L >= 3:
            out.append(x.reshape(len(rows), H // L, L, 2).mean(2))
            L //= 2
        return torch.cat(out, 1)
