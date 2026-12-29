"""DESIGN2 section 4: extreme weather classes in TRAIN weather (never val, never test).

Daily values = means over the 24 hours of a calendar day (first 365 days of a trajectory).
  L  long lull         : at least 3 consecutive days with the daily mean of cf_wind below TH_L
  S  long sunless spell: at least 5 consecutive days with daily cf_pv below TH_S x the normal of that day of the year
                         (normal = mean over the real train years, smoothed over 31 days)
  B  both              : an L event and an S event that overlap for at least 3 days (span = union of the two)
Classes are exclusive: an L or S event that is part of a B is counted as B only.
p[class, month] = share of the days of the months m-1, m, m+1 (real train years) from which an event of that class STARTS within the next 14 days.

usage: python -m rl1.extremes            (prints the table, writes out/critic/extremes.pt)
"""
import torch

from . import params as P
from .data import load
from .store import Store

OUT = P.ROOT / "out" / "critic"
CLS = ["L", "S", "B"]
MINLEN = {"L": 3, "S": 5, "B": 3}
GRID_L = [0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15]
GRID_S = [0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60]
RATE_L, RATE_S = 3.0, 2.0          # limits are the largest grid values with at most this many events per real train year


def runs(flag, minlen):
    """flag [365] bool -> list of (start day, length) of runs of True with length >= minlen"""
    out, s = [], None
    f = flag.tolist() + [False]
    for d, v in enumerate(f):
        if v and s is None:
            s = d
        if not v and s is not None:
            if d - s >= minlen:
                out.append((s, d - s))
            s = None
    return out


def events(lw, ls):
    """lw, ls [W,365] bool -> dict class -> list of (weather index, start day, length)"""
    ev = {c: [] for c in CLS}
    for w in range(lw.shape[0]):
        Ls, Ss = runs(lw[w], MINLEN["L"]), runs(ls[w], MINLEN["S"])
        usedL, usedS = set(), set()
        for i, (a, la) in enumerate(Ls):
            for j, (b, lb) in enumerate(Ss):
                ov = min(a + la, b + lb) - max(a, b)
                if ov >= MINLEN["B"]:
                    s, e = min(a, b), max(a + la, b + lb)
                    ev["B"].append((w, s, e - s)); usedL.add(i); usedS.add(j)
        ev["L"] += [(w, a, la) for i, (a, la) in enumerate(Ls) if i not in usedL]
        ev["S"] += [(w, b, lb) for j, (b, lb) in enumerate(Ss) if j not in usedS]
    return ev


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pk = load()
    st = Store(dev, pk)
    tw = torch.nonzero(~st.w_val).flatten()
    wr = st.w_run[tw].cpu()                                   # one run per train weather
    real, year = pk["is_real"][wr], pk["source_year"][wr]
    assert not st.is_val[wr.to(dev)].any()
    assert int(year[real].max()) <= 2020, "real train weather must end in 2020"
    print(f"train weather: {len(wr)} trajectories, {int(real.sum())} real (source years {int(year[real].min())}-{int(year[real].max())}), "
          f"{int((~real).sum())} synthetic (source years {int(year[~real].min()) if (~real).any() else '-'}-{int(year[~real].max()) if (~real).any() else '-'})")
    assert bool((st.hod[wr.to(dev), 0] == 0).all()), "trajectories must start at hour 0"
    cw = st.cf_wind[wr.to(dev), :8760].reshape(-1, 365, 24).mean(2).cpu()
    pv = st.cf_pv[wr.to(dev), :8760].reshape(-1, 365, 24).mean(2).cpu()
    mon = st.month[wr.to(dev), :8760].reshape(-1, 365, 24)[:, :, 12].cpu()      # month of each day
    norm = pv[real].mean(0)
    k = 15
    ext = torch.cat([norm[-k:], norm, norm[:k]])
    norm = ext.unfold(0, 2 * k + 1, 1).mean(1)                                   # [365]
    ratio = pv / norm[None]
    nreal, nsyn = int(real.sum()), int((~real).sum())
    print("\nevents per year for a grid of limits (before B is taken out), real | synthetic")
    pick = {}
    for th in GRID_L:
        n = [sum(len(runs(cw[w] < th, 3)) for w in range(len(wr)) if bool(real[w]) == r) for r in (True, False)]
        print(f"  L: daily cf_wind < {th:.2f} for >= 3 days: {n[0] / nreal:6.2f} | {n[1] / max(nsyn, 1):6.2f}")
        if n[0] / nreal <= RATE_L:
            pick["L"] = th
    for th in GRID_S:
        n = [sum(len(runs(ratio[w] < th, 5)) for w in range(len(wr)) if bool(real[w]) == r) for r in (True, False)]
        print(f"  S: daily cf_pv < {th:.2f} x normal for >= 5 days: {n[0] / nreal:6.2f} | {n[1] / max(nsyn, 1):6.2f}")
        if n[0] / nreal <= RATE_S:
            pick["S"] = th
    thL, thS = pick.get("L", GRID_L[0]), pick.get("S", GRID_S[0])
    print(f"\nlimits chosen (largest with at most {RATE_L} L and {RATE_S} S events per real year): TH_L = {thL}, TH_S = {thS} x normal")
    ev = events(cw < thL, ratio < thS)
    bucket = lambda n: "3" if n == 3 else "4" if n == 4 else "5" if n == 5 else "6-7" if n <= 7 else "8+"
    BK = ["3", "4", "5", "6-7", "8+"]
    mname = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    start = {c: torch.zeros(len(wr), 365, dtype=torch.bool) for c in CLS}
    for c in CLS:
        for w, s, n in ev[c]:
            start[c][w, s] = True
    p_real, p_syn = torch.zeros(3, 12), torch.zeros(3, 12)
    print("\nclass | number of cases real / synthetic | per year real / synthetic | by length in days (real; synthetic)")
    for ci, c in enumerate(CLS):
        nr = sum(1 for w, s, n in ev[c] if real[w]); ns = len(ev[c]) - nr
        br = {b: sum(1 for w, s, n in ev[c] if real[w] and bucket(n) == b) for b in BK}
        bs = {b: sum(1 for w, s, n in ev[c] if not real[w] and bucket(n) == b) for b in BK}
        print(f"  {c} | {nr} / {ns} | {nr / nreal:.2f} / {ns / max(nsyn, 1):.2f} | " + ", ".join(f"{b}: {br[b]}; {bs[b]}" for b in BK))
        ext = torch.cat([start[c], start[c][:, :13]], 1).float()
        within = ext.unfold(1, 14, 1).amax(2)                                    # [W,365] an event starts in day d .. d+13
        for m in range(12):
            msk = (mon == (m - 1) % 12) | (mon == m) | (mon == (m + 1) % 12)
            p_real[ci, m] = within[real][msk[real]].mean()
            p_syn[ci, m] = within[~real][msk[~real]].mean() if nsyn else 0.0
    print("\nstarts by month of the start (real; synthetic)")
    for c in CLS:
        print(f"  {c}: " + ", ".join(f"{mname[m]} {sum(1 for w, s, n in ev[c] if real[w] and mon[w, s] == m)};{sum(1 for w, s, n in ev[c] if not real[w] and mon[w, s] == m)}" for m in range(12)))
    print("\np = probability that an event of the class starts within 14 days, by month (neighbouring months pooled)")
    for ci, c in enumerate(CLS):
        print(f"  {c} real      : " + " ".join(f"{mname[m]} {p_real[ci, m]:.3f}" for m in range(12)))
        print(f"  {c} synthetic : " + " ".join(f"{mname[m]} {p_syn[ci, m]:.3f}" for m in range(12)))
    print("  sum over the classes, real: " + " ".join(f"{mname[m]} {p_real[:, m].sum():.3f}" for m in range(12)))
    for ci, c in enumerate(CLS):
        ls = [n for w, s, n in ev[c]]
        if ls:
            mw = sum(float(cw[w, s:s + n].mean()) for w, s, n in ev[c]) / len(ls); mp = sum(float(ratio[w, s:s + n].mean()) for w, s, n in ev[c]) / len(ls)
            print(f"  {c}: mean length {sum(ls) / len(ls):.1f} days, longest {max(ls)}, mean cf_wind inside {mw:.3f}, mean PV / normal inside {mp:.2f}")
    print(f"  all days: mean cf_wind {cw.mean():.3f}; share of days with cf_wind < TH_L {(cw < thL).float().mean():.3f}, with PV < TH_S x normal {(ratio < thS).float().mean():.3f}")
    OUT.mkdir(parents=True, exist_ok=True)
    evt = {c: torch.tensor([(int(wr[w]), s, n, int(real[w])) for w, s, n in ev[c]], dtype=torch.long).reshape(-1, 4) for c in CLS}   # run row, start day, days, real
    anystart = start["L"] | start["S"] | start["B"]
    torch.save(dict(thL=thL, thS=thS, norm=norm, wr=wr, real=real, year=year, events=evt, anystart=anystart, p_real=p_real, p_syn=p_syn), OUT / "extremes.pt")
    print("written", OUT / "extremes.pt")


if __name__ == "__main__":
    main()
