"""Step 6 check (evaluation only): how often the state inputs leave their 1-99 % training range in closed loop;
B0 and B24 evaluated again with the state token clipped to that range; where the unserved energy arises."""
import torch
from . import params as P
from .store import Store
from .policy import Batcher, load_policy, pools
from .closed import PolicyActor, evaluate, summary, EOUT

NAMES = ["battery fill", "tank fill", "prev m_MeOH", "n_on/N", "n_sb/N", "r", "required rate rest of month", "month left", "cf_wind", "cf_pv",
         "wind power/PEM", "pv power/PEM", "sin hour", "cos hour", "sin day", "cos day"]
dev = "cuda"
st = Store(dev)
tr, va_seen, va_un = pools(st)
va = torch.nonzero(st.is_val).flatten()
bt0 = Batcher(st, 0)
g = torch.Generator(device=dev).manual_seed(3)
sf = torch.cat([bt0.obs(*bt0.rand(tr, 50000, g))[1] for _ in range(10)])
q = torch.quantile(sf[:200000], torch.tensor([0.0, 0.01, 0.99, 1.0], device=dev), dim=0)
lo, hi = q[1], q[2]
print("training range of the state inputs (label states, 500k samples): min / 1 % / 99 % / max")
for i, n in enumerate(NAMES[:12]):
    print(f"  {n:28s} {sf[:, i].min().item():7.3f} {lo[i].item():7.3f} {hi[i].item():7.3f} {sf[:, i].max().item():7.3f}")
lab = torch.load(EOUT / "label.pt", weights_only=False)
caps = st.caps[va].cpu()
for tag, fut in (("B0", "none"), ("B24", "true")):
    pol = load_policy(tag, dev).eval()
    for clip in (False, True):
        act = PolicyActor(pol, Batcher(st, pol.H), fut)
        z = torch.zeros(16, device=dev)
        act.stat = dict(lo=lo, hi=hi, below=z.clone(), above=z.clone(), n=0)
        if clip:
            c_lo, c_hi = lo.clone(), hi.clone()
            c_lo[12:], c_hi[12:] = -2, 2          # calendar untouched
            act.clip = (c_lo, c_hi)
        o = evaluate(st, act, va, series=True)
        name = f"{tag}_{fut}" + ("_clip" if clip else "")
        if clip:
            torch.save(o, EOUT / f"{name}.pt")
        print("\n" + summary(o, name + (" (state inputs clipped to the 1-99 % training range)" if clip else "")))
        if clip:
            continue
        s = act.stat
        print(f"{name}: share of closed-loop hours with a state input outside the 1-99 % training range (below / above); by construction 1 % / 1 % on the labels")
        for i, n in enumerate(NAMES[:12]):
            print(f"  {n:28s} below {s['below'][i].item() / s['n']:.4f}  above {s['above'][i].item() / s['n']:.4f}")
        # where does the unserved energy arise
        S = o["series"]; R = len(va)
        last = st.n[va].cpu() - 1
        prev = lambda k, first: torch.cat([first[:, None], S[k][:, :-1]], 1)
        H0 = prev("H_tank", st.H_tank[va, st.n[va] - 1].cpu()); m0 = prev("m_MeOH", st.m_MeOH[va, st.n[va] - 1].cpu())
        u, m, H1, sup = S["P_uns"], S["m_MeOH"], S["H_tank"], S["supply"]
        hot = u > 1e-6
        tot = u.sum().item()
        ramp = hot & (m > P.M_MIN + 1.0)
        empty = hot & ~ramp & (H1 < 1.0)
        other = hot & ~ramp & ~empty
        f = lambda msk: (u * msk).sum().item() / tot
        print(f"{name}: unserved {tot / R:.1f} MWh per run-year in {hot.float().mean().item():.3%} of hours ({hot.sum().item() / R:.0f} h/y).")
        print(f"  (a) methanol still above its lowest load because of the ramp limit (previous hour > 875 kg/h): {f(ramp):.1%} of the energy, {ramp.sum().item() / R:.0f} h/y, mean previous load {m0[ramp].mean().item():.0f} kg/h")
        print(f"  (b) methanol at 250 kg/h and tank empty at the end of the hour (electrolyser must make the hydrogen now): {f(empty):.1%}, {empty.sum().item() / R:.0f} h/y")
        print(f"  (c) methanol at 250 kg/h, tank not empty (not even synthesis + standby power available): {f(other):.1%}, {other.sum().item() / R:.0f} h/y")
        print(f"  in these hours: mean wind+PV {sup[hot].mean().item():.2f} MW, mean tank fill at the start {(H0 / caps[:, 4:5])[hot].mean().item():.3f}, "
              f"tank below 2 % at the start in {((H0 / caps[:, 4:5])[hot] < 0.02).float().mean().item():.1%}, standby power share of the unserved energy {(0.05 * S['n_sb'] * hot).sum().item() / tot:.1%}")
        Hl = torch.cat([st.H_tank[va, st.n[va] - 1].cpu()[:, None], lab["series"]["H_tank"][:, :-1]], 1)
        print(f"  label replay in the SAME hours: mean tank fill {(Hl / caps[:, 4:5])[hot].mean().item():.3f}, unserved {(lab['series']['P_uns'] * hot).sum().item() / R:.1f} MWh/y, methanol load {lab['series']['m_MeOH'][hot].mean().item():.0f} kg/h (policy {m[hot].mean().item():.0f})")
        print(f"  hours per year with the tank below 2 %: policy {((S['H_tank'] / caps[:, 4:5]) < 0.02).float().sum().item() / R:.0f}, label replay {((lab['series']['H_tank'] / caps[:, 4:5]) < 0.02).float().sum().item() / R:.0f}")
        print(f"  mean methanol load in the 48 h before an unserved hour: policy vs label replay:", end=" ")
        idx = torch.nonzero(hot)
        idx = idx[idx[:, 1] >= 48][::50]
        if len(idx):
            w = torch.stack([m[i, t - 48:t].mean() for i, t in idx.tolist()]).mean().item(); wl = torch.stack([lab["series"]["m_MeOH"][i, t - 48:t].mean() for i, t in idx.tolist()]).mean().item()
            print(f"{w:.0f} vs {wl:.0f} kg/h")
