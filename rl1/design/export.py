"""Batch 24, small files for the LP side (S1): python -m rl1.design.export -> out/share/design/: mean wind and sun of the 256 courses per year (every hour an issue), real weather, the lists of years"""
import hashlib, json, torch
import numpy as np
from .. import params as P
from ..common import FOLD
from ..fuse import chosen
from .world import Sel
from .years import DONOR, HALF, SEL, SIX
from ..gapmap.wide import years
O = P.ROOT / "out" / "share" / "design"; O.mkdir(parents=True, exist_ok=True); L = []


def save(n, **o): np.savez_compressed(O / n, **o); z = np.load(O / n); assert all((z[q] == np.asarray(v)).all() for q, v in o.items()); L.append(n)


with torch.no_grad():
    W = Sel(2); dv, st = W.dv, W.st; f8 = lambda x: (x * 250).round().byte().cpu().numpy(); T = torch.arange(8760, device=dv); r = torch.stack([W.row[W.years.index(y)] for y in SEL])
    save("d24_real_weather.npz", wind=st.cf_wind[r, :8760].float().cpu().numpy(), sun=st.cf_pv[r, :8760].float().cpu().numpy(), years=np.array(SEL))
    for y in SEL: i = W.years.index(y); q = [chosen(W, torch.full((len(t),), i, device=dv), t, torch.zeros(len(t), dtype=torch.long, device=dv), 256) for t in T.split(64)]; save(f"d24_means_{y}.npz", mean_wind=f8(torch.cat([v[0][..., :24].mean(1) for v in q])), mean_sun=f8(torch.cat([v[1][..., :24].mean(1) for v in q])), issue_hour=np.arange(8760), lead_hours=np.arange(1, 25), scale=250)
(O / "d24_years.json").write_text(json.dumps(dict(selection=SEL, half_fold2=HALF[2], half_fold4=HALF[4], S1_S2_fold2=dict(deep_calm=SIX[2][0], windy=SIX[2][1], ordinary=SIX[2][2]), S1_S2_fold4=dict(deep_calm=SIX[4][0], windy=SIX[4][1], ordinary=SIX[4][2]), sun_donors=DONOR, training_years_fold2=years(2) + [2001, 2003, 2004], training_years_fold4=years(4) + [2001, 2003, 2004], Ew_training_fold2=years(2), Ew_training_fold4=years(4), exam_fold={str(k): v for k, v in FOLD.items()}, note="the fold of a year says whose Ew plays it; training years of the LP price table = those of batch 23 (files means_w3_b100_fold{2,4}_{year}.npz), sun days of the 18 years from 2001-2004 only"), indent=1)); L.append("d24_years.json")
c = (P.ROOT / "out" / "design" / "plants.csv").read_text(); (O / "d24_plants128.csv").write_text(c); L.append("d24_plants128.csv"); (O / "d24_sums.txt").write_text("\n".join(f"{n} {(O / n).stat().st_size} {hashlib.sha256((O / n).read_bytes()).hexdigest()}" for n in L) + "\n"); print(len(L), "files", sum((O / n).stat().st_size for n in L) / 1e6, "MB")
