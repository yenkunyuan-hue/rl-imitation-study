"""bench rows on the 25 seen plants (like the in-training val numbers) from stored val results"""
import torch
from .store import Store
from .eval2 import AOUT
st = Store("cpu"); va = torch.nonzero(st.is_val).flatten(); seen = ~st.unseen[va]
for name, f in (("value table (0c)", "b4_vtable_v2"), ("initial curve x0.5", "b4_tuned_curve_v2"), ("tank rule 10 %/1 h", "b4_tuned_rule_v2"), ("F0 as trained", "b4_F0_tb72_600_plain_x1"),
                ("F0 x1.1", "b4_F0_tb72_600_plain_x1.1"), ("D-year-fade", "b4_Dyearfade_s0_plain_x1"), ("value table, TRUE 24 h (ceiling)", "b4_vtable_true_v2"),
                ("value table, real forecasts", "b4_vtable_fc_v2"), ("value table, artificial forecasts", "b4_vtable_fc_art_v2"), ("value table, own predictor (past only)", "b4_vtable_pred_v2")):
    if not (AOUT / f"{f}.pt").exists():
        print(f"{name:34s} | not there yet"); continue
    o = torch.load(AOUT / f"{f}.pt", weights_only=False)
    g = lambda k, m: o[k].double()[m].mean().item()
    print(f"{name:34s} | all 93: {g('cost_usd_t', slice(None)):6.1f} | seen 25 plants: cost {g('cost_usd_t', seen):6.1f}, shortage {g('short_t', seen):6.1f}, unserved {g('uns_mwh', seen):6.1f}, empty h {g('empty_h', seen):6.1f}, cold {g('cold', seen):6.1f} | unseen 6: {g('cost_usd_t', ~seen):6.1f}")
