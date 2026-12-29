"""Plant parameters, read from the dataset's params.json and used as written."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "RL1_MILP_dataset"
CACHE = ROOT / "cache"
_P = json.loads((DATA / "params.json").read_text(encoding="utf-8"))
_c, _o = _P["case"], _P["operating"]

M_PEM = _c["M_PEM_MW"]                    # MW per module
C_UNS = _c["c_unserved"]                  # USD/MWh
D_MEOH = _c["D_MeOH_kgph"]                # kg/h
F_SB = _o["f_sb_PEM"]
SP_MEOH = _o["SP_MeOH"] / 1000.0          # MW per kg/h
LOSS = _o["loss_BESS"]
ETA_CH, ETA_DIS = _o["eta_ch"], _o["eta_dis"]
SOC_MIN, SOC_MAX, C_RATE = _o["soc_min"], _o["soc_max"], _o["c_rate"]
F_MIN_PEM = _o["f_min_PEM"]
GAMMA = _o["gamma_H2"]                    # kg H2 per kg MeOH
SP_COMP = _o["SP_comp"] / 1000.0          # MW per kg/h
M_MIN = _o["f_min_MeOH"] * _c["kappa"] * D_MEOH   # 250
M_MAX = _c["kappa"] * D_MEOH                      # 1250
RAMP = _o["ramp_MeOH"] * M_MAX                    # 625
C_H2O = _o["c_water_H2"]                  # USD/kg H2
C_CO2 = _o["c_CO2_feed"] * _o["gamma_CO2"] / 1000.0   # USD/kg MeOH
C_TIE = _o["c_tiebreak_PEM"]              # USD/MWh
C_COLD = _o["c_cold_start_PEM"] * M_PEM   # USD per module cold start
C_SHORT = _o["c_short_MeOH"]              # USD/t
PEM_A = _P["pem_curve_segments"]["slope_kg_per_MWh"]
PEM_B = _P["pem_curve_segments"]["intercept_kg_per_h_per_MW_on"]
P_MOD_MIN = F_MIN_PEM * M_PEM             # 0.25 MW
N_MAX = 13                                # largest N_PEM among the 31 designs
HELD_OUT = (2, 10, 13, 20, 25, 30)
