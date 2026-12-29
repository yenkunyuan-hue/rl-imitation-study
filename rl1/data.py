"""Read the MILP labels (train + val only, never test), clean them to net flows, pack to one file."""
import numpy as np
import pandas as pd
import torch

from . import params as P

FIELDS = ["cf_wind", "cf_pv", "P_avail_wind", "P_avail_pv", "P_curt", "P_uns", "P_ch", "P_dis", "E_bess",
          "P_PEM", "n_on", "n_sb", "n_up", "m_H2", "P_comp", "h_in", "h_out", "H_tank", "m_MeOH"]
T_MAX = 8784


def index():
    """Index without the test split. Nothing of split == test is ever opened."""
    idx = pd.read_csv(P.DATA / "index.csv")
    idx = idx[idx.split != "test"].reset_index(drop=True)
    assert not idx.source_year.isin([2024, 2025]).any() or (idx[idx.source_year.isin([2024, 2025])].type != "real").all()
    idx["part"] = np.where(idx.split == "val", "val",
                           np.where(idx.design_id.isin(P.HELD_OUT), "unused", "train"))
    return idx[idx.part != "unused"].reset_index(drop=True)


def clean(h):
    """Net battery and tank flows; states and cost stay identical; freed power goes to P_curt."""
    h = {k: (v.astype(np.float64) if k != "time_utc" else v) for k, v in h.items()}
    d = P.ETA_CH * h["P_ch"] - h["P_dis"] / P.ETA_DIS
    ch, dis = np.maximum(d, 0) / P.ETA_CH, P.ETA_DIS * np.maximum(-d, 0)
    net = h["h_in"] - h["h_out"]
    hin, hout = np.maximum(net, 0), np.maximum(-net, 0)
    comp = P.SP_COMP * hin
    freed = (h["P_ch"] - h["P_dis"]) - (ch - dis) + h["P_comp"] - comp
    h["burn_bess"] = (np.minimum(h["P_ch"], h["P_dis"]) > 1e-6)
    h["burn_tank"] = (np.minimum(h["h_in"], h["h_out"]) > 1e-4)
    h.update(P_ch=ch, P_dis=dis, h_in=hin, h_out=hout, P_comp=comp, P_curt=h["P_curt"] + freed)
    return h


def pack(out=None):
    idx = index()
    R = len(idx)
    D = {k: np.zeros((R, T_MAX), np.float32) for k in FIELDS}
    month = np.full((R, T_MAX), -1, np.int8)
    hod = np.zeros((R, T_MAX), np.int8)
    doy = np.zeros((R, T_MAX), np.int16)
    stats = dict(burn_bess=0, burn_tank=0, hours=0, min_curt=0.0)
    for i, row in idx.iterrows():
        z = np.load(P.DATA / "hourly" / row.npz_file, allow_pickle=False)
        h = clean({k: z[k] for k in z.files})
        n = len(h["m_MeOH"])
        assert n == row.n_hours
        for k in FIELDS:
            D[k][i, :n] = h[k]
        t = pd.DatetimeIndex(pd.to_datetime(np.asarray(h["time_utc"]).astype(str), format="%Y-%m-%dT%H"))
        month[i, :n], hod[i, :n], doy[i, :n] = t.month - 1, t.hour, t.dayofyear
        stats["burn_bess"] += int(h["burn_bess"].sum()); stats["burn_tank"] += int(h["burn_tank"].sum())
        stats["hours"] += n; stats["min_curt"] = min(stats["min_curt"], float(h["P_curt"].min()))
    pk = {k: torch.from_numpy(v) for k, v in D.items()}
    pk.update(month=torch.from_numpy(month), hod=torch.from_numpy(hod), doy=torch.from_numpy(doy),
              n_hours=torch.tensor(idx.n_hours.values, dtype=torch.long),
              design_id=torch.tensor(idx.design_id.values, dtype=torch.long),
              is_val=torch.tensor((idx.part == "val").values),
              caps=torch.tensor(idx[["C_wind_MW", "C_PV_MW", "N_PEM", "C_BESS_MWh", "C_H2_kg"]].values, dtype=torch.float64),
              fixed_usd_y=torch.tensor(idx.fixed_usd_y.values, dtype=torch.float64),
              TAC_usd=torch.tensor(idx.TAC_usd.values, dtype=torch.float64),
              shortfall_t_y=torch.tensor(idx.shortfall_t_y.values, dtype=torch.float64),
              source_year=torch.tensor(idx.source_year.values, dtype=torch.long),
              is_real=torch.tensor((idx.type == "real").values))
    pk["traj_id"] = list(idx.traj_id)
    torch.save(pk, out or (P.CACHE / "pack.pt"))
    print("packed", R, "runs; train", int((idx.part == "train").sum()), "val", int((idx.part == "val").sum()))
    print("stats", stats, "share bess burn", stats["burn_bess"] / stats["hours"], "tank", stats["burn_tank"] / stats["hours"])
    return pk


def load():
    return torch.load(P.CACHE / "pack.pt", weights_only=False)


if __name__ == "__main__":
    pk = pack()
    idx = index()
    print(idx.groupby(["part", "type"]).size())
    print(idx.columns.tolist()); print(idx.head(3).to_string()); print(idx.tail(3).to_string())
    # label facts used by the simulator design
    n = pk["n_hours"]; msk = torch.arange(T_MAX)[None] < n[:, None]
    N = pk["caps"][:, 2:3].float()
    non_f = torch.minimum(N, torch.floor(pk["P_PEM"] / 0.25 + 1e-4))
    dif = (non_f != pk["n_on"]) & msk
    print("n_on != formula share", dif.sum().item() / msk.sum().item(), "label below", ((pk["n_on"] < non_f) & msk).sum().item(),
          "label above", ((pk["n_on"] > non_f) & msk).sum().item())
    r, t = torch.nonzero(dif, as_tuple=True)
    for j in range(0, len(r), max(1, len(r) // 15)):
        a, b = r[j].item(), t[j].item()
        print(f" run {a} t {b} N {N[a].item():.0f} P {pk['P_PEM'][a,b]:.5f} n_on {pk['n_on'][a,b]:.0f} prev n_on {pk['n_on'][a,b-1]:.0f} n_sb {pk['n_sb'][a,b-1]:.0f} "
              f"curt {pk['P_curt'][a,b]:.3f} H {pk['H_tank'][a,b]:.1f}/{pk['caps'][a,4]:.0f} uns {pk['P_uns'][a,b]:.4f}")
    for k in ["P_uns", "n_up", "P_curt"]:
        print(k, "min", pk[k][msk].min().item(), "max", pk[k][msk].max().item(), "mean", pk[k][msk].mean().item())
    print("avail check", (pk["cf_wind"] * pk["caps"][:, 0:1].float() - pk["P_avail_wind"]).abs().max().item(),
          (pk["cf_pv"] * pk["caps"][:, 1:2].float() - pk["P_avail_pv"]).abs().max().item())
    print("first time rows:", [np.load(P.DATA / "hourly" / f, allow_pickle=False)["time_utc"][[0, -1]].tolist() for f in idx.npz_file.iloc[[0, 20, 200, -1]]])
    print("P_PEM in (0,0.25):", ((pk["P_PEM"] > 1e-4) & (pk["P_PEM"] < 0.25 - 1e-4) & msk).sum().item())
