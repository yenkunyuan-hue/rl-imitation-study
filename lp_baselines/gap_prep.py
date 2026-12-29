"""Batch 23 inputs for the LP programs. usage: gap_prep.py b100|b000
work/gap/L_fF/fc/fYEAR.npz (real weather w, p; mean of the 256 as M / sunM, same layout as clean_mean.py), work/gap/L_fF/c/courses17_gap_YEAR_KEY.npz (KEY = baseplant_factor), work/gap/designs.csv (design_id = number 0-29)."""
import sys, os, io, glob, tarfile, numpy as np, pandas as pd
from multiprocessing import Pool
L=sys.argv[1]; P="data/lp/"; E=[24,30,36,42,48,60,72]
d=pd.read_csv(P+"gap_plants30.csv"); fac=np.where(d.changed=="wind+PV",d.factor_or_step,1.); D=pd.DataFrame(dict(design_id=d.number,C_wind_MW=d.wind_MW,C_PV_MW=d.pv_MW,N_PEM=d.modules,C_BESS_MWh=d.battery_MWh,C_H2_kg=d.tank_kg,name=d.name if False else d["name"],base=d.base,course=[f"{b}_{f:g}" for b,f in zip(d.base,fac)])); os.makedirs("work/gap",exist_ok=True); D.to_csv("work/gap/designs.csv",index=False)
def fc(out,w,p,mw,ms):
    R={}; r=np.arange(8760)
    for a,b,m in (("M",w,mw),("sunM",p,ms)):
        m=m.astype(float)/250; X=np.full((8760,34),np.nan,"f4"); X[:,0]=b; X[:,1:24]=m[:,:23]
        for k,(s,e) in enumerate(zip(E[:-1],E[1:])): X[:,24+k]=m[:,s:e].mean(1)
        R[a]=X
    np.savez(out,w=w.astype(float),p=p.astype(float),**R)
def one(a):
    F,y,b=a; t=tarfile.open(f"{P}gap_{L}_fold{F}_{y}_plant{b}.tar"); H=[]
    for h in (1,2): H.append(dict(np.load(io.BytesIO(t.extractfile(next(m for m in t.getmembers() if m.name.endswith(f"_h{h}.npz"))).read()))))
    z={k:np.concatenate([H[0][k],H[1][k]]) for k in ("wind","sun","weight","mean_wind","mean_sun","issue_hour")}; assert (z["issue_hour"]==np.arange(8760)).all() and int(H[0]["plant"])==b
    for j,f in enumerate(H[0]["wind_pv_factor"]): np.savez(f"work/gap/{L}_f{F}/c/courses17_gap_{y}_{b}_{f:g}.npz",plants=[0],issue_hour=z["issue_hour"],**{k:z[k][:,j:j+1] for k in ("wind","sun","weight","mean_wind","mean_sun")})
    W=np.load(f"{P}gap_real_weather_fold{F}.npz"); q=list(W["years"]).index(y); w,p=W["wind"][q],W["sun"][q]
    if b==0: fc(f"work/gap/{L}_f{F}/fc/f{y}.npz",w,p,z["mean_wind"][:,1],z["mean_sun"][:,1])
    m=z["mean_wind"][:,1]/250.; le=np.array([1,3,6,24]); u=np.arange(8700); return F,y,b,(((m[u][:,le-1]-w[u[:,None]+le])**2).mean(0)**.5).round(3).tolist(),float(abs(z["weight"].sum(2)-1).max()),all((z["mean_wind"][:,j]==z["mean_wind"][:,1]).all() for j in (0,2))
if __name__=="__main__":
    J=[]
    for F in (2,4):
        for s in ("fc","c"): os.makedirs(f"work/gap/{L}_f{F}/{s}",exist_ok=True)
        W=np.load(f"{P}gap_real_weather_fold{F}.npz"); J+=[(F,int(y),b) for y in W["withheld"] for b in (0,3,9)]; t=tarfile.open(f"{P}gap_{L}_training_means.tar")
        for y in W["training"]:
            z=np.load(io.BytesIO(t.extractfile(next(m for m in t.getmembers() if m.name.endswith(f"_fold{F}_{y}.npz"))).read())); q=list(W["years"]).index(y); assert (z["issue_hour"]==np.arange(8760)).all(); fc(f"work/gap/{L}_f{F}/fc/f{y}.npz",W["wind"][q],W["sun"][q],z["mean_wind"],z["mean_sun"])
    with Pool(4) as p:
        for r in p.imap(one,J): print(*r,flush=True)
