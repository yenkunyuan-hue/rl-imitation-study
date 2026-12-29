"""Long calms and ordinary hours apart: network - scenario LP, same courses. usage: calm_split.py HOURS.npz ROWS.csv LEVEL [LPsuffix]
hour's share = cost of the hour - p x (tonnes + tank change / 195.76); p = price per tonne that reproduces the annual settlement of that plant-year,
so the parts add up to the annual settled difference exactly. Windows: calm_windows_exam70.json (weather only; a..b includes 72 h before and after)."""
import sys, json, numpy as np, pandas as pd, pairmin as q
H,F,L=sys.argv[1:4]; suf=sys.argv[4] if len(sys.argv)>4 else ""; P="data/lp/"; z=np.load(P+H); W=json.load(open(P+"calm_windows_exam70.json"))
if __name__=="__main__" and len(sys.argv)>5: print(str(W)[:1500]); sys.exit()
W=W["windows"] if isinstance(W,dict) and "windows" in W else W
rows=pd.read_csv(P+F); lp=q.g(f"ex/S_{L}{suf}"); lab=lambda x: "25" if "25" in str(x).split("-")[0] else "10"
for M,name in (("S1min",[m for m in rows.method.unique() if m.startswith("S1-min")][0]),("J",[m for m in rows.method.unique() if m.startswith("J")][0])):
    net=q.net(F,name); R=[]
    for r,(y,i) in enumerate(zip(z["year"],z["plant"])):
        y,i=int(y),int(i); s=np.load(f"out/ex/S_{L}{suf}_states/states_{y}_{i}.npz"); mask=np.zeros(8760,int); core=np.zeros(8760,bool)
        for w in W:
            if int(w["year"])==y and int(w["plant"])==i: g=25 if str(w["group"]).startswith("25") else 10; k=slice(int(w["a"]),int(w["b"])); mask[k]=np.maximum(mask[k],g)
        ca=z[M+"_cost_usd"][r].astype(float); ta=np.r_[z[M+"_tank_start_kg"][r],z[M+"_tank_kg"][r]].astype(float); ma=np.r_[0,z[M+"_tonnes_so_far"][r]].astype(float)
        cb=s["cost_usd"]; tb=s["tank_kg"]; mb=s["made_t"]; ea=np.diff(ma)+np.diff(ta)/195.76; eb=np.diff(mb)+np.diff(tb)/195.76
        D=(net.cost[(y,i)]-lp.cost[(y,i)])*8760; rest=D-(ca-cb).sum(); de=(ea-eb).sum(); short=min(ma[-1],mb[-1])<8755
        if abs(de)>.05 and 0<=-rest/de<=5300: p=-rest/de
        else: p=5000. if short else 97.
        d=(ca-cb)-p*(ea-eb); err=(d.sum()-D)/8760; u=z[M+"_unserved_MWh"][r]-s["unserved_MWh"]
        o=dict(y=y,plant=i,err=err,p=p)
        for n,k in (("calm25",mask==25),("calm10",mask==10),("ordinary",mask==0)): o|={n:d[k].sum()/8760,n+"_uns":u[k].sum()*2000/8760,n+"_h":k.sum(),n+"_unsLP":s["unserved_MWh"][k].sum()*2000/8760}
        o["check_uns"]=u.sum()*2000/8760-(net.unserved[(y,i)]-lp.unserved[(y,i)]); R.append(o)
    R=pd.DataFrame(R); R["calm"]=R.calm25+R.calm10; R["calm_uns"]=R.calm25_uns+R.calm10_uns; Y=R.groupby("y").mean()
    f=lambda v: f"{v.mean():+.2f} (se {v.std(ddof=1)/len(v)**.5:.2f}, {(v<0).sum()}/{len(v)}; without 2007 {v.drop(2007).mean():+.2f} ({v.drop(2007).std(ddof=1)/13**.5:.2f}))"
    print(f"\n{name} - scenario LP{suf} {L}: rest not explained mean {R.err.mean():+.3f} max {R.err.abs().max():.2f}; unserved check {R.check_uns.abs().max():.4f}; hours per year calm25 {R.calm25_h.mean():.0f} calm10 {R.calm10_h.mean():.0f} ordinary {R.ordinary_h.mean():.0f}")
    for n in ("calm","calm25","calm10","ordinary"): print(f"  {n:9s} total {f(Y[n])} | of it unserved {f(Y[n+'_uns'])}")
    print("  LP's own unserved: calm25 %.2f calm10 %.2f ordinary %.2f"%(R.calm25_unsLP.mean(),R.calm10_unsLP.mean(),R.ordinary_unsLP.mean())); print("  by year calm",Y.calm.round(1).to_dict(),"\n  by year ordinary",Y.ordinary.round(1).to_dict())
