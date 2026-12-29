import pandas as pd, os
P=["cost","running","shortage","unserved","coldstart"]; I=["y","plant"]
g=lambda *f: pd.concat([pd.read_csv(f"out/{x}.csv") for x in f]).set_index(I)[P].sort_index()
def net(f,m):
    d=pd.read_csv("data/lp/"+f); d=d[d.method==m].rename(columns={"year":"y"}).set_index(I).sort_index(); return pd.DataFrame(dict(cost=d.settled_usd_t,running=d.running_settled_usd_t,shortage=d.shortage_settled_usd_t,unserved=d.unserved_usd_t,coldstart=d.coldstart_usd_t))
def pr(n,a,b):
    x=(a-b).dropna(); y=x.groupby(level=0).mean(); k=y.index!=2007; s=lambda q: f"{q.cost.mean():+.2f} se {q.cost.std(ddof=1)/len(q)**.5:.2f}, first cheaper {(q.cost<0).sum()}/{len(q)}"
    print(f"{n}: rows {len(x)} {s(y)} | without 2007 {s(y[k])} | 2007 {y.cost.get(2007,float('nan')):+.1f}"); print("   parts",x.mean().round(2).to_dict(),"se",(y.std(ddof=1)/len(y)**.5).round(2).to_dict()); print("   plants",x.cost.groupby(level=1).mean().round(1).to_dict(),"years",y.cost.round(1).to_dict())
S=g("SC_f1","SC_f23","SC_f4"); m0,m4=[net("rows70_S1min_corrected.csv",m) for m in("S1min_corrected","S1min_corrected_aim8800")]; n0,n4=[net("rows70_N4_E_aim8800.csv",m) for m in("N4","N4_aim8800")]
if __name__=="__main__":
    print({n:x.mean().round(1).to_dict() for n,x in(("S1min",m0),("S1min+40",m4),("LP",S),("N4+40",n4))}); pr("S1min - LP",m0,S); pr("S1min+40 - LP (not alike)",m4,S); pr("S1min+40 - S1min",m4,m0)
    if os.path.exists("out/ye/SC_x40.csv"):
        d=g("ye/SC_x40"); S4=pd.concat([d,S[S.index.get_level_values(1)==3]]).sort_index(); print("LP+40",S4.mean().round(1).to_dict()); pr("LP+40 - LP",S4,S); pr("S1min+40 - LP+40",m4,S4); pr("N4+40 - LP+40",n4,S4)
        print("rule better on the other folds' years, per fold:",[round(float((S4-S).cost[[y not in f for y,_ in S.index]].mean()),2) for f in __import__("rolling_lp").FOLDS]); print(S4.loc[2007].round(1).to_string())
