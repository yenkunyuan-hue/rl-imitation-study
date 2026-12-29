"""Year-end rule: target 8760 / +20 / +40 t, chosen per fold on the other folds' years; and +40 for all"""
import pandas as pd, os
from rolling_lp import FOLDS
P=["cost","running","shortage","unserved","coldstart"]; I=["y","plant"]; g=lambda f: pd.read_csv(f).set_index(I)[P].sort_index()
def pr(n,x): y=x.groupby(level=0).mean(); print(f"  {n}: {x.cost.mean():.2f} se {y.cost.std(ddof=1)/len(y)**.5:.2f}, cheaper {(y.cost<0).sum()}/{len(y)}", x.mean().round(2).to_dict())
def go(name,sets):
    """sets: {label: {x: frame}}"""
    al={(l,x):d for l,s in sets.items() for x,d in s.items()}; print(name,{f"{l} +{x}":round(d.cost.mean(),2) for (l,x),d in al.items()})
    ch=lambda ks: pd.concat([al[k][[y in f for y,_ in al[k].index]] for f in FOLDS for k in [min(ks,key=lambda k: al[k].cost[[y not in f for y,_ in al[k].index]].mean())]]).sort_index()
    pick=[min(al,key=lambda k: al[k].cost[[y not in f for y,_ in al[k].index]].mean()) for f in FOLDS]; print("  chosen",pick); a=ch(list(al)); b=ch([k for k in al if k[1]==0]); c=ch([k for k in al if k[1]==40]); print("  per fold",round(a.cost.mean(),2),"| +0",round(b.cost.mean(),2),"| +40",round(c.cost.mean(),2)); pr("chosen - none",a-b); pr("+40 - none",c-b); return a,b,c
R=lambda c: {x:g(f"out/F_{c}_p2.csv" if x==0 else f"out/ye/F_{c}_x{x}.csv") for x in(0,20,40)}
if __name__=="__main__":
    go("rolling M",{c:R("M_24_0.1_"+c+"_1") for c in("1","0.8")}); go("rolling M + calm rule",{c:R("M_24_0.1_"+c) for c in("1_1_C.5x6","0.8_1_C.3x6")})
    if os.path.exists("out/ye/SC_x20.csv"):
        b=pd.concat([g(f"out/SC_f{k}.csv") for k in("1","23","4")]).sort_index(); s={0:b}
        for x in(20,40): d=g(f"out/ye/SC_x{x}.csv"); s[x]=pd.concat([d,b[b.index.get_level_values(1)==3]]).sort_index()     # plant 3 is never affected
        go("scenario LP",{"":s})
