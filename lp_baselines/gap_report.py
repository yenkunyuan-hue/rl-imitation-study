"""Gap map: cost of each method - teacher, by plant size. usage: gap_report.py LEVEL ROWS1.csv,ROWS2.csv,... (first file wins); outside14.csv marks the plants outside E's range
NETROWS: columns method, fold, year, number (0-29), settled_usd_t, unserved_usd_t, shortage_usd_t, coldstart_usd_t, level. A year in both folds is averaged first: s.e. over the 7 distinct years."""
import sys, os, numpy as np, pandas as pd
L,F=sys.argv[1:3]; o=pd.read_csv("data/lp/outside14.csv"); out=set(o.number[o.outside_training_range==1])
D=pd.read_csv("data/lp/gap_plants30.csv").set_index("number")
def rd(f):
    n=pd.read_csv(f); n=n[(n.level==L)|n.method.isin(["E","teacher"])] if "level" in n else n
    if "number" not in n: n["number"]=n.plant.map({0:0,3:1,9:2})
    return n.rename(columns=dict(settled="settled_usd_t",uns="unserved_usd_t",short="shortage_usd_t",coldc="coldstart_usd_t"))
n=pd.concat([rd(f) for f in F.split(",")]).drop_duplicates(["method","fold","year","number"]) # first file wins
n=n.rename(columns=dict(settled_usd_t="cost",unserved_usd_t="unserved",shortage_usd_t="shortage",coldstart_usd_t="cold"))[["method","fold","year","number","cost","unserved","shortage","cold"]]
for name,p in (("rolling","R_%s_f%d_x40"),("scenario","S_%s_f%d")):
    for f in (2,4):
        q=f"out/gap/{p%(L,f)}.csv"
        if os.path.exists(q): r=pd.read_csv(q).rename(columns=dict(y="year",plant="number",coldstart="cold")).assign(method=name,fold=f); n=pd.concat([n,r[n.columns]])
def tab(v): return n.pivot_table(index=["number","fold","year"],columns="method",values=v)
C=tab("cost"); U=tab("unserved"); done=C.dropna().index; C=C.loc[done]; U=U.loc[done]
print(f"{L}: {len(C)} plant-years with all methods, {C.index.unique('number').size} plants")
G=C.sub(C.teacher,axis=0).drop(columns="teacher"); nets=[m for m in G if m[0]=="J"]; J=nets[0]; G["J-LP"]=G[J]-G.scenario
yr=G.groupby(["number","year"]).mean(); m=yr.groupby("number").mean(); T=C.groupby(["number","year"]).mean().groupby("number").mean()
T["g_"+J]=m[J]; T["g_LP"]=m.scenario; T["g_roll"]=m["rolling"]; T["J-LP"]=m["J-LP"]; T["se"]=yr["J-LP"].groupby("number").agg(lambda x:x.std(ddof=1)/len(x)**.5); T["win"]=(yr["J-LP"]<0).groupby("number").sum()
T["unsJ-LP"]=(U[J]-U.scenario).groupby(level=["number","year"]).mean().groupby("number").mean(); T.insert(0,"size",D.name.reindex(T.index)); T["out"]=["*" if out and i in out else "" for i in T.index]
print(T.sort_index(key=lambda k:[(D.base[i],i) for i in k]).round(2).to_string())
def summ(ids,lab):
    print(f"\n== {lab}: {len(ids)} plants"); z=yr[yr.index.get_level_values(0).isin(ids)].groupby("year").mean()
    for c in z: v=z[c]; print(f"  {c:9s} {v.mean():+.2f} (se {v.std(ddof=1)/len(v)**.5:.2f}) lower in {(v<0).sum()}/{len(v)} years")
    for b in (0,3,9):
        i=[k for k in ids if D.base[k]==b]; g=m.loc[i]; base=m.loc[[k for k in (0,1,2) if D.base[k]==b][0]]
        print(f"  plant {b}: spread of g "+", ".join(f"{c} {g[c].max()-g[c].min():.1f}" for c in g)+" | best saving against base "+", ".join(f"{c} {base[c]-g[c].min():.1f}" for c in g if c!="J-LP"))
        for ch in ("tank","wind+PV"):
            s=[k for k in i if D.changed[k]==ch]
            if s: print(f"    {ch}: J-LP "+", ".join(f"x{D.factor_or_step[k]:g} {m['J-LP'][k]:+.2f}" for k in s)+f" (base {base['J-LP']:+.2f})")
ids=list(m.index); summ(ids,"all")
if out: summ([i for i in ids if i not in out],"inside E's range")
