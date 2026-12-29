"""The uncertainty test: all methods at four forecast levels, paired; then calms and ordinary hours apart (calm_split.py)."""
import pandas as pd, numpy as np, pairmin as q
LV=["b100","m06","m12","b000"]; T=q.net("rows70_teacher_v2exam.csv","foresight_ruleB1"); s=lambda y: f"{y.mean():+.2f} ({y.std(ddof=1)/len(y)**.5:.2f}) {(y<0).sum()}/{len(y)}"; yr=lambda x: x.groupby(level=0).mean(); M={}
for l in LV:
    F=f"rows70_w3exam_{l}.csv"; d=pd.read_csv("data/lp/"+F); m=-d.tank_end_minus_start_kg/195.76; S0=(8760-d.made_t).clip(lower=0); S1=(8760-d.made_t+m).clip(lower=0)
    st=d.running_usd_t+d.unserved_usd_t+d.coldstart_usd_t+(5000*S1+97*(m-(S1-S0)))/8760; print(l,"settlement recomputed, max diff %.4f"%abs(st-d.settled_usd_t).max(),list(d.method.unique()))
    N={k:q.net(F,[n for n in d.method.unique() if n.startswith(p)][0]) for k,p in(("J","J"),("S1min","S1-min"),("E","E"))}
    M[l]={**N,"LP":q.g(f"ex/S_w3{l}"),"LP+rule":q.g(f"ex/S_w3{l}_C.3x6"),"rolling":q.g(f"ex/R_w3{l}_0.8_1_x40"),"teacher":T}
print("\ntotal cost"); print(pd.DataFrame({l:{k:x.cost.mean() for k,x in M[l].items()} for l in LV}).round(2).to_string())
print("\nunserved / shortage"); print(pd.DataFrame({l:{k:f"{x.unserved.mean():.1f} / {x.shortage.mean():.1f}" for k,x in M[l].items()} for l in LV}).to_string())
for a,b in(("J","LP"),("S1min","LP"),("J","LP+rule"),("S1min","LP+rule"),("J","S1min"),("E","LP"),("LP","rolling"),("LP+rule","LP"),("J","teacher")):
    print(f"\n{a} - {b}")
    for l in LV:
        x=M[l][a]-M[l][b]; y=yr(x.cost); pl=lambda ps: s(yr(x.cost[[p in ps for _,p in x.index]])); print(f"  {l} {s(y)} | no 2007 {s(y.drop(2007))} | 0,3,24 {pl((0,3,24))} | 9,15 {pl((9,15))} | parts {x.mean().round(2).drop(['cost','running']).tolist()}")
for a in("J","S1min"):
    for b in("LP","LP+rule"):
        A=pd.DataFrame({l:yr((M[l][a]-M[l][b]).cost) for l in LV}); print(a,b,"mean of four levels",s(A.mean(1)),"no 2007",s(A.drop(2007).mean(1)),"| b000 - b100",s(A.b000-A.b100))
