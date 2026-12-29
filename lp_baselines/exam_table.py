"""The one exam: paired table per level. Settings fixed before the exam: scenario LP 24 h without / with C.3x6; rolling LP 0.8, and with the calm rule C.3x6 (0.8) in folds 1 and 3, C.5x6 (1) in folds 2 and 4.
usage: exam_table.py LEVEL [NAME=network.csv ...]   LP: battery free in the plan; networks and teacher: battery by rule, minimum load only"""
import sys, os, pandas as pd, pairmin as q
from rolling_lp import FOLDS
L=sys.argv[1]; g=lambda n: q.g(f"ex/{n}"); a,b=g(f"R_{L}_0.8_1_C.3x6_x40"),g(f"R_{L}_1_1_C.5x6_x40"); w=lambda x,k: x[[y in FOLDS[k] for y,_ in x.index]]
T={"rolling LP":g(f"R_{L}_0.8_1_x40"),"rolling LP + rule":pd.concat([w(a,0),w(b,1),w(a,2),w(b,3)]).sort_index()}
for n,f in (("scenario LP",f"S_{L}"),("scenario LP + rule",f"S_{L}_C.3x6")):
    if os.path.exists(f"out/ex/{f}.done"): T[n]=g(f)
N={}
for x in sys.argv[2:]: n,f=x.split("="); d=pd.read_csv("data/lp/"+f); assert d.method.nunique()==1; N[n]=q.net(f,d.method.iloc[0])
for n,x in {**T,**N}.items(): assert len(x)==70,(n,len(x)); print(f"{n:20s}",x.mean().round(2).to_dict())
for n,x in N.items():
    for m,y in T.items(): q.pr(f"{n} - {m}",x,y)
if "scenario LP" in T:
    q.pr("scenario LP - rolling LP",T["scenario LP"],T["rolling LP"])
    if "scenario LP + rule" in T: q.pr("scenario rule - none",T["scenario LP + rule"],T["scenario LP"])
