import torch
O="out/realplant/middle_1234_"; X={n:torch.load(O+f+".pt") for n,f in (("R0","R0"),("R1b","R1b"),("tied","R1b_tied"))}; b=X["R0"]; y=b["year"].long()+10000*b["fold"].long(); d=b["plant"].long()
for a,c in (("R0","tied"),("tied","R1b")):
    for ps in ((0,3,9,15,24),(0,3,24),(9,15)): p=torch.isin(d,torch.tensor(ps)); g=torch.stack([(X[a]["settled"]-X[c]["settled"])[p&(y==u)].mean() for u in torch.unique(y)]); print(a,"-",c,ps,f"{g.mean():+.2f} +- {g.std()/len(g)**.5:.2f} ({int((g>0).sum())}/{len(g)})")
