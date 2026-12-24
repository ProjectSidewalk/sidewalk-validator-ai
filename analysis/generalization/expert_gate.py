"""Agree votes of base in unseen cities, scored by existing expert votes only (raw counts): python expert_gate.py <folds.csv> <runs> <votes.pkl>"""
import sys
import pandas as pd,numpy as np
from final import build,TYPES
from gate import priors,votes_for
from live_votes import wilson
d=pd.read_csv(sys.argv[1]); d=d[~d.sealed]; d['r']=d.e.where(d.e.notna(),d.y).astype(int); gp,cp=priors(pd.read_pickle(sys.argv[3])); O=[]
for f in range(5):
    h,v=build(d,sys.argv[2],{'base':'base'},f'city{f}',[42])
    for t in TYPES:
        k=h[h.label_type==t].copy(); vv=v['base'][v['base'].label_type==t]; k['m']=votes_for(vv.z.to_numpy(),vv.y.to_numpy(int),k.base.to_numpy(),gp[t])[0]; O.append(k)
o=pd.concat(O); m=o[o.m]; m=m.assign(us=m.city.str.contains(r'-(?:al|az|ca|co|dc|il|in|mi|mn|nc|nj|ny|oh|or|pa|sc|tx|va|wa)$'))
for t in TYPES:
    e=o[(o.label_type==t)&o.e.notna()]
    for nm,g in (('all',m),('US',m[m.us]),('other',m[~m.us])):
        q=g[(g.label_type==t)&g.e.notna()]; k,n=int((q.e==0).sum()),len(q); print(t,nm,k,n,round(k/max(n,1),3),np.round(wilson(k/max(n,1),n),3),'cities',q.city.nunique(),'| all expert rows correct share',round((e.e==0).mean(),3))
    w=m[(m.label_type==t)&(m.e==1)]; print('   wrong tops',w.city.value_counts().head(3).to_dict())
