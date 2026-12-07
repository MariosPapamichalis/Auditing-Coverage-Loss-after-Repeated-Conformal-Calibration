"""Verify an upper bound permitting outcome-aware choices and arbitrary widths."""
from pathlib import Path
import json,sys
import numpy as np
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base))
from oracle_harm.sim import Simulator
from strategic_game.fit_score_upper import features,apply
s=Simulator()
phi=np.load(base/'strategic_game/score_auditor.npz')['phi']
pivot=1.982
seed=650819992
n=4000000
a=[]
for off in range(0,n,5000):
 b=s.bank(5000,seed,20,4,off);c=s.coverage[b[:,:,0]]
 d=c[:,:1]-c;_,ii,uu,vv=features(b[:,:,0],b[:,:,1],s.coverage);reject=apply(phi,ii,uu,vv);p=1-reject
 a.append(np.column_stack((reject.mean(1),(p*(d-pivot)).max(1),p.min(1))))
a=np.concatenate(a)
delta=.001
z=np.log(6/delta)
radius=np.sqrt(2*z*a.var(0,ddof=1)/n)+7*z*np.array([1,100+pivot,1])/(3*(n-1))
m=a.mean(0);assert m[0]+radius[0]<.05
res=m[1]+radius[1]
upper=pivot+res/(max(.95**20,m[2]-radius[2]) if res>0 else 1)
out=dict(upper=float(upper),means=m.tolist(),radii=radius.tolist(),size_upper=float(m[0]+radius[0]),seed=seed,n=n,pivot=pivot,delta=delta)
print(out)
(base/'strategic_game/score_upper_final.json').write_text(json.dumps(out,indent=2))
