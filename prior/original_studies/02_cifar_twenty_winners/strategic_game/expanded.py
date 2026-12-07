"""Sensitivity check if all five outputs per draw are publishable, keeping the honest reference fixed."""
from pathlib import Path
import sys,math,json,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from game_sample.all_candidates import AllCandidates
from strategic_game.reactive import interp
from strategic_game.fit import get_proxy
def parts(s,x,phi):
 ids=x[:,:,0];k=x[:,:,1];c=s.coverage[ids];w=s.width[ids]
 p=1-interp(phi,c,k,ids);first=w[:,:5].argmin(1);f=c[np.arange(len(x)),first]
 return c,w,p,f
def run():
 s=AllCandidates();phi=np.load(ROOT/'strategic_game/score_auditor.npz')['phi'];widthcap=2.469893
 x=s.full(25000,156781,threads=3).reshape(-1,100,2);c,w,p,f=parts(s,x,phi)
 # Mix the published auditor with an independent accept-all audit so every choice has positive pass probability.
 p=.02+.98*p;d=f[:,None]-c;best=None
 for mu in [0,.1,.25,.5,.75,1.,1.5,2.,3.,4.,6.,8.]:
  r=2.5
  for _ in range(8):
   ix=(p*(d-r)-mu*(w-widthcap)).argmax(1);ii=np.arange(len(ix)),ix
   r=np.mean(p[ii]*d[ii]-mu*(w[ii]-widthcap))/np.mean(p[ii])
  if best is None or r<best[0]:best=r,mu
 r,mu=best;n=300000;ss=[]
 for off in range(0,n,2000):
  x=s.full(2000,156782,threads=3,offset=off).reshape(-1,100,2);c,w,p,f=parts(s,x,phi);p=.02+.98*p
  mass=p.min(1);val=(p*(f[:,None]-c-r)-mu*(w-widthcap)).max(1)
  ss.append(np.stack([val,mass],axis=1))
 vals=np.concatenate(ss);m=vals.mean(0);L=np.log(2/.0005)
 # Any item lies in [-100-r-mu*100,100+r+mu*100].
 rad=np.sqrt(2*vals.var(0,ddof=1)*L/n)+7*L*np.array([200+2*abs(r)+200*mu,1])/(3*(n-1))
 gap=m[0]+rad[0];upper=r+gap/(max(.02,m[1]-rad[1]) if gap>0 else 1.)
 z=dict(n=n,comparison='any of 100',pivot=r,multiplier=mu,upper=upper,widthcap=widthcap,means=m.tolist(),radius=rad.tolist(),seed=156782,delta=.001)
 print(z);(ROOT/'strategic_game/expanded.json').write_text(json.dumps(z,indent=2))
if __name__=='__main__':run()
