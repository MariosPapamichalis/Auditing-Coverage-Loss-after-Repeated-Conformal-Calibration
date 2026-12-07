"""Auditor-aware two-candidate selector and affine lower certificate for every audit."""
from pathlib import Path
import sys,itertools,json,math,argparse
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from oracle_harm.sim import Simulator
from strategic_game.fit_score import get_proxy,apply

def plane(g,h,d,e,x,y):
 # x,y denote two pass probabilities. Return an affine minorant of the true
 # selected signed excess, tight when possible at the supplied anchor.
 sw=np.abs(g)>np.abs(h)
 gs=np.where(sw,h,g);gl=np.where(sw,g,h)
 A=np.where(sw,e,d);B=np.where(sw,d,e);X=np.where(sw,y,x);Y=np.where(sw,x,y)
 t=np.minimum(1.,np.abs(gs)/np.maximum(1e-99,np.abs(gl)))
 pos=gs>=0
 xx=[0.,1.,0.,1.,1.]; yy=[0.,0.,1.,1.,t]
 vals=[0.,np.where(pos,A,0.),np.where(pos,B,0.),np.where(pos,B,A),np.minimum(A,t*B)]
 vals[3]=np.where(t>=1.-1e-12,np.minimum(A,B),vals[3])
 c=np.minimum(0,np.minimum(A,B)); u=np.zeros(len(c));v=u.copy();best=c.copy()
 for i,j,k in itertools.combinations(range(5),3):
  den=(xx[j]-xx[i])*(yy[k]-yy[i])-(xx[k]-xx[i])*(yy[j]-yy[i])
  ok=np.abs(den)>1e-8;den=np.where(ok,den,1.)
  a=((vals[j]-vals[i])*(yy[k]-yy[i])-(vals[k]-vals[i])*(yy[j]-yy[i]))/den
  b=((xx[j]-xx[i])*(vals[k]-vals[i])-(xx[k]-xx[i])*(vals[j]-vals[i]))/den
  k0=vals[i]-a*xx[i]-b*yy[i]
  for X0,Y0,Z in zip(xx,yy,vals):ok=ok&(k0+a*X0+b*Y0<=Z+1e-9)
  score=k0+a*X+b*Y
  use=ok&(np.abs(a)<=8)&(np.abs(b)<=8)&(score>best)
  c=np.where(use,k0,c);u=np.where(use,a,u);v=np.where(use,b,v);best=np.maximum(best,np.where(use,score,-np.inf))
 # For opposite signs the same arm always wins (a zero pass has zero payoff).
 same=pos==(gl>=0)
 c=np.where(same,c,0.)-1e-7
 U=np.where(same,u,np.where(pos,A,0.));V=np.where(same,v,np.where(pos,0.,B))
 # High positive arm with zero probability can tie when both pass probabilities
 # are zero, which leaves both payoffs zero.
 return c,np.where(sw,V,U),np.where(sw,U,V)

def interp(phi,c,rank,ids):
 u=np.clip((c-80)*3,0,50.9999);v=np.clip((rank.astype(float)-592)*.5,0,38.9999)
 i=(u.astype(int)*40+v.astype(int)+(ids.astype(int)//2000)*2080).astype(int)
 return apply(phi,i,u%1,v%1)
def knapsack(p,m,alpha):
 # p and m are sample sums. The finite optimum dual multiplier at the current pivot.
 use=p>0; order=np.argsort(-(m[use]/p[use]));P=p[use][order];M=m[use][order]
 i=np.searchsorted(np.cumsum(P),alpha*p.sum()); return max(0.,M[i]/P[i])
def run(args):
 s=Simulator();est=get_proxy();z=np.load(ROOT/'strategic_game/shadow_score.npz');shadow=z['phi'];rp=float(z['pivot'])
 anchor=np.load(ROOT/'strategic_game/score_auditor.npz')['phi']
 n=args.n;beta=args.lam;ss=np.zeros(5);ss2=np.zeros(5)
 Q=np.zeros(341*10000);P=Q.copy()
 rng=np.random.default_rng(args.seed+325511)
 for off in range(0,n,4000):
  b=s.bank(min(4000,n-off),args.seed,20,args.threads,off);ids=b[:,:,0];counts=b[:,:,1];cp=est[ids];c=s.coverage[ids]
  g=cp[:,:1]-cp-rp+1e-8; d=c[:,:1]-c-args.pivot
  f=interp(shadow,cp,counts,ids)
  # Fixed shortlist comes entirely from the development surrogate.
  score=g*(1-f); ix=np.arange(len(b))
  j=np.argmax(score+rng.gumbel(size=score.shape)*args.temp,axis=1)
  other=g*(1-np.clip(f*args.scale,0,1))+rng.gumbel(size=score.shape)*args.temp
  other[ix,j]=-np.inf;k=other.argmax(1)
  i1=ix,j;i2=ix,k
  a0=1-interp(anchor,c,counts,ids)
  constant,u,v=plane(g[i1],g[i2],d[i1],d[i2],a0[i1],a0[i2])
  codes=ids.astype('i')*341+counts-360
  np.add.at(Q,codes[i1],u);np.add.at(Q,codes[i2],v)
  np.add.at(P,codes.ravel(),.05)
  # For the unknown optimal population auditor, the sample statistic is between
  # the following two per-pool extrema (lambda penalizes flags on all 20 draws).
  lo=constant+np.minimum(0,u)+np.minimum(0,v)
  hi=constant+np.maximum(0,u)+np.maximum(0,v)+beta
  width=np.maximum(s.width[ids[i1]],s.width[ids[i2]])
  arr=np.column_stack([constant+u+v,np.maximum((lo-args.center)**2,(hi-args.center)**2),width,lo,hi])
  ss+=arr.sum(0);ss2+=(arr*arr).sum(0)
 lamfit=knapsack(P,Q,.05)
 dual=(ss[0]-np.maximum(0,Q-beta*P).sum())/n-.05*beta
 # Constant fallback is >= -100 - pivot, and a nonconstant support is defined
 # by equality at a square vertex where both coordinates and slopes are bounded.
 low=-100-abs(args.pivot)-32.000001;high=100+abs(args.pivot)+32.000001+beta
 zeta=math.log(2/args.delta); rad=np.sqrt(2*zeta*ss[1]/(n-1)/n)+7*(high-low)*zeta/(3*(n-1))
 wrad=np.sqrt(2*zeta*(ss2[2]-ss[2]**2/n)/(n-1)/n)+7*100*zeta/(3*(n-1))
 out=dict(**vars(args),dual=dual,radius=rad,lower=args.pivot+min(dual-rad,(dual-rad)/.95**20),width=ss[2]/n,width_upper=ss[2]/n+wrad,lamfit=lamfit)
 print(out);(ROOT/'strategic_game'/args.out).write_text(json.dumps(out,indent=2))
if __name__=='__main__':
 ap=argparse.ArgumentParser()
 for k,t,v in [('n',int,300000),('seed',int,882345),('temp',float,.03),('scale',float,.72),('pivot',float,1.91),('lam',float,1.2),('center',float,0.),('delta',float,.001),('threads',int,3),('out',str,'reactive_pilot.json')]:
  ap.add_argument('--'+k,type=t,default=v)
 run(ap.parse_args())
