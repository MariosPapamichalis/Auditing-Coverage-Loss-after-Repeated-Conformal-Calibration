"""Train a smooth shadow auditor using development labels as a coverage proxy.
This program uses candidate IDs, ranks and public cutoffs only, and never loads evaluation outcomes.
"""
import numpy as np
from pathlib import Path
import json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
ROOT=Path(__file__).resolve().parents[1]
B=ROOT/'prospective/runs/cifar100'
def get_proxy():
 with np.load(B/'bank.npz') as b, np.load(B/'development_outcomes.npz') as d:
  ref=np.sort(np.r_[b['dev_scores'],d['sorted_scores']],axis=0)
  return np.concatenate([100*np.searchsorted(ref[:,j],b['eval_scores'][:,j],side='right')/len(ref) for j in range(5)])
def features(ids,ranks,coverage=None):
 c=coverage[ids] if coverage is not None else get_proxy()[ids]
 # Two piecewise linear coordinates for continuous interpolation.
 u=np.clip((c-80)*3,0,50.9999);v=np.clip((ranks.astype(float)-592)*.5,0,38.9999)
 i=u.astype(int);j=v.astype(int);u=u-i;v=v-j
 idx=(i*40+j+(ids.astype(int)//2000)*2080).astype(np.uint16)
 return c,idx,u.astype('f'),v.astype('f')
def apply(phi,idx,u,v):
 return (1-v)*((1-u)*phi[idx]+u*phi[idx+40])+v*((1-u)*phi[idx+1]+u*phi[idx+41])
def fit():
 x=np.load(ROOT/'game_sample/train200k.npy',mmap_mode='r')
 from oracle_harm.sim import Simulator
 c,idx,u,v=features(x[:,:,0],x[:,:,1],Simulator().coverage); d=(c[:,:1]-c).astype('f')
 L=52*40*5
 def grad(ii,uu,vv,weights):
  return sum(np.bincount((ii+k).ravel(),(weights*w).ravel(),minlength=L)
    for k,w in [(0,(1-uu)*(1-vv)),(40,uu*(1-vv)),(1,(1-uu)*vv),(41,uu*vv)])
 p=grad(idx,u,v,1.)/idx.size
 rng=np.random.default_rng(731157)
 phi=np.zeros(L); r=1.97; phiavg=np.zeros(L); navg=0
 for t in range(5000):
  ix=rng.integers(0,len(d),size=768); ii,uu,vv=idx[ix],u[ix],v[ix]
  g=d[ix]-r; z=g*(1-apply(phi,ii,uu,vv));temp=.035 if t>500 else .12
  probs=np.exp((z-z.max(1,keepdims=True))/temp);probs/=probs.sum(1,keepdims=True)
  step=.012 if t<1600 else .004 if t<3400 else .0015
  phi=np.clip(phi+step*grad(ii,uu,vv,g*probs)/len(ix)/(p+.000002),0,1)
  for _ in range(6):
   excess=p@phi-.0494
   if excess<1e-9:break
   phi=np.maximum(0,phi-excess/max(.001,p@(phi>0)))
  r+=.006*z.max(1).mean()
  if t>=3900:phiavg+=phi;navg+=1
 phi=phiavg/navg
 np.savez(ROOT/'strategic_game/score_auditor.npz',phi=phi,pivot=r)
 print('shadow proxy risk',r)
if __name__=='__main__':fit()
