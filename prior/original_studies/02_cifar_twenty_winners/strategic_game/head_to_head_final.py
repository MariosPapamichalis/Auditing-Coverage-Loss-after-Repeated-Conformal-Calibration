"""Independent test of a public-audit best response and a uniformly safe nested swap."""
from pathlib import Path
import sys,json,math
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from oracle_harm.sim import Simulator
from strategic_game.reactive import interp
from strategic_game.fit_score import get_proxy

def choose_nested(p,ids,cutoff,width,j):
 """Pick a lottery of no-wider, nested rules preserving the original pass probability.
 Among admissible singletons and bracketing pairs use the smallest mean public width.
 """
 row=np.arange(len(j));p0=p[row,j];w=width[ids]
 ok=(ids//2000==ids[row,j,None]//2000)&(cutoff[ids]<=cutoff[ids[row,j,None]])&(w<=w[row,j,None])
 exact=ok&(p==p0[:,None]); a=np.where(exact,w,np.inf).argmin(1); b=a.copy();t=np.ones(len(a));wv=w[row,a].copy()
 for k in range(p.shape[1]):
  # Take k as the lower pass-probability choice.
  pk=p[:,k]; admiss=ok[:,k]&(pk<p0)
  if not admiss.any():continue
  valid=admiss[:,None]&ok&(p>p0[:,None])
  wt=np.divide(p-p0[:,None],p-pk[:,None],out=np.zeros_like(p),where=valid)
  ww=wt*w[:,k,None]+(1-wt)*w
  idx=np.where(valid,ww,np.inf).argmin(1);improve=valid[row,idx]&(ww[row,idx]<wv)
  a[improve]=k;b[improve]=idx[improve];t[improve]=wt[row,idx][improve];wv[improve]=ww[row,idx][improve]
 return a,b,t

def run():
 s=Simulator(); proxy=get_proxy()
 upper=np.load(ROOT/'strategic_game/score_auditor.npz')['phi']; sh=np.load(ROOT/'strategic_game/shadow_score.npz')
 seed=665730122;n=3000000;r=1.95
 sums=np.zeros((3,9));sq=sums.copy();rng=np.random.default_rng(seed+3)
 for off in range(0,n,5000):
  z=s.bank(5000,seed,20,4,off);ids=z[:,:,0];rank=z[:,:,1];c=s.coverage[ids];cp=proxy[ids]
  p=1-interp(upper,c,rank,ids);a0=1-interp(sh['phi'],cp,rank,ids)
  row=np.arange(len(z));centers=np.arange(81,97.01,.25);grade=np.clip(np.rint((cp[:,0]-81)/.25).astype(int),0,len(centers)-1)
  j=np.argmax(a0*(centers[grade,None]-cp-float(sh['pivot']))+.035*rng.gumbel(size=p.shape),1)
  k=np.argmax(p*(cp[:,:1]-cp-float(sh['pivot'])),1)
  a,b,t=choose_nested(p,ids,s.cutoff,s.width,j)
  for ix,(lo,hi,prob) in enumerate([(j,j,1.),(a,b,t),(k,k,1.)]):
   def avg(v):return prob*v[row,lo]+(1-prob)*v[row,hi]
   D=c[:,:1]-c;passed=avg(p);h=avg(D*p);width=avg(s.width[ids])
   v=np.column_stack([passed,h,h-r*passed,width,avg(c*p),passed*c[:,0],avg(D),np.asarray(1-passed),avg(np.broadcast_to(s.score[ids]!=s.score[ids][:,:1],D.shape))])
   sums[ix]+=v.sum(0);sq[ix]+=(v*v).sum(0)
 m=sums/n;v=(sq-sums*sums/n)/(n-1)
 # Simultaneously bound E(pass), centered numerator and width of the head-to-head response.
 log=np.log(2/.0002)
 rad=np.sqrt(2*log*v[2,[0,2,3]]/n)+7*np.array([1.,200.,100.])*log/(3*(n-1))
 lo,hi=m[2,2]-rad[1],m[2,2]+rad[1];q=m[2,0]; pinterval=[q-rad[0],q+rad[0]]
 ci=[r+min(lo/pinterval[0],lo/pinterval[1]),r+max(hi/pinterval[0],hi/pinterval[1])]
 out=dict(seed=seed,n=n,conditional_loss=(m[:,1]/m[:,0]).tolist(),rejection=m[:,7].tolist(),width=m[:,3].tolist(),passing_coverage=(m[:,4]/m[:,0]).tolist(),first_passing_coverage=(m[:,5]/m[:,0]).tolist(),score_change=m[:,8].tolist(),response_risk_CI=ci,response_width_upper=m[2,3]+rad[2],rows=['fixed','nested swap','best response to published auditor'],means=m.tolist(),variances=v.tolist(),pivot=r,radius=rad.tolist())
 print(out);(ROOT/'strategic_game/head_to_head_final.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':run()
