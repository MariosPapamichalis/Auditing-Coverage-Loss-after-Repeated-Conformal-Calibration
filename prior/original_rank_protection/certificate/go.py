from pathlib import Path
import sys,json,time,ctypes,argparse,os
import numpy as np
from scipy.stats import hypergeom
from scipy.special import gammaln
from scipy.optimize import brentq
root=Path(os.environ.get('RANK_INPUT_ROOT','/tmp/residualbase'));here=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'hidden/exact'))
from certificate import distribution,lower_gate,partition
from numpy.ctypeslib import ndpointer
def content(ds):
 S=np.load(root/'hidden/data'/f'{ds}_lookup.npz')['true_scores'];j=5; out=partition(len(S),ds); prv=S[out['eval_private']];M=len(prv); idx=np.arange(len(S))
 ranks=np.column_stack([np.lexsort((idx,S[:,j])).argsort() for j in range(5)])
 a=ranks[out['eval_private']].T;order=np.ascontiguousarray(np.argsort(a,axis=1),dtype='int32')
 cov=np.array([np.searchsorted(np.sort(ranks[out['eval_outcomes'],i]),np.sort(a[i]),side='right')/len(out['eval_outcomes']) for i in range(5)])
 # Build honest (g,r) distribution via order statistics of a single enrolled sample conditional on r.
 rr,pr=distribution(700); gg,pg=distribution(M);q=1-.75**20;t=.25;a0=.75**19;a1=q/t
 # P(G=g | R=r) = C(g-1,r-1) C(M-g,700-r)/C(M,700), g=1..M r=361..661.
 g=np.arange(1,M+1,dtype=int)[:,None]; r=rr[None,:]
 def C(n,y):
  with np.errstate(invalid='ignore'):
   v=gammaln(n+1)-gammaln(y+1)-gammaln(n-y+1)
  return np.where((y<0)|(n<y),-np.inf,v)
 cond=np.exp(C(g-1,r-1)+C(M-g,700-r)-C(M,700));cond/=cond.sum(axis=0)
 mass=cond*pr
 gate,K=lower_gate(pr,t);K=rr[K]
 lr=a0+(a1-a0)*gate;ci=cov.mean(axis=0)
 mu=ci@(mass@((1-gate)/(1-t)))
 D=ci@mass@(1-lr)
 return order,cov,mass,pr,rr,gate,K,mu,D,lr,q
def simulate(ds,rep,seed,nt):
 order,cov,mass,pr,rr,gate,K,mu,D,lr,q=content(ds);J,M=cov.shape;L=560;high=rr[-1]; ids=rr>=L
 p0=pr[ids]*(1-gate[ids])/.75
 H=np.zeros((J,M,K-L+1));stats=np.zeros(2)
 lib=ctypes.CDLL(str(here/'pools.so')).accumulate
 R=lambda d:ndpointer(dtype=d,flags="c_contiguous")
 lib.argtypes=[ctypes.c_int]*8+[R('int32'),R('float64'),R('float64'),R('float64'),ctypes.c_double,R('float64'),R('float64')]
 lib(M,L,int(high),int(K),J,rep,nt,seed,order,cov,p0,p0,float(mu),H,stats)
 H/=rep; stats/=rep
 np.savez_compressed(here/f'{ds}_{rep}_{seed}.npz',H=H,stats=stats,n=rep)
 print('sim',ds,rep,seed,stats,flush=True)
def weights(ds,file):
 order,cov,mass,pr,rr,gate,K,mu,D,lr,q=content(ds);J,M=cov.shape;L=560
 # Restrict to atoms of mass >1e-17 to save memory; discarded honest mass <1e-10 and selected <4e-10.
 p=np.broadcast_to(mass/J,(J,*mass.shape)); qq=p*lr
 H=np.load(file)['H']; base=(q-.25)/.25*(mu-cov[:,:,None])*p*gate
 base[:,:,L-361:K-360]+=H*pr[L-361:K-360]*gate[L-361:K-360]/J*(q-.25)/.25
 return p,qq,base,D
def optimize(p,q,b,D,rseed=1e-2):
 sel=p>1e-17;s=p[sel];x=q[sel];y=b[sel];z=rseed
 for _ in range(30):
  score=(y-z*x)/s
  order=np.flatnonzero(score>0);order=order[np.argsort(-score[order])]
  left=.05-np.r_[0,np.cumsum(s[order])[:-1]]
  h=np.maximum(0,np.minimum(1,left/s[order]));det=h@x[order];znew=(D-h@y[order])/(1-det)
  if abs(z-znew)<1e-13:break
  z=znew
 hv=np.zeros(s.shape);hv[order]=h
 out=np.zeros(p.shape,dtype='float64');out[sel]=hv;out*=min(1.,(.05-2e-14)/float(np.sum(p*out)))
 return out,znew,det,score[order[np.sum(h==1)]] if np.any(h<1) else 0
def solve(ds,simfile):
 p,q,b,D=weights(ds,simfile)
 fs,r0,d0,lam0=optimize(p.sum(2),q.sum(2),b.sum(2),D)
 hs,r1,d1,lam1=optimize(p,q,b,D)
 print(ds,'full mean',100*D,'fresh',100*r0,'rank',100*r1,'gain',100*(r0-r1),'alarmQ',d0,d1,flush=True)
 np.savez_compressed(here/f'{ds}_policy.npz',h_rank=hs,h_fresh=fs,R=[r0,r1],lam=[lam0,lam1],d=[d0,d1])
def validation(ds,simfile,run,delta=.003):
 p,q,b,D=weights(ds,simfile);v=np.load(here/f'{ds}_policy.npz')
 qq=.75**19+(1-.75**20)/.25
 # Concentration X(H) = (s−tau)/J/tau*sum pr gate (mu0(H)−center) h(e), bounded interval width s−tau, variance <= (s−tau)^2 E[(mu0−center)^2].
 # One-sided empirical Bernstein with empirical variance bounded pathwise via the observed residual second moment.
 f=np.load(simfile);n=int(f['n']);stats=f['stats'];y2=stats[1]
 mu=content(ds)[7]
 scale=(1-.75**20-.25)
 # Variance <= scale^2 varupper; range is scale since centered residual lies in [-mu,1-mu].
 eps=scale*(np.sqrt(2*y2*np.log(2/delta)/(n-1))+7*np.log(2/delta)/(3*(n-1)))
 # b estimator omits low supporting ranks below 560 from both pool mu and cell counts; reserve 1e-11.
 eps+=1e-10
 ans=[]
 for tag,pi,qi,bi,i in [('fresh',p.sum(2),q.sum(2),b.sum(2),0),('rank',p,q,b,1)]:
  pol=v['h_'+tag].astype('float64');pol*=min(1.,(.05-2e-14)/np.sum(pol*pi));r,lam=v['R'][i],v['lam'][i];den=1-np.sum(qi*pol)
  w=(D-np.sum(pol*bi))/den
  # fixed true maximizer of t=(b-rq-lam*p) gives E[Xhat] within eps, empirical positive part upperbounds its empirical benefit.
  denmin=1-.05*(1-.75**20)/.25
  loe=D-r-.05*lam-np.maximum(bi-r*qi-lam*pi,0).sum()-eps
  lo=r+(loe/denmin if loe<0 else loe)
  hi=w+eps/den
  ans.append([100*lo,100*hi])
 print('certified',ds,'n',n,'centered second moment',y2,'eps',eps,'bounds',ans,'improvement range',[ans[0][0]-ans[1][1],ans[0][1]-ans[1][0]],flush=True)
 json.dump(dict(bounds_pp=ans,eps=eps,risk_estimated=v['R'].tolist(),d=v['d'].tolist(),D=D,n=n,delta=delta,mu=mu,mean_residual=stats[0],second_moment=stats[1],headroom_pp=[ans[0][0]-ans[1][1],ans[0][1]-ans[1][0]]),open(here/f'{ds}_certificate.json','w'),indent=2)
if __name__=='__main__':
 ds,mode=sys.argv[1:3]
 if mode=='sim':simulate(ds,*map(int,sys.argv[3:]))
 elif mode=='solve':solve(ds,sys.argv[3])
 else:validation(ds,sys.argv[3],None)
