"""Price charged when the operator withholds a searched release and restores the first rule."""
import argparse, ctypes, hashlib,json,sys,tempfile,subprocess
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.optimize import minimize_scalar
a=argparse.ArgumentParser();a.add_argument('study',type=Path);a.add_argument('task',choices=['wild','reward']);a.add_argument('--threads',type=int,default=2)
args=a.parse_args(); here=Path(__file__).resolve().parent; base=args.study.resolve(); sys.path.insert(0,str(base/'engine'));import audit
tag=args.task
out=base/'results'/tag/'shared'; dat=base/'games'/(tag+'.npz'); old=json.loads((out/'freeze.json').read_text())
wpath=base/'followup'/tag; sealed=json.loads((wpath/'seal.json').read_text()); cap=sealed['cap']
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert digest(dat)==old['data_sha256'] and digest(out/'tables.npz')==old['tables_sha256'] and digest(wpath/'witness.npy')==sealed['witness_hash']
game=audit.Game(SimpleNamespace(data=dat,N=160,n=96,k=91,B=20,threads=args.threads,design='shared'))
params={k:np.array(v) for k,v in old['pars'].items()}; tables=np.load(out/'tables.npz'); witness=np.load(wpath/'witness.npy')
src=here/'cost.cpp'; so=Path(tempfile.gettempdir())/('restore_'+digest(src)[:12]+'.so')
if not so.exists():
 with tempfile.TemporaryDirectory() as d:
  tmp=Path(d)/'cost.so';subprocess.run(['g++','-O3','-fopenmp','-shared','-fPIC',str(src),'-o',str(tmp)],check=True);tmp.replace(so)
fn=ctypes.CDLL(str(so)).evaluate
fn.argtypes=[audit.I]*4+[audit.D]*3+[audit.DOUBLE]*9; fn.restype=None
price=np.array([0,.05,.10,.25,.50,1,2,5])/100; G=len(price); M=500000; pi=231/1391 if tag=='wild' else 1.
lam=sealed['lambda']*pi; H=np.zeros(game.D); Q=H.copy(); P=H.copy(); # statistics by independent pool
stats=np.empty((M,G,4)); off=0
for ids,ranks in game.blocks(M,326681+(tag=='reward')):
 R=game.risk[ids]; W=game.cost[ids]; fs=[game.flags(ids,ranks,params,tables[r],r) for r in ['rank','fresh']]
 h=np.zeros_like(R);q=h.copy();z=np.zeros((len(ids),G,2));fn(len(ids),20,G,args.threads,pi,sealed['T'],cap,R,W,witness[ids],*fs,price,h,q,z)
 assert np.allclose(q.sum(1),1) and h.min()>=-1e-14
 H+=np.bincount(ids.ravel(),weights=h.ravel(),minlength=len(H));Q+=np.bincount(ids.ravel(),weights=q.ravel(),minlength=len(H));P+=np.bincount(ids.ravel(),minlength=len(H))/20
 st=stats[off:off+len(ids)];st[:,:,:2]=z
 for j,g in enumerate(price):
  pen=g*q+lam/20;st[:,j,2]=np.minimum(h,pen).sum(1);st[:,j,3]=np.maximum(h,pen).sum(1)
 off+=len(ids)
assert off==M; H/=M;Q/=M;P/=M
delta=.01/(4*G);res=[]
for j,g in enumerate(price):
 rk,fr,lo,hi=stats[:,j,:].T
 def var(x):return np.maximum((lo-x)**2,(hi-x)**2).sum()/(M-1)
 m=minimize_scalar(var,bounds=(lo.min(),hi.max()+1e-12),method='bounded').x
 lower=np.minimum(H,g*Q+lam*P).sum()-.05*lam-audit.eb(var(m),M,pi*cap+lam+g,delta)
 upper=rk.mean()+audit.eb(rk.var(ddof=1),M,max(pi,g),delta)
 res.append(dict(price_pp=g*100,fitted_fresh_pp=fr.mean()*100,fitted_rank_pp=rk.mean()*100,fresh_lower_pp=lower*100,rank_upper_pp=upper*100,gain_lower_pp=100*(lower-upper)))
(here/(tag+'.json')).write_text(json.dumps(res,indent=2)+'\n')
print(tag,[(x['price_pp'],round(x['gain_lower_pp'],4)) for x in res],flush=True)
