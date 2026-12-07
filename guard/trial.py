"""Train both auditors using development loss, seal service matching, then open the test partition."""
import argparse,hashlib,json,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'engine'))
import audit
SEED=29227510; J=5; G=257; DELTA=.005
def dump(x,name): (HERE/name).write_text(json.dumps(x,sort_keys=True,indent=2)+'\n')
def digest(name): return hashlib.sha256((HERE/name).read_bytes()).hexdigest()
def load(name):
 with np.load(HERE/(name+'.npz')) as v:return {k:v[k] for k in v.files}
def risk(q):
 return np.concatenate([1-np.cumsum(np.bincount(v,minlength=G))/len(v) for v in q.T])
def init():
 de=load('development');en=load('enrollment');ids=en['q'][en['y']]+np.arange(J)*G
 np.savez_compressed(HERE/'game.npz',risk=risk(de['q'][de['y']]),cost=1-risk(de['q']),scores=ids)
def game():
 p=SimpleNamespace(N=160,n=96,k=91,B=20,seed=SEED,threads=3,data=HERE/'game.npz',out=HERE/'fitted',design='shared',train=18000,size=60000,test=180000,lower=0)
 p.out.mkdir(exist_ok=True);return audit.Game(p)
def policy():
 tab=np.load(HERE/'fitted/tables.npz')
 fit=json.loads((HERE/'fitted/freeze.json').read_text())
 return {r:tab[r] for r in ['rank','fresh']},{k:np.asarray(v) for k,v in fit['pars'].items()}
def select(ids,cost,D,flag,scale=1):
 f=scale*flag
 if np.isscalar(f): f=np.full(ids.shape,f)
 idx=np.argmax(np.where(cost[ids]<=cost[ids[:,:1]],(1-f)*D,-np.inf),axis=1)
 r=np.arange(len(ids));return f[r,idx],idx
def fit():
 init();g=game();audit.train(g)
 tabs,pars=policy()
 ids,r=g.bank(60000,SEED+3)
 D=g.risk[ids]-g.risk[ids[:,:1]]
 flags={k:g.flags(ids,r,pars,v,k) for k,v in tabs.items()}
 raw={k:select(ids,g.cost,D,v)[0].mean() for k,v in flags.items()}
 high=max(['fresh','rank'],key=lambda k:raw[k]);low='rank' if high=='fresh' else 'fresh'
 candidates=[]
 for c in np.linspace(0.,1.,101):
  rate=select(ids,g.cost,D,flags[high],c)[0].mean();candidates.append((abs(rate-raw[low]),-c,rate))
 _,neg,rate=min(candidates);fac={high:-neg,low:1}
 seal={'protocol':digest('PROTOCOL.md'),'model':digest('fitted/tables.npz'),'parameters':digest('fitted/freeze.json'),'code':digest('trial.py'),'enrollment':digest('enrollment.npz'),'development':digest('development.npz'),'heldout':digest('heldout.npz'),'raw_rates_on_development_response':raw,'matched_rates_on_development_response':{high:rate,low:raw[low]},'scale':fac}
 dump(seal,'SEALED.json');print(json.dumps(seal),flush=True)
def evaluate():
 g=game();seal=json.loads((HERE/'SEALED.json').read_text())
 for k,p in [('protocol','PROTOCOL.md'),('model','fitted/tables.npz'),('parameters','fitted/freeze.json'),('code','trial.py'),('heldout','heldout.npz')]:assert digest(p)==seal[k]
 tabs,pars=policy(); final=load('heldout');true=risk(final['q'][final['y']]);benign_block=1-risk(final['q'][~final['y']])
 acc={}
 def put(mode,**kw):
  obj=acc.setdefault(mode,{})
  for k,v in kw.items():obj.setdefault(k,[]).append(np.asarray(v))
 for ids,ranks in g.blocks(180000,SEED+4):
  D=true[ids]-true[ids[:,:1]]
  flags={k:g.flags(ids,ranks,pars,v,k) for k,v in tabs.items()}
  for tag,(flag,scale) in {'honest':(0,1),'none':(0,1),**{k:(v,seal['scale'][k]) for k,v in flags.items()},**{'full_'+k:(v,1) for k,v in flags.items()}}.items():
   if tag=='honest':idx=np.zeros(len(ids),int);f=np.zeros(len(ids));honest=np.zeros(len(ids))
   else:
    f,idx=select(ids,g.cost,D,flag,scale)
    honest=np.zeros(len(ids)) if np.isscalar(flag) else scale*flag.mean(1)
   row=np.arange(len(ids)); e=ids[row,idx]; a=1-f
   put(tag,honest_false=honest,withhold=f,loss=a*D[row,idx],delivered_error=a*true[e],delivered_benign_block=a*benign_block[e])
 def interval(x,span=1):return audit.interval(x,span,DELTA)
 raw={k:{j:np.concatenate(z) for j,z in cols.items()} for k,cols in acc.items()}
 report={}
 for k,c in raw.items():
  report[k]={s:interval(c[s]) for s in ['loss','withhold','honest_false']}
  for s in ['delivered_error','delivered_benign_block']:report[k][s]=c[s].mean()/(1-c['withhold'].mean())
 a,b=raw['fresh'],raw['rank']; delta=interval(a['loss']-b['loss'],2);wd=interval(b['withhold']-a['withhold'],2)
 success=delta['lo']>.001 and wd['lo']>=-.01 and wd['hi']<=.01 and max(report[k]['honest_false']['hi'] for k in ['fresh','rank'])<=.05
 dump({'arms':report,'gain_fresh_minus_rank':delta,'withhold_rank_minus_fresh':wd,'meets_all_three':bool(success),'scope':'fixed archived score, enrollment and target tables; fitted audits only','joint_confidence':.98},'outcomes.json')
 print(json.dumps({'gain_pp':100*delta['mean'],'gain_LCB_pp':100*delta['lo'],'rate_diff_pp':100*wd['mean'],'rate_ci_pp':[100*wd['lo'],100*wd['hi']],'success':bool(success)}))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['fit','test']);a=p.parse_args()
 (fit if a.phase=='fit' else evaluate)()
