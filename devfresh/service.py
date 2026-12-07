"""Development-selected rank severity and a simultaneous operating curve under the original width caps."""
import argparse,json,sys,tempfile,shutil,hashlib
from pathlib import Path
import numpy as np
a=argparse.ArgumentParser();a.add_argument('project',type=Path);a.add_argument('name',choices=['cifar100','imagenet']);a.add_argument('--threads',type=int,default=2);arg=a.parse_args()
root=arg.project.resolve(); name=arg.name;home=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'final_revision/fivegame'))
from certify import Simulator
from smooth import interp
fg=root/'final_revision/fivegame'
base=root/'review_revision/penalty/inputs'/name
fresh=np.load(home/(name+'_projected_fresh.npz'));rank=np.load(fg/(name+'_dev.npz'));scale=json.loads((home/(name+'_projected_seal.json')).read_text())['scale']
inputs=np.load(base/'bank.npz');devscores=inputs['dev_scores'];devwidths=inputs['dev_widths'];fs=inputs['eval_scores'];reference=np.load(base/'development_outcomes.npz')['sorted_scores']
def lookup(s,ref):
    return np.concatenate([100*np.searchsorted(ref[:,j],s[:,j],side='right')/len(ref) for j in range(5)])
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
historical=json.loads((root/'review_revision/noaudit/results.json').read_text())[name]
cap=historical['metrics']['width_reference']['interval'][0];width_span=historical['width_support'][1]
grid=np.arange(41)/40
seed=604122020 if name=='cifar100' else 604122030
keys=('loss','withhold_max','withhold_min','width','gain','more','less')
def values(flags,loss,width):
    val=(1.-flags)*loss
    mx=val.max(1)
    ties=(val==mx[:,None])
    hi=np.where(ties,flags,-1.).max(1);lo=np.where(ties,flags,2.).min(1)
    mw=np.where(ties,width,np.inf).min(1)
    return mx,hi,lo,mw
def collect(sim,feature,outcome,ns,seed):
    ngrid=len(grid);sumx=np.zeros((ngrid,7));sq=sumx.copy();fstats=np.zeros(4);fsq=np.zeros(4)
    for off in range(0,ns,2000):
        n=min(2000,ns-off)
        ids,rs=sim.bank(n,seed,20,arg.threads,off).transpose(2,0,1)
        feat=feature[ids]; actual=outcome[ids]; loss=actual[:,:1]-actual;width=sim.width[ids]
        f=scale[0]*interp(fresh,ids,rs,feat,sim.nrows); r=scale[1]*interp(rank,ids,rs,feat,sim.nrows)
        fres=values(f,loss,width);ff=np.column_stack(fres);fstats+=ff.sum(0);fsq+=(ff**2).sum(0)
        for ix,t in enumerate(grid):
            l,h,b,w=values(t*r,loss,width)
            z=np.column_stack((l,h,b,w,fres[0]-l,h-fres[2],b-fres[1]))
            sumx[ix]+=z.sum(0);sq[ix]+=(z*z).sum(0)
    mean=sumx/ns
    var=np.maximum(0,(sq-ns*mean**2)/(ns-1))
    fa=fstats/ns;fv=np.maximum(0,(fsq-ns*fa**2)/(ns-1))
    def radius(v,s):
        log=np.log(2/.00001);return np.sqrt(2*v*log/ns)+7*s*log/(3*(ns-1))
    radii=radius(var,np.array([100,1,1,width_span,200,2,2]))
    frad=radius(fv,np.array([100,1,1,width_span]))
    cells=[]
    for i in range(ngrid):
        d={k:{'mean':float(mean[i,j]),'lower':float(mean[i,j]-radii[i,j]),'upper':float(mean[i,j]+radii[i,j])} for j,k in enumerate(keys)}
        d['multiplier']=grid[i];cells.append(d)
    return {'cells':cells,'fresh':{k:{'mean':float(x),'lower':float(x-u),'upper':float(x+u)} for k,x,u in zip(keys[:4],fa,frad)}}
with tempfile.TemporaryDirectory() as td:
    td=Path(td);np.savez(td/'bank.npz',eval_scores=devscores,eval_widths=devwidths);shutil.copyfile(base/'partitions.npz',td/'partitions.npz')
    sim=Simulator(td);c=lookup(devscores,reference);dev=collect(sim,c,c,80000,seed+1)
chosen=min(range(len(grid)),key=lambda i:(abs((dev['cells'][i]['more']['mean']+dev['cells'][i]['less']['mean'])/2+.003),dev['cells'][i]['loss']['mean']))
seal={'dataset':name,'development_lists':80000,'evaluation_lists':450000,'seeds':[seed+1,seed+2],'grid':grid.tolist(),'chosen':chosen,'multiplier':grid[chosen],'development_selection':dev['cells'][chosen],'freshscale':scale[0],'rankscale_before_attenuation':scale[1],'fresh_table':digest(home/(name+'_projected_fresh.npz')),'rank_table':digest(fg/(name+'_dev.npz')),'source':digest(Path(__file__)),'protocol':digest(home/'SERVICE_PROTOCOL.md')}
(home/(name+'_service_seal.json')).write_text(json.dumps(seal,indent=2)+'\n')
sim=Simulator(base);feature=lookup(fs,reference);actual=lookup(fs,np.load(base/'outcomes.npz')['sorted_scores'])
final=collect(sim,feature,actual,450000,seed+2)
assert final['fresh']['width']['upper']<=cap
valid=[x for x in final['cells'] if x['width']['upper']<=cap and x['more']['upper']<=0]
best=max(valid,key=lambda x:x['gain']['lower']) if valid else {}
result={'chosen':final['cells'][chosen],'frontier':best,'cap':cap,'fresh':final['fresh'],'cells':final['cells'],'delta_per_bound':.00001}
(home/(name+'_service.json')).write_text(json.dumps(result,indent=2)+'\n')
print(name,'primary',grid[chosen],result['chosen'],'frontier',best,flush=True)
