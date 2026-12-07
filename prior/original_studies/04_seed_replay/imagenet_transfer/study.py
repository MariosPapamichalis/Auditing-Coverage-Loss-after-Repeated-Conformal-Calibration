"""Frozen clean-ImageNet transfer of a CIFAR rank audit and analyst response."""
import argparse
from pathlib import Path
import sys,json,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from imagenet_transfer.sampler import Simulator

def phi_oracle():
    return np.load(ROOT/'strategic_game/score_auditor.npz')['phi']

def load_problem():
    s=Simulator()
    with np.load(s.run/'bank.npz') as b,np.load(s.run/'development_outcomes.npz') as dev,np.load(s.run/'outcomes.npz') as final:
        devref=np.sort(np.r_[b['dev_scores'],dev['sorted_scores']],axis=0)
        out=final['sorted_scores']
        assert np.array_equal(b['menu'],dev['menu']) and np.array_equal(dev['menu'],final['menu'])
        assert devref.shape==out.shape==(17500,5)
        def lookup(ref):
            return np.concatenate([100.*np.searchsorted(ref[:,j],b['eval_scores'][:,j],side='right')/len(ref) for j in range(5)])
        proxy=lookup(devref);cov=lookup(out)
    s.coverage=cov
    return s,proxy,cov

def flags(phi,ids,ranks,coverage_values,nrows):
    u=np.clip((coverage_values-80)*3,0,50.9999);v=np.clip((ranks.astype(float)-592)*.5,0,38.9999)
    i=u.astype(int)*40+v.astype(int)+(ids.astype(int)//nrows)*2080
    u=u%1;v=v%1
    return (1-v)*((1-u)*phi[i]+u*phi[i+40])+v*((1-u)*phi[i+1]+u*phi[i+41])

def dump(name,value):
    (HERE/name).write_text(json.dumps(value,indent=2)+'\n')
def cal():
    s,proxy,cov=load_problem();phi=phi_oracle()
    ref=s.bank(199999,7419500,1,3)[:,0];ids,k=ref.T
    uniform=np.random.default_rng(7419590).random(len(ref))
    result={}
    for name,values in [('oracle',cov),('practical',proxy)]:
        key=flags(phi,ids,k,values[ids],s.nrows)-uniform
        result[name]=float(np.partition(key,189999)[189999])
    dump('calibration.json',result)

def summarize(a,span):
    x=np.asarray(a);n=len(x);mean=x.mean(0);variance=x.var(0,ddof=1)
    # Both tails. At most 18 scalar claims across the primary/secondary release analyses.
    z=np.log(4/.001);rad=np.sqrt(2*z*variance/n)+7*np.asarray(span)*z/(3*(n-1))
    return mean,rad,variance

def run():
    s,proxy,cov=load_problem();phi=phi_oracle()
    th=json.loads((HERE/'calibration.json').read_text())
    pivot=float(np.load(ROOT/'strategic_game/shadow_score.npz')['pivot'])
    records={name:[] for name in th};honest={name:[] for name in th}
    orig=[]
    for off in range(0,300000,5000):
        x=s.draw(5000,7419505,3,off);orig.append(s.width[x[:,2]])
    m,r,_=summarize(np.concatenate(orig),1000)
    output=dict(comparator_width=float(m),comparator_width_ci=[float(m-r),float(m+r)])
    for off in range(0,500000,5000):
        ids,k=s.bank(5000,7419502,1,3,off)[:,0].T
        for name,v in [('oracle',cov),('practical',proxy)]:
            honest[name].append(np.clip(flags(phi,ids,k,v[ids],s.nrows)-th[name],0,1))
    for off in range(0,1000000,4000):
        x=s.bank(4000,7419501,20,3,off);ids=x[:,:,0];k=x[:,:,1];c=cov[ids];cp=proxy[ids]
        estimated_harm=cp[:,:1]-cp
        for name,feature in [('oracle',c),('practical',cp)]:
            a=1-np.clip(flags(phi,ids,k,feature,s.nrows)-th[name],0,1)
            j=(a*(estimated_harm-pivot)).argmax(1);idx=(np.arange(len(j)),j)
            p=a[idx];d=c[:,0]-c[idx]
            records[name].append(np.column_stack([p,p*(d-1.95),s.width[ids[idx]],p*c[:,0],p*c[idx],d,s.score[ids[idx]]!=s.score[ids[:,0]]]))
    for name in records:
        h,hr,_=summarize(np.concatenate(honest[name]),1)
        mean,rad,var=summarize(np.concatenate(records[name]),[1,200,1000,100,100,200,1])
        p=mean[0];lo,hi=mean[1]-rad[1],mean[1]+rad[1]
        ratio=1.95+mean[1]/p
        limits=[1.95+min(lo/(p-rad[0]),lo/(p+rad[0])),1.95+max(hi/(p-rad[0]),hi/(p+rad[0]))]
        output[name]=dict(passing_loss=ratio,passing_loss_ci=limits,pass_probability=p,pass_ci=[p-rad[0],p+rad[0]],honest_false_alarm=h,honest_fa_ci=[h-hr,h+hr],width=mean[2],width_ci=[mean[2]-rad[2],mean[2]+rad[2]],first_coverage_on_passes=mean[3]/p,published_coverage_on_passes=mean[4]/p,unconditional_loss=mean[5],changed_score=mean[6],means=mean.tolist(),radii=rad.tolist(),variances=var.tolist())
    dump('primary_result.json',output);print(json.dumps(output,indent=2))
if __name__=='__main__':
    args=argparse.ArgumentParser();args.add_argument('stage',choices=['calibrate','evaluate'])
    if args.parse_args().stage=='calibrate':cal()
    else:run()
