"""Fit both audits using development risk estimates and an independent honest bank."""
from pathlib import Path
from types import SimpleNamespace
import sys,json
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'engine'))
import audit
from fetch import CIFAR,IMAGE
TAGS=CIFAR+IMAGE
class FeatureGame(audit.Game):
    def __init__(self,args):
        super().__init__(args)
        self.family=np.repeat(np.arange(5,dtype=np.int32),256)
        self.feature_risk=np.load(args.data)['feature_risk']
    def coordinates(self,ids,ranks,pars,mode):
        # Only development errors enter a fitted auditor's features.
        oracle=self.risk
        try:
            self.risk=self.feature_risk
            return super().coordinates(ids,ranks,pars,mode)
        finally:
            self.risk=oracle
def settings(tag):
    return SimpleNamespace(data=HERE/'games'/(tag+'.npz'),out=HERE/'results'/tag/'shared',
        N=160,n=96,k=91,B=20,seed=58041300+100*TAGS.index(tag),design='shared',
        train=18000,size=60000,test=160000,lower=1000000,threads=2)
def train(tag):
    a=settings(tag); a.out.mkdir(parents=True,exist_ok=True)
    d=SimpleNamespace(**vars(a));d.data=HERE/'devgames'/(tag+'.npz')
    dev=FeatureGame(d)
    ids,ranks=dev.bank(a.train,a.seed+1)
    pars=dev.pars(ids,ranks)
    scale=max(.005,float(np.std(dev.risk[ids])))
    tables={r:dev.fit(ids,ranks,pars,r,scale) for r in ('fresh','rank')}
    target=FeatureGame(a);size={r:[] for r in tables}
    for ids,ranks in target.blocks(a.size,a.seed+2):
        for r,v in tables.items():size[r].append(target.flags(ids,ranks,pars,v,r).mean(1))
    fr={'settings':audit.shapes(a),'data_sha256':audit.digest(a.data),'dev_sha256':audit.digest(d.data),'pars':audit.floatpars(pars),'scale':scale,'audits':{}}
    for r in tables:
        m=audit.interval(np.concatenate(size[r]),1,audit.SIZE_DELTA)
        factor=min(1.,audit.ALPHA/max(audit.ALPHA,m['hi']))
        tables[r]*=factor;fr['audits'][r]={'raw_honest_size':m,'scale_factor':factor}
    np.savez_compressed(a.out/'tables.npz',**tables);fr['tables_sha256']=audit.digest(a.out/'tables.npz')
    audit.dump(fr,a.out/'freeze.json')
    print(tag,'sealed',flush=True)
if __name__=='__main__':
    stage,tag=sys.argv[1:3]
    if stage=='train':train(tag)
    elif stage=='evaluate':audit.evaluate(FeatureGame(settings(tag)))
