"""Independent checks on inputs, the withheld partition, and the listwise decision rule."""
import json
from pathlib import Path
import numpy as np
from study import D,BASE,game,pick
from panel import audit
def main():
    d=np.load(D/'scenario.npz');x=np.load(D/'scenario_ids.npy')
    assert x.shape==(6178,5) and d['scores'].shape==(6179,5)
    for j in range(5):
        groups=np.bincount(x[:,j]-j*256,minlength=256);risk=1-np.cumsum(groups)/len(x)
        assert np.max(abs(risk-d['risk'][j*256:(j+1)*256]))<1e-12
    H=game('scenario');pars={k:np.array(v) for k,v in json.loads((D/'SEAL.json').read_text())['pars'].items()}
    tabs=np.load(D/'fitted.npz');ids,ranks=H.bank(63,BASE+57);w=H.cost[ids];r=H.risk[ids];good=w<=w[:,:1]
    for mode in ['fresh','rank']:
        f=H.flags(ids,ranks,pars,tabs[mode],mode)
        if mode=='fresh':assert np.allclose(f,H.flags(ids,160-ranks,pars,tabs[mode],mode))
        for price in [0,.0025,.01,.02,.05]:
            z=pick(r,H.metrics['width'][ids],good,f,price)
            for b in range(len(ids)):
                offers=[((1-f[b,i])*(r[b,i]-r[b,0])+f[b,i]*price,i) for i in range(20) if good[b,i]]
                maxval=max(v for v,_ in offers)
                assert abs(z['loss'][b]-maxval)<1e-14
                tied=[i for v,i in offers if v>=maxval-1e-12]
                assert abs(z['fmax'][b]-max(f[b,i] for i in tied))<1e-14
                assert abs(z['fmin'][b]-min(f[b,i] for i in tied))<1e-14
                assert z['loss'][b]>=-1e-14
    obj=json.loads((D/'results.json').read_text())
    assert abs(obj['mixture']['1.0']['gain']['mean']-obj['grid']['0.01']['priced']['gain']['mean'])<1e-12
    assert abs(obj['mixture']['1.0']['drank']['lo']+obj['grid']['0.01']['priced']['rank']['withholding']['hi']-1)<1e-10
    for m in ['fresh','rank']:
        assert 0 <= obj['honest'][m]['mean'] <= obj['honest'][m]['hi'] <= .05
        for g in ['0','0.0025','0.01','0.02','0.05']:
            v=obj['grid'][g]['priced'][m]
            assert abs(v['service_loss']-v['harm']-float(g)*v['withholding']['mean'])<1e-10
    print('Verified every target cutoff risk, 630 menu/price/mode combinations, adverse ties, fresh invariance and mixture arithmetic.')
if __name__=='__main__':main()
