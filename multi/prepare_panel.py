"""Create the registered feature grid, enrollment records, and empirical risks."""
import csv,gzip,re,sys,hashlib,json
from pathlib import Path
import numpy as np
from cifar_reader import NumpyArrayUnpickler
from scores import ScorePool
from fetch import CIFAR
HERE=Path(__file__).resolve().parent
def run(tag, raw, original=None):
    path=raw/tag
    chk=next(k for k in json.loads((HERE/'provenance.json').read_text()) if k['tag']==tag)
    assert hashlib.file_digest(open(path,'rb'),'sha256').hexdigest()==chk['sha256']
    if tag in CIFAR:
        with open(path,'rb') as f: _,(a,y)=NumpyArrayUnpickler(f).load()
        y=y.reshape(-1); assert a.shape==(10000,100) and np.all(np.bincount(y)==100)
        if original:
            tops=a.argmax(1)
            for ref in [original/'pilot_data/cifar/cifar100_test_set_pyx.npy', original/'prospective/cifar_inputs/scores.npz',Path('/tmp/conformal_fresh_inputs/cifar100_resnet50.npz')]:
                z=np.load(ref)
                if hasattr(z,'files'):z=next(z[key] for key in z.files if z[key].shape==a.shape)
                assert not np.array_equal(tops,z.argmax(1)), 'Checkpoint duplicate'
        seed=58122001
    else:
        a=np.empty((50000,1000),np.float32); y=np.full(len(a),-1)
        with gzip.open(path,'rt',newline='') as f:
            for r in csv.DictReader(f):
                i=int(re.search(r'ILSVRC2012_val_(\d{8})',r['id']).group(1))-1
                assert 0<=i<len(y) and y[i]<0
                y[i]=int(r['label']);a[i]=np.fromstring(r['logits'],dtype=np.float32,sep=';')
        assert np.all(np.bincount(y)==50);seed=58122002
    keys=np.random.default_rng(777).random(len(a))
    idx=np.random.default_rng(seed).permutation(len(a))
    pub,dev,target=np.split(idx,[len(a)//10,len(a)*35//100])
    p=ScorePool(a,y,row_keys=keys)
    menu=ScorePool.menus['diverse']; assert len(menu)==5
    cuts=[]; ids=[]; devrisk=[]; risk=[]; costs=[]; width=[]
    for j,s in enumerate(menu):
        q=np.r_[np.quantile(p.true_scores[dev,s],np.arange(1,256)/256),np.inf]
        code=np.searchsorted(q,p.true_scores[:,s],side='left')
        ids.append(code+j*256);cuts.append(q)
        for out,rows in [(devrisk,dev),(risk,target)]:
            out.append(1.-np.cumsum(np.bincount(code[rows],minlength=256))/len(rows))
        for out,rows in [(costs,pub),(width,target)]:
            count=np.zeros(256,dtype=np.int64)
            for start in range(0,len(rows),256):
                vals=p.by_rank(rows[start:start+256],s).ravel();vals.sort()
                count+=np.searchsorted(vals,q,side='right')
            out.append(count/len(rows))
    ids=np.array(ids,dtype=np.int32).T
    feat=np.concatenate(devrisk);c=np.concatenate(costs)
    np.savez_compressed(HERE/'devgames'/f'{tag}.npz',scores=ids[dev],risk=feat,cost=c,feature_risk=feat,cuts=cuts)
    np.savez_compressed(HERE/'games'/f'{tag}.npz',scores=ids[target],risk=np.concatenate(risk),cost=c,feature_risk=feat,metric_width=np.concatenate(width),cuts=cuts)
    print('ready',tag,flush=True)
if __name__=='__main__':
    run(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]) if len(sys.argv)>3 else None)
