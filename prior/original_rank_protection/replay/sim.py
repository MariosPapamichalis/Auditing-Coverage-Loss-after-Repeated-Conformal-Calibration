import argparse,ctypes,os,sys
from pathlib import Path
import numpy as np
from numpy.ctypeslib import ndpointer
from scipy.stats import betabinom
def build(base,ds):
    sys.path.insert(0,str(base/'audit_impl'))
    from releases import partition
    src=np.load(base/'hidden'/'data'/f'{ds}_lookup.npz')
    v=src['true_scores'];idx=np.arange(len(v));part=partition(len(v),ds);priv=part['eval_private'];out=part['eval_outcomes']
    orders=np.column_stack([np.lexsort((idx,v[:,j])).argsort() for j in range(5)])
    x=orders[priv]; ranks=np.ascontiguousarray(x.argsort(axis=0).argsort(axis=0),dtype=np.int32)
    cover=np.column_stack([np.searchsorted(np.sort(orders[out,j]),np.sort(x[:,j]),side='right')/len(out) for j in range(5)]).T
    return ranks,cover
def run(base,ds,n,seed):
    ranks,cover=build(base,ds)
    np.save(f'{ds}_coverage.npy',cover)
    pr=betabinom.pmf(np.arange(301),300,361,40)
    pr=pr/pr.sum()
    gate=np.clip((.25-(np.cumsum(pr)-pr))/pr,0,1)
    nr=np.empty((n,6),np.uint16)
    f=ctypes.CDLL(str(Path(__file__).parent/'sim.so')).simulate
    f.argtypes=[ctypes.c_uint64,ctypes.c_int,ctypes.c_int,ndpointer(np.int32,flags='C_CONTIGUOUS'),ndpointer(np.float64,flags='C_CONTIGUOUS'),ndpointer(np.float64,flags='C_CONTIGUOUS'),ndpointer(np.uint16,flags='C_CONTIGUOUS')]
    f.restype=None;f(seed,n,len(ranks),ranks,pr,gate,nr)
    np.save(f'{ds}_samples.npy',nr)
    si,gi,ri,s,g,r=nr.T
    loss=cover[si,gi]-cover[s,g]
    print(ds,'average loss pp',100*loss.mean(),'mc se',100*loss.std()/np.sqrt(n),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('ds');a.add_argument('--base',type=Path,default=Path('/tmp/residualbase'));a.add_argument('--reps',type=int,default=1500000);a.add_argument('--seed',type=int,default=2027193)
    x=a.parse_args();run(x.base,x.ds,x.reps,x.seed+(x.ds=='imagenet'))
