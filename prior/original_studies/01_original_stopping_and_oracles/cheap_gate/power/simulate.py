"""Conditional posterior Monte Carlo and independent holdout Bernstein certificates."""
import ctypes,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parents[2]
def run(ds,n,k,j,seed):
    lookup=np.load(BASE/f'hidden/data/{ds}_lookup.npz')
    sys.path.insert(0,str(BASE/'audit_impl'))
    from releases import partition
    ids=partition(len(lookup['true_scores']),ds)['eval_private']
    scores=np.ascontiguousarray(lookup['true_scores'][ids],dtype=float)
    widths=np.ascontiguousarray(lookup['widths'][ids],dtype=float)
    if len(ids)>=2**16 or j%4!=3:raise ValueError('Expected quarter grid and finite benchmark.')
    dll=ctypes.CDLL(str(Path(__file__).parent/'posterior.so')).posterior
    arr=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
    dll.argtypes=[ctypes.c_uint64,ctypes.c_int,arr,arr,ctypes.c_int,ctypes.c_int,ctypes.c_int,arr,arr]
    result=np.empty((n,2,2));meta=np.empty((n,4)); t=time.monotonic()
    dll(seed,len(ids),scores,widths,n,k,j,result,meta)
    p=Path(__file__).parent/f'oracle_{ds}_{seed}.npz'
    np.savez_compressed(p,posterior=result,meta=meta,n=n,k=k,j=j,seed=seed)
    print(ds,n,k,j,seed,f'{time.monotonic()-t:.2f}s',result.mean(axis=0),flush=True)
if __name__=='__main__':run(sys.argv[1],*map(int,sys.argv[2:]))
