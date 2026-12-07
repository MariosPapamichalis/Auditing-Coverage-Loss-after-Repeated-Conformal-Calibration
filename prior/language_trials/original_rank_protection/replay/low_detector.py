"""Check lower-rank single threshold controls, matching historical certificate.py reference rules."""
from pathlib import Path
import numpy as np
from scipy.stats import betabinom
from check import check
import json
for ds in ['cifar','imagenet']:
    cover=np.load(f'{ds}_coverage.npy')
    M=cover.shape[1]
    def low(n):
        p=betabinom.pmf(np.arange(n-400+1),n-400,361,40);p/=p.sum()
        ix=np.searchsorted(p.cumsum(),.05)
        h=np.zeros(len(p));h[:ix]=1;h[ix]=(.05-p[:ix].sum())/p[ix];return h
    f=np.zeros((5,M),np.float32);f[:,360:M-39]=low(M)
    r=np.broadcast_to(low(700).astype(np.float32),(5,M,301))
    file=f'{ds}_low_detector.npz';np.savez_compressed(file,h_fresh=f,h_rank=r)
    print(ds,check(ds,file,Path(__file__).parent),flush=True)
