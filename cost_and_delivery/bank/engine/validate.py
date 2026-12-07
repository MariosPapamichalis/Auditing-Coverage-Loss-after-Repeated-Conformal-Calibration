"""Enumeration check of tied multi-score calibration and optimal control on a small law."""
from collections import Counter
from itertools import combinations,product
from math import comb
from pathlib import Path
import tempfile
from types import SimpleNamespace
import numpy as np
from audit import Game

def run():
    paired=np.array([[0,3],[1,2],[1,3]],dtype=np.int32)
    cost=np.array([.05,.3,.1,.35])
    risk=np.array([.6,0,.5,0])
    N,n,k,B=3,2,1,2
    honest=Counter(); joint=Counter()
    for pool in product(range(3),repeat=N):
        cand=[]
        for inds in combinations(range(N),n):
            values=paired[np.array(pool)[list(inds)]].min(axis=0)
            j=np.argmin(cost[values]); artifact=int(values[j])
            rank=int((paired[np.array(pool),j]<=artifact).sum())
            cand.append((artifact,rank))
            honest[artifact,rank]+=3**-N/comb(N,n)
        for a,b in product(cand,repeat=2):
            joint[a+b]+=3**-N/comb(N,n)**2
    with tempfile.TemporaryDirectory() as t:
        loc=Path(t)/'toy.npz'; np.savez(loc,scores=paired,cost=cost,risk=risk)
        for design in ['shared','independent']:
            args=SimpleNamespace(data=loc,N=N,n=n,k=k,B=B,design=design,threads=2)
            g=Game(args); ids,ranks=g.bank(100000,8819)
            counts=Counter(map(tuple,np.stack((ids[:,0],ranks[:,0],ids[:,1],ranks[:,1]),axis=1)))
            exact=joint if design=='shared' else {a+b:p*q for a,p in honest.items() for b,q in honest.items()}
            err=max(abs(counts[key]/len(ids)-prob) for key,prob in exact.items())
            assert set(counts)<=set(exact) and err<.008
            # Verify exact conditional rank topologies in the independent design.
            print(f'{design}: max absolute joint-frequency error {err:.6f}',flush=True)
if __name__=='__main__':
    run()
