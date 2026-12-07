"""Finite-population CIFAR-100 DenseNet-40 simulator for direct releases and conditional banks."""
import argparse
import ctypes
import hashlib
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from numpy.ctypeslib import ndpointer

HERE=Path(__file__).resolve().parent
RUN=HERE.parent/'prospective'/'runs'/'cifar100'
class Simulator:
    def __init__(self,run=RUN):
        self.run=Path(run)
        with np.load(self.run/'bank.npz') as f:
            scores=f['eval_scores'].T.copy()
            widths=f['eval_widths'].T.copy()
        J,M=scores.shape
        assert J==5 and 700<=M and J*M<32768
        self.nrows=M
        self.score=np.repeat(np.arange(J),M)
        self.cutoff=scores.ravel()
        self.width=widths.ravel()
        self.order=np.ascontiguousarray(np.argsort(-scores,axis=1,kind='stable'),dtype=np.int32)
        self.key=np.empty((J,M),np.int32);self.canon=self.key.copy()
        self.global_rank=np.empty((J,M),np.int32)
        for j in range(J):
            _,ind,inv,cnt=np.unique(scores[j],return_index=True,return_inverse=True,return_counts=True)
            self.key[j]=inv
            self.canon[j]=M*j+ind[inv]
            self.global_rank[j]=np.cumsum(cnt)[inv]
            assert np.array_equal(widths[j,ind[inv]],widths[j])
        self.global_rank=self.global_rank.ravel()
        # Widths are exact sums of integer cardinalities divided by the public row count.
        with np.load(self.run/'partitions.npz') as p:
            npublic=len(p['public'])
        self.wints=np.rint(widths*npublic).astype(np.int32)
        assert np.allclose(self.wints/npublic,widths,rtol=0,atol=1e-12)
        with np.load(self.run/'outcomes.npz') as f:
            out=f['sorted_scores']
        self.coverage=np.concatenate([100*np.searchsorted(out[:,j],scores[j],side='right')/len(out)
                                      for j in range(J)])
        src=HERE/'sim.cpp'
        name='rank_audit_sim_'+hashlib.sha256(src.read_bytes()).hexdigest()[:18]+'.so'
        cache=Path(tempfile.gettempdir())/name
        if not cache.exists():
            with tempfile.TemporaryDirectory() as d:
                obj=Path(d)/name
                subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC','-fopenmp',str(src),'-o',str(obj)],check=True)
                obj.replace(cache)
        self.lib=ctypes.CDLL(str(cache))
        self.fn=self.lib.simulate
        cint=ctypes.c_int; u64=ctypes.c_uint64
        self.fn.argtypes=[cint,cint,u64,u64,cint,cint,cint]+[ndpointer(np.int32,flags='C_CONTIGUOUS')]*4+[ndpointer(np.int16,flags='C_CONTIGUOUS')]
        self.fn.restype=None

    def _run(self,n,seed,threads,offset,bank):
        if min(n,threads)<=0 or offset<0 or n>2**31-1: raise ValueError('Invalid draw range')
        if bank and (n+1)*bank//threads>2**30:
            raise ValueError('Chunk the simulation to avoid sequence counter overflow')
        out=np.empty((n,bank,2) if bank else (n,4),dtype=np.int16)
        self.fn(n,self.nrows,seed,offset,int(bool(bank)),bank,threads,self.order,
                self.key,self.wints,self.canon,out)
        return out

    def draw(self,n,seed,threads=1,offset=0):
        return self._run(n,seed,threads,offset,0)

    def bank(self,n,seed,draws,threads=1,offset=0):
        if draws<1: raise ValueError('At least one within-pool draw required')
        return self._run(n,seed,threads,offset,draws)

    def loss(self,a):
        return self.coverage[a[:,0]]-self.coverage[a[:,2]]

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output');parser.add_argument('--n',type=int,required=True)
    parser.add_argument('--seed',type=int,required=True);parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--offset',type=int,default=0);parser.add_argument('--bank',type=int,default=0)
    args=parser.parse_args()
    matrix=Simulator()._run(args.n,args.seed,args.threads,args.offset,args.bank)
    np.save(args.output,matrix)
