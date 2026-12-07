"""Log a registered pool and the 16-byte calibration PRNG state before the first draw.

Each artifact is the exact canonical (score family, cutoff), encoded by a table index.
The replay result includes the verified count as an optional consistency check.
"""
import ctypes
import hashlib
from pathlib import Path
import subprocess
import tempfile
import numpy as np

HERE=Path(__file__).resolve().parent
INT=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
U64=np.ctypeslib.ndpointer(np.uint64,flags='C_CONTIGUOUS')
I=ctypes.c_int
U=ctypes.c_uint64

class SeedReplay:
    def __init__(self, simulator):
        self.sim=simulator
        src=HERE/'core.cpp'
        original=HERE.parent/'imagenet_transfer'/'sim.cpp'
        digest=hashlib.sha256(src.read_bytes()+original.read_bytes()).hexdigest()[:24]
        obj=Path(tempfile.gettempdir())/('seed_replay_'+digest+'.so')
        if not obj.exists():
            with tempfile.TemporaryDirectory() as d:
                build=Path(d)/obj.name
                subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC','-fopenmp',str(src),'-o',str(build)],check=True)
                build.replace(obj)
        self.lib=ctypes.CDLL(str(obj))
        self.lib.recorded.argtypes=[I,I,U,U,I,I,I]+[INT]*6+[U64]
        self.lib.independent_verify.argtypes=[I]*5+[INT]*5+[U64,INT]
        self.lib.count_rank.argtypes=[I]*3+[INT]*4
        for name in ['recorded','independent_verify','count_rank']:getattr(self.lib,name).restype=None
        self.tables=(simulator.order,simulator.key,simulator.wints,simulator.canon)
    def bank(self,n,seed,draws=20,threads=1,offset=0,mode='matched'):
        if min(n,draws,threads)<=0 or offset<0 or mode not in ('matched','explicit'):
            raise ValueError('Invalid simulation parameters')
        if n*draws//threads>2**30:raise ValueError('Use smaller batches')
        out=np.empty((n,draws,2),np.int32)
        pool=np.empty((n,700),np.int32)
        state=np.empty((n,2),np.uint64)
        self.lib.recorded(n,self.sim.nrows,seed,offset,draws,threads,int(mode=='explicit'),*self.tables,out,pool,state)
        return out,pool,state
    def verify(self,pool,seeds,threads=1,mode='matched',rank=True):
        if mode not in ('matched','explicit') or threads<1 or pool.shape!=(len(seeds),700) or seeds.shape!=(len(seeds),2):
            raise ValueError('Invalid registered audit inputs')
        out=np.empty((len(seeds),2),np.int32)
        self.lib.independent_verify(len(seeds),self.sim.nrows,threads,int(mode=='explicit'),int(rank),*self.tables,pool,seeds,out)
        return out
    def count(self,pool,ids,threads=1):
        ids=np.ascontiguousarray(ids,dtype=np.int32)
        if threads<1 or ids.shape!=(len(pool),) or pool.shape!=(len(ids),700):
            raise ValueError('Invalid count inputs')
        out=np.empty(len(ids),np.int32)
        self.lib.count_rank(len(ids),self.sim.nrows,threads,self.sim.key,pool,ids,out)
        return out
