"""Expose the five correlated, separately calibrated scores in each draw.

All outputs are (canonical score/cutoff ID, verified inclusive count). A bundle
has twenty fresh 400-of-700 draws from the same pool. Matched RNG streams make
its within-attempt width winners identical to Simulator.bank.
"""
import ctypes
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from numpy.ctypeslib import ndpointer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from oracle_harm.sim import Simulator


def compile_extended_sampler():
    # Share the original sampler's whole implementation. Extend only its output
    # projection inside the already calibrated five-score loop.
    original = (ROOT / 'oracle_harm' / 'sim.cpp').read_text()
    changes = {
        'inline Rule draw(Random &r) {':
            'inline Rule draw(Random &r, I* per_score=nullptr) {',
        'int w=width[raw];':
            'int w=width[raw];\n            if(per_score){per_score[2*j]=canon[raw];per_score[2*j+1]=N-prev[j][pos];}',
        'if(mode==1) {':
            '''if(mode==2) {
            for(int t=0;t<bank;t++)
                pool.draw(rng, output + (int64_t(i)*bank+t)*2*J);
        } else if(mode==1) {'''
    }
    for before,after in changes.items():
        if original.count(before) != 1:
            raise ValueError('The reference simulator has changed')
        original = original.replace(before,after)
    digest = hashlib.sha256(original.encode()).hexdigest()[:18]
    lib_path = Path(tempfile.gettempdir()) / f'group_audit_{digest}.so'
    if not lib_path.exists():
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/'all.cpp'
            obj=Path(tmp)/'all.so'
            src.write_text(original)
            subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC','-fopenmp',
                            str(src),'-o',str(obj)],check=True)
            obj.replace(lib_path)
    lib=ctypes.CDLL(str(lib_path))
    fn=lib.simulate
    fn.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_uint64,ctypes.c_uint64,
                 ctypes.c_int,ctypes.c_int,ctypes.c_int]+[
                     ndpointer(np.int32,flags='C_CONTIGUOUS')]*4+[
                     ndpointer(np.int16,flags='C_CONTIGUOUS')]
    fn.restype=None
    return fn


class AllCandidates(Simulator):
    def __init__(self):
        super().__init__()
        self.draw_all=compile_extended_sampler()

    def full(self,n,seed,attempts=20,threads=1,offset=0):
        if min(n,attempts,threads)<=0 or offset<0 or n*attempts//threads>2**30:
            raise ValueError('Invalid range or oversized batch')
        out=np.empty((n,attempts,5,2),np.int16)
        self.draw_all(n,self.nrows,seed,offset,2,attempts,threads,
                      self.order,self.key,self.wints,self.canon,out)
        return out


if __name__=='__main__':
    import json
    sim=AllCandidates()
    seed=5417092
    n=12000
    x=sim.full(n,seed,threads=2)
    w=sim.width[x[:,:,:,0]]
    win=np.argmin(w,axis=2)
    selected=np.take_along_axis(x,win[:,:,None,None],axis=2)[:,:,0,:]
    declared=sim.bank(n,seed,20,threads=1)
    assert np.array_equal(selected,declared)
    assert np.array_equal(x[282:377],sim.full(95,seed,offset=282,threads=1))
    assert np.all(sim.score[x[:,:,:,0]]==np.arange(5)[None,None,:])
    assert x[:,:,:,1].min()>=361 and x[:,:,:,1].max()<=700
    r={'n':n,'seed':seed,'matched_width_winners':n*20,
       'all_5_candidates_exposed':True,'thread_and_chunk_invariance':True}
    print(json.dumps(r))
    (Path(__file__).parent/'validation.json').write_text(json.dumps(r,indent=2)+'\n')
