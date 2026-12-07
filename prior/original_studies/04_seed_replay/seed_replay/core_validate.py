"""Independent verification checks on the two measured release laws."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from imagenet_transfer.sampler import Simulator
from seed_replay.core import SeedReplay

def run():
    output={}
    for dataset in ('cifar100','imagenet'):
        s=Simulator(ROOT/'prospective'/'runs'/dataset)
        engine=SeedReplay(s)
        n=5000
        base=995382112
        draws=20
        reference=s.bank(n,base,draws,threads=3)
        rows={}
        for mode in ('matched','explicit'):
            b,h,k=engine.bank(n,base,draws,3,0,mode)
            v=engine.verify(h,k,2,mode)
            rank_only=engine.count(h,b[:,0,0],3)
            assert np.array_equal(v,b[:,0])
            assert np.array_equal(rank_only,v[:,1])
            assert np.array_equal(engine.verify(h,k,3,mode,rank=False)[:,0],v[:,0])
            b2,h2,k2=engine.bank(97,base,draws,1,61,mode)
            for t1,t2 in zip((b,h,k),(b2,h2,k2)):
                assert np.array_equal(t1[61:158],t2)
            if mode=='matched':assert np.array_equal(reference,b)
            changed=b[:,:,0]!=b[:,:1,0]
            replay_flags=b[:,:,0]!=v[:,:1]
            assert np.array_equal(changed,replay_flags)
            rows[mode]=dict(n_pools=n,compared_attempts=n*draws,first_artifact_and_rank_exact=int(np.all(v==b[:,0],axis=1).sum()),changed_artifacts_flagged=int((changed&replay_flags).sum()),unchanged_flagged=int((~changed&replay_flags).sum()),single_thread_chunk_match=True,controls_seed=base,first_seed_bytes=int(k[0].nbytes),stream_match=(mode=='matched'))
        output[dataset]=rows
    path=ROOT/'seed_replay/core_validation.json'
    path.write_text(json.dumps(output,indent=2)+'\n')
    print(path.read_text())
if __name__=='__main__':run()
