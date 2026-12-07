"""Time single-core benchmark cache regeneration and compare each array with its archive.

Run each benchmark in a fresh process pinned to one CPU. Timed region starts
with existing local classifier outputs, includes the original benchmark's
outcome/partition preparation and compressed writes, and excludes imports
and the post-hoc equality checks. The score and width lookup arrays needed
in the replay are reported separately.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'prospective'),str(ROOT/'prospective/in_inputs')]
import generator
import prepare_large

def run(name):
    run=ROOT/'prospective'/'runs'/name
    with tempfile.TemporaryDirectory() as tmp:
        directory=Path(tmp)
        start=time.perf_counter()
        cpu=time.process_time()
        if name=='cifar100':
            generator.prepare(ROOT/'prospective/cifar_inputs/scores.npz','logits',directory,20261206)
        else:
            prepare_large.prepare(ROOT/'prospective/in_inputs/imagenet_convnext.npz',directory,20261206)
        wall=time.perf_counter()-start
        cpu=time.process_time()-cpu
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        comparisons={}
        for p in sorted(directory.glob('*.npz')):
            with np.load(p) as fresh,np.load(run/p.name) as archived:
                assert set(fresh.files)==set(archived.files)
                for key in fresh.files:
                    x,y=fresh[key],archived[key]
                    if not np.array_equal(x,y):
                        raise ValueError((name,p.name,key,x.shape,y.shape))
                    comparisons[p.name+'/'+key]=dict(shape=list(x.shape),dtype=str(x.dtype),sha256=hashlib.sha256(x.tobytes()).hexdigest())
        with np.load(directory/'bank.npz') as data:
            cache_bytes=data['eval_scores'].nbytes+data['eval_widths'].nbytes
            scores=data['eval_scores'];widths=data['eval_widths']
            np.savez_compressed(directory/'active.npz',scores=scores,widths=widths)
        return dict(dataset=name,wall_s=wall,process_cpu_s=cpu,peak_process_rss_kib=rss,
                    replay_lookup_payload_bytes=cache_bytes,replay_lookup_npz_bytes=(directory/'active.npz').stat().st_size,
                    archived_full_bank_npz_bytes=(run/'bank.npz').stat().st_size,arrays_checked=comparisons,
                    affinity=sorted(os.sched_getaffinity(0)),includes='loading local predictions, score and public width computation, private lookup construction, outcome/partition generation, compressed writes',excludes='network, inference, interpreter/imports, post-run comparisons; no disk flush requested')
if __name__=='__main__':
    c=argparse.ArgumentParser();c.add_argument('name',choices=['cifar100','imagenet']);opt=c.parse_args()
    out=run(opt.name)
    (ROOT/'seed_replay'/('prep_'+opt.name+'.json')).write_text(json.dumps(out,indent=2))
    print({k:v for k,v in out.items() if k!='arrays_checked'})
