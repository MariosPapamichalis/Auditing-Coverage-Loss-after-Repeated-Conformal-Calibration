"""Time original-pool rank verification on already public development data only."""
import argparse, hashlib, json, os, platform, subprocess, tempfile
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def stats(times):
    single=times[:,:256]
    per_op=single.reshape(-1,3)
    delta=single-single[:,:,0,None]
    bat=(times[:,256]-times[:,256,0,None])/256
    def fmt(x):return [float(v) for v in x]
    return dict(median_ns=fmt(np.median(per_op,axis=0)),p95_ns=fmt(np.quantile(per_op,.95,axis=0)),
      paired_median_ns=fmt(np.median(delta.reshape(-1,3),axis=0)),paired_p95_ns=fmt(np.quantile(delta.reshape(-1,3),.95,axis=0)),paired_block_median_p10_p90_ns=np.quantile(np.median(delta,axis=1),[.1,.9],axis=0).tolist(),median_paired_batched_ns=fmt(np.median(bat,axis=0)))
def bench(source,tag):
    source=Path(source)
    arrays=np.load(source)
    x,cost,risk=arrays['scores'],arrays['cost'],arrays['risk']
    assert x.ndim==2 and x.shape[1]==5 and x.dtype.kind in 'iu' and cost.shape==risk.shape
    compact=HERE/'inputs'/f'{tag}.npz'
    if source.resolve()!=compact.resolve():np.savez_compressed(compact,scores=x,cost=cost,risk=risk)
    records={}
    with tempfile.TemporaryDirectory() as td:
        d=Path(td);code=d/'bench';tab=d/'input.bin'
        subprocess.run(['g++','-std=c++17','-O3','-march=native',str(HERE/'bench.cpp'),'-o',str(code)],check=True)
        with tab.open('wb') as f:
            np.array([len(x),5,len(cost)],dtype='<i4').tofile(f)
            np.ascontiguousarray(x,dtype='<i4').tofile(f);np.asarray(cost,dtype='<f8').tofile(f);np.asarray(risk,dtype='<f8').tofile(f)
        for N,n,k in [(160,96,91),(700,400,369)]:
            out=d/'times.bin';status=subprocess.run([str(code),str(tab),str(N),str(n),str(k),str(out)],check=True,capture_output=True,text=True)
            times=np.fromfile(out,'<i8').reshape(128,257,3);np.savez_compressed(HERE/'measurements'/f'{tag}_{N}.npz',elapsed_ns=times)
            records[str(N)]={**stats(times),'log':status.stderr.strip()}
    info={'tag':tag,'unit':'ns','methods':['fresh_read','fresh_plus_scan','fresh_plus_sort_and_search'],'environment':{'machine':platform.machine(),'kernel':platform.release(),'compiler':subprocess.check_output(['g++','--version'],text=True).splitlines()[0],'processor':next(l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),'clock':'CLOCK_MONOTONIC_RAW'},'rows':len(x),'source_sha256':digest(source),'compact_input_sha256':digest(compact),'code_sha256':digest(HERE/'bench.cpp'),'results':records}
    (HERE/'measurements'/f'{tag}.json').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps(info,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('tag');args=p.parse_args()
    for directory in ['measurements','inputs']:(HERE/directory).mkdir(exist_ok=True)
    bench(args.source,args.tag)
