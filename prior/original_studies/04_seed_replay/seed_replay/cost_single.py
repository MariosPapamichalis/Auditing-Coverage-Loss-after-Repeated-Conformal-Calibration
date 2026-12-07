"""Single-release calls on cached inputs, separate from batched kernel throughput."""
import json
import os
import time
from pathlib import Path
import numpy as np
from cost import ROOT, SEED, Simulator, SeedReplay, flags, load_inputs, stats

GROUPS = 1536
REPEATS = 5

def measure(bench):
    sim = Simulator(ROOT / 'prospective' / 'runs' / bench)
    replay = SeedReplay(sim)
    proxy, coverage, phi, offset, threshold = load_inputs(bench, sim)
    cases, pools, states = replay.bank(GROUPS, SEED, draws=20,threads=1,mode='matched',offset=4096)
    ids, ranks = cases[:,:,0], cases[:,:,1]
    def reject(ids,rank):
        return np.clip(flags(phi,ids,rank,coverage[ids],sim.nrows)-threshold,0,1)
    choice=((proxy[ids[:,:1]]-proxy[ids]-offset)*(1-reject(ids,ranks))).argmax(1)
    row=np.arange(GROUPS);published=np.ascontiguousarray(ids[row,choice])
    coins=np.random.default_rng(SEED+3).random(GROUPS)
    def count(i):
        return int(replay.count(pools[i:i+1],published[i:i+1],threads=1)[0])
    def rank_decide(i):
        x=published[i:i+1]
        rank=replay.count(pools[i:i+1],x,threads=1)
        return bool(coins[i]<reject(x,rank)[0])
    def rank_scalar(i):
        # Identical bilinear interpolation written for one submission at a time.
        k=count(i);idx=int(published[i]);c=float(coverage[idx])
        u=min(50.9999,max(0.,(c-80)*3));v=min(38.9999,max(0.,(k-592)*.5))
        left=int(u);bottom=int(v);key=left*40+bottom+(idx//sim.nrows)*2080
        u-=left;v-=bottom
        raw=(1-v)*((1-u)*phi[key]+u*phi[key+40])+v*((1-u)*phi[key+1]+u*phi[key+41])
        return bool(coins[i]<min(1.,max(0.,raw-threshold)))
    def seed_decide(i):
        result=replay.verify(pools[i:i+1],states[i:i+1],threads=1,mode='matched',rank=False)
        return bool(result[0,0]!=published[i])
    def call_all(fn):
        return np.fromiter((fn(i) for i in range(GROUPS)),dtype=np.int32,count=GROUPS)
    fns=dict(rank_count=count,rank_full=rank_decide,rank_full_scalar=rank_scalar,replay=seed_decide)
    expected=dict(rank_count=ranks[row,choice],rank_full=coins<reject(published,ranks[row,choice]),replay=ids[:,0]!=published)
    expected["rank_full_scalar"]=expected["rank_full"]
    for key,fn in fns.items(): assert np.array_equal(call_all(fn),expected[key])
    raw={key:{'cpu_us':[],'wall_us':[]} for key in fns}
    for n in range(REPEATS):
        order=np.roll(list(fns) if n%2==0 else list(fns)[::-1],n)
        for key in order:
            cpu=time.thread_time_ns();wall=time.perf_counter_ns()
            result=call_all(fns[key])
            dt=time.perf_counter_ns()-wall;dc=time.thread_time_ns()-cpu
            assert np.array_equal(result,expected[key])
            raw[key]['cpu_us'].append(dc/(1000*GROUPS))
            raw[key]['wall_us'].append(dt/(1000*GROUPS))
    summary={key:{metric:stats(v) for metric,v in data.items()} for key,data in raw.items()}
    return dict(raw=raw,summary=summary)
if __name__=='__main__':
    cpu=max(os.sched_getaffinity(0));os.sched_setaffinity(0,{cpu})
    result=dict(logical_cpu=cpu,mode='matched',groups=GROUPS,seed=SEED,offset=4096,repetitions=REPEATS,
                units='microseconds per release',scope='separate single-item Python calls, cached score/width tables, in-memory ordered pool and logged generator state, no I/O or network',
                benchmarks={b:measure(b) for b in ('cifar100','imagenet')})
    (Path(__file__).resolve().parent/'cost_single.json').write_text(json.dumps(result,indent=2)+'\n')
    for key,data in result['benchmarks'].items():
        print(key,{k:(round(v['cpu_us']['median'],3),round(v['wall_us']['median'],3)) for k,v in data['summary'].items()})
