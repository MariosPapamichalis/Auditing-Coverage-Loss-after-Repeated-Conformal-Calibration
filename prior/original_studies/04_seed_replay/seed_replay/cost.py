"""Single-core timings on identical streams of registered pools and published releases.

All enrolled scores and public mean-width tables are cached per checkpoint. Pool-row
identities are given; the timed rank check still computes the verified count. The
timed replay starts with those same pools and the logged pre-calibration state.
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from imagenet_transfer.sampler import Simulator
from imagenet_transfer.study import flags
from seed_replay.core import SeedReplay

SEED = 46113391
GROUPS = 4096
REPETITIONS = 15


def stats(values):
    # Repetition-to-repetition dispersion conditional on stream, hardware and caches.
    a = np.asarray(values)
    return dict(median=float(np.median(a)), q25=float(np.quantile(a, .25)),
                q75=float(np.quantile(a, .75)), minimum=float(a.min()), maximum=float(a.max()))


def load_inputs(bench, sim):
    with np.load(sim.run / 'bank.npz') as b, np.load(sim.run / 'development_outcomes.npz') as dev, np.load(sim.run / 'outcomes.npz') as final:
        dev_values = np.sort(np.concatenate([b['dev_scores'], dev['sorted_scores']]), axis=0)
        def lookup(ref):
            return np.concatenate([100 * np.searchsorted(ref[:, j], b['eval_scores'][:, j], side='right') / len(ref) for j in range(5)])
        proxy = lookup(dev_values)
        coverage = lookup(final['sorted_scores'])
    phi = np.load(ROOT / 'strategic_game' / 'score_auditor.npz')['phi']
    offset = float(np.load(ROOT / 'strategic_game' / 'shadow_score.npz')['pivot'])
    threshold = 0 if bench == 'cifar100' else json.loads((ROOT / 'imagenet_transfer' / 'calibration.json').read_text())['oracle']
    return proxy, coverage, phi, offset, threshold


def measure(bench, mode):
    sim = Simulator(ROOT / 'prospective' / 'runs' / bench)
    replay = SeedReplay(sim)
    proxy, coverage, phi, offset, threshold = load_inputs(bench, sim)
    candidates, pools, seeds = replay.bank(GROUPS, SEED, draws=20, threads=1, mode=mode)
    ids, ranks = candidates[:, :, 0], candidates[:, :, 1]
    def prob(ids, ranks):
        return np.clip(flags(phi, ids, ranks, coverage[ids], sim.nrows) - threshold, 0, 1)
    utility = (1-prob(ids, ranks)) * (proxy[ids[:, :1]] - proxy[ids] - offset)
    selected = utility.argmax(axis=1)
    row = np.arange(GROUPS)
    published = np.ascontiguousarray(ids[row, selected])
    expected_rank = ranks[row, selected]
    expected_first = candidates[:, 0, 0]
    uniforms = np.random.default_rng(SEED + 1).random(GROUPS)
    def rank_only():
        return replay.count(pools, published, threads=1)
    def rank_decide():
        return uniforms < prob(published, rank_only())
    def verify():
        result = replay.verify(pools, seeds, threads=1, mode=mode, rank=False)
        return result[:, 0] != published
    methods = dict(rank_count=rank_only, rank_full=rank_decide, replay=verify)
    assert np.array_equal(rank_only(), expected_rank)
    assert np.array_equal(rank_decide(), uniforms < prob(published, expected_rank))
    assert np.array_equal(verify(), expected_first != published)
    # Change order every repetition; use actual thread CPU to reduce sensitivity to co-tenants.
    records = {name:dict(cpu_us=[], wall_us=[]) for name in methods}
    for rep in range(REPETITIONS):
        names = list(methods)
        if rep % 2:
            names.reverse()
        names = np.roll(names, rep % len(names))
        for name in names:
            fn = methods[name]
            cpu0 = time.thread_time_ns()
            t0 = time.perf_counter_ns()
            val = fn()
            dt = time.perf_counter_ns() - t0
            dcpu = time.thread_time_ns() - cpu0
            assert len(val) == GROUPS
            records[name]['cpu_us'].append(dcpu / (1000*GROUPS))
            records[name]['wall_us'].append(dt / (1000*GROUPS))
    summary = {name:{key:stats(val) for key,val in measures.items()} for name,measures in records.items()}
    med = {name:result['cpu_us']['median'] for name,result in summary.items()}
    return dict(summary=summary, raw=records, groups=GROUPS, seed=SEED, mode=mode,
                registered_pool_bytes=pools.nbytes, stored_seed_bytes_per_release=seeds.nbytes//GROUPS,
                changed_fraction=float(np.mean(published != expected_first)),
                replay_minus_full_rank_cpu_us=med['replay']-med['rank_full'],
                replay_divided_by_full_rank_cpu=med['replay']/med['rank_full'])


def main():
    args = sys.argv[1:]
    mode = args[0] if args else 'matched'
    allowed = sorted(os.sched_getaffinity(0)); cpu = max(allowed)
    os.sched_setaffinity(0, {cpu})
    cpu_model = next(line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name'))
    out = dict(logical_cpu=cpu, model=cpu_model, compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],
               python=platform.python_version(), numpy=np.__version__, repetitions=REPETITIONS, units='microseconds per release',
               cpu_clock='thread_time_ns', wall_clock='perf_counter_ns', scope='warm cached score/width tables, registered pools in RAM; no model forward passes, persistence or transport',
               benchmarks={name:measure(name, mode) for name in ('cifar100','imagenet')})
    outfile = ROOT / 'seed_replay' / ('cost_'+mode+'.json')
    outfile.write_text(json.dumps(out,indent=2)+'\n')
    for bench, res in out['benchmarks'].items():
        print(bench, {k:v['cpu_us'] for k,v in res['summary'].items()},res['replay_divided_by_full_rank_cpu'])
if __name__ == '__main__':
    main()
