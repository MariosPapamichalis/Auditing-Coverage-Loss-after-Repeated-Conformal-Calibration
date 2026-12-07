"""Exploratory score-only and public floor alternatives for the original paired designs.

The exploratory menu was frozen after the primary run. Each alternative is
locked on development. Its held-out 90% interpolation is a descriptive
comparison of operating curves, restricted to the locked public floor.
"""
import argparse
import gc
import json
import numpy as np

from run_pilot import (OUT, TARGET, LEVELS, N_ATT, N_PILOT, Outcome, Rules,
                       candidates, cp_rank, dump, finalize_method, load_pool,
                       local_samples, partition, pick, summary_one, width_stack)
from selector import choose_from_widths
from uncertainty import paired_uncertainty

FLOORS = (.86, .875, .885, .895, .90, .905, .91)


def curves_for(pool, ref, local, which):
    menu = np.asarray(pool.menus[which])
    ranks = np.ceil((N_ATT+1)*LEVELS-1e-9).astype(int)-1
    raw = local['minimum'][:, ranks][:, :, menu]
    per = 2 * local['pairs']
    floor_index = {q: int(np.ceil(N_PILOT*q-1e-9))-1 for q in FLOORS}
    thresholds = {q: [] for q in (None, *FLOORS)}
    indices = {q: [] for q in thresholds}
    for h, ids in enumerate(local['pilots']):
        pilot = np.sort(pool.true_scores[ids][:, menu], axis=0)
        priority = width_stack(ref, pilot[cp_rank(N_PILOT)-1], menu)
        trial = raw[h*per:(h+1)*per]
        raw_sizes = width_stack(ref, trial, menu)
        for q in thresholds:
            if q is None:
                deployed, sizes = trial, raw_sizes
            else:
                floor = pilot[floor_index[q]]
                deployed = np.maximum(trial, floor)
                # Each score's set size is monotone in its own threshold.
                sizes = np.maximum(raw_sizes, width_stack(ref, floor, menu))
            selected = pick(deployed, choose_from_widths(sizes, priority), menu)
            indices[q].append(selected.j)
            thresholds[q].append(selected.t)
    return {('score_only' if q is None else f'floor_{q}'):
                Rules(np.concatenate(indices[q]), np.concatenate(thresholds[q]))
            for q in thresholds}


def lock(summaries):
    all_options = []
    for key, summary in summaries.items():
        opts = candidates(summary, LEVELS, np.ones(len(LEVELS), dtype=bool))
        for opt in opts:
            opt['key'] = key
        all_options += opts
    score_only = min((v for v in all_options if v['key'] == 'score_only'),
                     key=lambda v: (abs(v['coverage']-TARGET), v['width']))
    floor = min((v for v in all_options if v['key'] != 'score_only'),
                key=lambda v: (abs(v['coverage']-TARGET)>1e-6,
                               abs(v['coverage']-TARGET), max(0., TARGET-v['identity']), v['width']))
    return dict(score_only=score_only, floor=floor)


def matched(rule, cfg):
    opts = candidates(rule, LEVELS, np.ones(len(LEVELS),dtype=bool))
    bracketed = [c for c in opts if c['i'] != c['k'] or abs(c['coverage']-TARGET) < 1e-10]
    if not bracketed:
        return None
    best = min(bracketed, key=lambda c: abs(c['level']-cfg['level']))
    return dict(best, key=cfg['key'])


def modsel_comparator(dataset, which):
    stem=OUT / f'{dataset}_{which}_modsel'
    obj=json.loads(stem.with_suffix('.json').read_text())
    grid=list(obj['at_levels'].items())
    with np.load(stem.with_suffix('.npz')) as data:
        for (lo,slo),(hi,shi) in zip(grid[:-1],grid[1:]):
            if slo['cov'] <= TARGET <= shi['cov'] and shi['cov']>slo['cov']:
                f=(TARGET-slo['cov'])/(shi['cov']-slo['cov'])
                return dict(locked=dict(size=obj['size'],cov=obj['cov']),
                            matched=dict(size=(1-f)*slo['size']+f*shi['size'],cov=TARGET)), {
                                'locked_g':data['g'], 'locked_i':data['i'],
                                'matched_g':(1-f)*data['g'+lo]+f*data['g'+hi],
                                'matched_i':(1-f)*data['i'+lo]+f*data['i'+hi]}
    raise RuntimeError('The published baseline did not bracket 90% coverage')


def run(dataset):
    pool=load_pool(dataset)
    parts=partition(len(pool.true_scores), dataset)
    ref=pool.widths(parts['features'])
    locks={}
    filename=OUT / f'{dataset}_alternative_locked.json'
    for stage in ('dev','eval'):
        print(dataset,stage,'starting',flush=True)
        local=local_samples(pool,parts,stage,dataset)
        rows=parts[stage+'_out']
        outcome=Outcome(pool,rows)
        for which in ('near','diverse'):
            curves=curves_for(pool,ref,local,which)
            summaries={k:summary_one(v,outcome) for k,v in curves.items()}
            if stage=='dev':
                locks[which]=lock(summaries)
                print(dataset,which,'locked',locks[which],flush=True)
                continue
            comp, comp_arr = modsel_comparator(dataset,which)
            rows_out={'published_modsel':comp}
            arrays={}
            for method,cfg in locks[which].items():
                summary=summaries[cfg['key']]
                row={'key':cfg['key'],'tested_coverage_range':[float(min(summary['cov'])),float(max(summary['cov']))]}
                for kind, choice in [('locked',cfg),('matched',matched(summary,cfg))]:
                    if choice is None:
                        row[kind]=None
                        continue
                    z,g,i=finalize_method(pool,rows,local,outcome,curves,choice)
                    z['work_level']=choice['level']
                    z['paired_vs_modsel']=paired_uncertainty(g,comp_arr[kind+'_g'],i,comp_arr[kind+'_i'])
                    arrays[f'{method}_{kind}_g']=g
                    arrays[f'{method}_{kind}_i']=i
                    row[kind]=z
                rows_out[method]=row
            rows_out['comparison_note']='The achieved-coverage comparison interpolates test curves for description only. Its two-way paired standard errors treat interpolation weights as fixed.'
            rows_out['score_only_curve']=summaries['score_only']
            rows_out['locked_floor_curve']=summaries[locks[which]['floor']['key']]
            dump(OUT/f'{dataset}_{which}_alternative.json',rows_out)
            np.savez_compressed(OUT/f'{dataset}_{which}_alternative_paired.npz',**arrays)
            print(dataset,which,'finished', flush=True)
        if stage=='dev':
            dump(filename,locks)
        del local,outcome,curves,summaries
        gc.collect()


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dataset',choices=('cifar','imagenet'))
    run(p.parse_args().dataset)
