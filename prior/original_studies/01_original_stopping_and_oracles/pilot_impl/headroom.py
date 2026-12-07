"""Held-out auxiliary forecast of raw post-selection coverage loss.

For a fixed budget N and B overlapping draws of n points, simulate quantile
fluctuations from development-estimated indicator covariance. The main
evaluation uses the frozen score definitions on disjoint calibration/outcome
splits. No outcome from the evaluation partition determines the forecast.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np


N_LOCAL = 700
N_DRAW = 400
B = 20
K = int(np.ceil((N_DRAW + 1) * .90))
TRIALS = 384


def splits(total, seed):
    order = np.random.default_rng(seed).permutation(total)
    shares = [.08, .09, .09, .15, .15, .18]
    ends = np.cumsum([int(total * s) for s in shares])
    return np.split(order, ends)


def as_float(x):
    return float(np.asarray(x))


def describe(covs, widths, score_ids, fixed):
    out = {}
    for name in covs:
        out[name] = {'coverage': np.mean(covs[name]), 'size': np.mean(widths[name])}
        if name in score_ids:
            ids, counts = np.unique(score_ids[name], return_counts=True)
            out[name]['score_fractions'] = {
                str(s): c / len(score_ids[name]) for s, c in zip(ids, counts)}
    paired = {
        'attempt_loss_any': ('any_1', 'any_20'),
        'attempt_loss_fixed': ('fixed_1', 'fixed_20'),
        'extra_selection_loss_20': ('fixed_20', 'any_20'),
        'total_vs_untuned': ('fixed_1', 'any_20')}
    for name, (before, after) in paired.items():
        v = covs[before] - covs[after]
        out[name] = {'mean': as_float(v.mean()),
                     'mc_se': as_float(v.std(ddof=1) / np.sqrt(len(v)))}
    out['fixed_score'] = int(fixed)
    return out


def summarize(u, w, indices, fixed):
    """u,w are repetitions x B x J; use attempt-major then menu-order ties."""
    row = np.arange(len(u))
    cov, width, selected = {}, {}, {}
    fcol = indices.index(fixed)
    for attempts in [1, B]:
        wu = w[:, :attempts, :].reshape(len(w), -1)
        ci = np.argmin(wu, axis=1)
        uflat = u[:, :attempts, :].reshape(len(u), -1)
        key = f'any_{attempts}'
        cov[key] = uflat[row, ci]
        width[key] = wu[row, ci]
        selected[key] = np.array(indices)[ci % len(indices)]
        ci = np.argmin(w[:, :attempts, fcol], axis=1)
        key = f'fixed_{attempts}'
        cov[key] = u[row, ci, fcol]
        width[key] = w[row, ci, fcol]
    return describe(cov, width, selected, fixed)


def run(raw, labels, kind, dataset, out):
    # ScorePool's seeded uniforms follow the original full-dataset row order.
    from scores import ScorePool
    pool = ScorePool(raw, labels, input_kind=kind, seed=777)
    seed = 94311 if dataset == 'cifar' else 94312
    feature, dp, ep, dc, do, ec, eo = splits(len(labels), seed)
    banks = pool.widths(feature)
    truth = np.asarray(pool.true_scores)
    menus = {k:list(v) for k,v in pool.menus.items() if k in ['near','diverse']}
    sorted_training = np.sort(truth[np.r_[dc, do]], axis=0)
    levels = np.linspace(.70, .995, 591)
    positions = np.clip(np.ceil(levels*len(sorted_training)).astype(int)-1, 0, len(sorted_training)-1)
    qgrid = sorted_training[positions]
    wgrid = np.stack([banks.mean(i, qgrid[:, i]) for i in range(truth.shape[1])], axis=-1)
    level90 = np.abs(levels-.9).argmin()
    # The independent public split fixes the comparator score, before dev/eval calibration.
    fixq = np.sort(truth[dp], axis=0)[int(np.ceil(.9*(len(dp)+1)))-1]
    fixw = np.array([banks.mean(i, q) for i, q in enumerate(fixq)])
    report = {'dataset':dataset, 'n':N_DRAW,'pool':N_LOCAL,'attempts':B,'trials':TRIALS,
              'rank':K,'menus':menus,'results':{}}
    # Pre-generate the dev/evaluation draws so both menus see identical attempts.
    for stage, calpool, fresh, simseed in [('development',dc,do,81362),('evaluation',ec,eo,81363)]:
        rng = np.random.default_rng(simseed)
        rawcuts = np.empty((TRIALS,B,truth.shape[1]), dtype=float)
        for r in range(TRIALS):
            inventory = rng.choice(calpool, N_LOCAL, replace=False)
            keys = rng.random((B,N_LOCAL))
            ids = np.argpartition(keys, N_DRAW-1, axis=1)[:, :N_DRAW]
            rawcuts[r] = np.partition(truth[inventory[ids]], K-1, axis=1)[:,K-1,:]
        width = np.stack([banks.mean(i,rawcuts[:,:,i]) for i in range(truth.shape[1])], axis=-1)
        bank_true = np.sort(truth[fresh], axis=0)
        coverage = np.stack([np.searchsorted(bank_true[:,i],rawcuts[:,:,i],side='right')/len(fresh)
                             for i in range(truth.shape[1])], axis=-1)
        for name, idx in menus.items():
            fixed = idx[np.argmin(fixw[idx])]
            report['results'].setdefault(name, {})[stage] = summarize(coverage[:,:,idx],width[:,:,idx],idx,fixed)
    # Gaussian order-statistic approximation for the held-out pool, using only
    # the development indicators and estimated size-versus-coverage curves.
    indicators = truth[np.r_[dc,do]] <= qgrid[level90][None,:]
    for name, ix in menus.items():
        fixed = ix[np.argmin(fixw[ix])]
        corr = np.corrcoef(indicators[:,ix].astype(float), rowvar=False)
        corr = np.nan_to_num(corr)
        np.fill_diagonal(corr, 1)
        res = report['results'][name]
        res['mean_offdiag_indicator_correlation'] = float(corr[np.triu_indices(len(ix),1)].mean())
        for variant, shape in [('joint',corr),('independent_scores',np.eye(len(ix)))]:
            eig, evec = np.linalg.eigh(shape)
            ch = evec * np.sqrt(np.maximum(0,eig))
            gs = np.random.default_rng(39234)
            # Conservative memory consumption, 8192 realizations per 5-score menu.
            nsim = 8192
            common = gs.normal(size=(nsim,1,len(ix))) @ ch.T
            redraw = gs.normal(size=(nsim,B,len(ix))) @ ch.T
            base = K/(N_DRAW+1)
            u = base + np.sqrt(base*(1-base)) * (
                np.sqrt(1/N_LOCAL-1/len(ec)) * common + np.sqrt(1/N_DRAW-1/N_LOCAL) * redraw)
            w = np.stack([np.interp(u[:,:,j],levels,wgrid[:,s]) for j,s in enumerate(ix)],axis=-1)
            res['forecast_' + variant] = summarize(u,w,ix,fixed)
    def enc(v):
        if isinstance(v,np.generic):
            return v.item()
        raise TypeError(type(v))
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,default=enc,indent=2)+'\n')
    for m, r in report['results'].items():
        print(m, 'indicator corr',round(r['mean_offdiag_indicator_correlation'],3))
        for st in ['development','forecast_joint','forecast_independent_scores','evaluation']:
            rs=r[st]
            print(st, [(k,round(rs[k]['mean']*100,3)) for k in ['attempt_loss_any','attempt_loss_fixed','extra_selection_loss_20']], rs['any_20'].get('score_fractions'))
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('dataset', choices=['cifar','imagenet'])
    p.add_argument('--data',type=Path,default=Path('pilot_data'))
    p.add_argument('--out',type=Path)
    a = p.parse_args()
    data = a.data/a.dataset
    if a.dataset == 'cifar':
        f, y, kind='cifar100_test_set_pyx.npy','cifar100_test_set_original_labels.npy','probabilities'
    else:
        f, y, kind='logits.npy','labels.npy','logits'
    out = a.out or Path('pilot_results')/('headroom_'+a.dataset+'.json')
    run(np.load(data/f,mmap_mode='r'),np.load(data/y).ravel(),kind,a.dataset,out)
