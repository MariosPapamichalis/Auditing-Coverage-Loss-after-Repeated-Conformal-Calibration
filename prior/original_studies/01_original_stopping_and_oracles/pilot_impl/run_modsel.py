"""Evaluate exact ModSel-CP on the frozen pooled local rows of the main pilot."""
import argparse
import json
import numpy as np

from run_pilot import OUT, load_pool
from valid_baseline import cp_rank, evaluate_modsel_trials, modsel_cutoffs


def check_against_label_enumeration(pool, bank, ids, local, rows, coverage, covered, sizes):
    ids = sorted(ids)
    n = len(local)
    k = cp_rank(n, coverage)
    ordered = np.sort(pool.true_scores[local][:, ids], axis=0)
    low, high = ordered[k-2:k]
    # Directly implement the augmented-score selection for each hypothetical
    # label. Class rank ordering permits a full comparison of these test sets.
    best = np.full((len(rows), pool.k), np.inf)
    inside = np.zeros_like(best, dtype=bool)
    for i, j in enumerate(ids):
        proposed = pool.by_rank(rows, j).astype(np.float64)
        cost = bank.mean(j, np.clip(proposed, low[i], high[i]))
        wins = cost < best
        inside[wins] = (proposed <= high[i])[wins]
        best[wins] = cost[wins]
    if not np.array_equal(inside.sum(axis=1), sizes) or not np.array_equal(
        inside[np.arange(len(rows)), pool.true_rank[rows]], covered
    ):
        raise AssertionError("ModSel disagreement with direct transductive label enumeration")


def run(dataset):
    idx = np.load(OUT / f'{dataset}_eval_indices.npz')
    features, out, locals_ = idx['features'], idx['out'], idx['local_rows']
    groups = len(idx['public'])
    pool = load_pool(dataset)
    bank = pool.widths(features)
    for menu in ('near', 'diverse'):
        ids = pool.menus[menu]
        rows = {}
        all_arrays = {}
        for cov in (.88, .89, .90, .91, .92):
            tag = str(round(100 * cov))
            cutoffs = np.asarray([
                modsel_cutoffs(pool.true_scores[local], ids, bank, coverage=cov)
                for local in locals_
            ])
            covered, sizes = evaluate_modsel_trials(pool, out, ids, cutoffs)
            nc = min(12, len(out))
            for ii in (0, len(locals_)//2):
                check_against_label_enumeration(
                    pool, bank, ids, locals_[ii], out[:nc], cov, covered[ii,:nc], sizes[ii,:nc]
                )
            fit = np.column_stack((sizes.mean(1), covered.mean(1)))
            g = fit.reshape(groups, -1, 2).mean(1)
            i = np.column_stack((sizes.mean(0), covered.mean(0)))
            rows[tag] = dict(
                nominal_coverage=cov, size=float(sizes.mean()), cov=float(covered.mean()),
                identical_cutoff_vector=float(np.all(cutoffs[::2] == cutoffs[1::2], axis=1).mean()),
                identical_on_all_outcome_rows=float(np.all(sizes[::2] == sizes[1::2], axis=1).mean()),
                equal_set_on_random_outcome_row=float((sizes[::2] == sizes[1::2]).mean()),
            )
            all_arrays['g'+tag] = g
            all_arrays['i'+tag] = i
            all_arrays['cutoffs'+tag] = cutoffs
            if tag == '90':
                all_arrays.update(g=g, i=i)
            print(dataset, menu, tag, rows[tag], flush=True)
            del covered, sizes
        path = OUT / f'{dataset}_{menu}_modsel'
        summary = dict(rows['90'], at_levels=rows, dataset=dataset, menu=menu,
                       trials=int(len(locals_)), groups=groups, outcomes=len(out),
                       unique_local_examples_per_fit=locals_.shape[1], feature_sample=len(features),
                       score_ids=list(ids), tie_priority='ascending numerical score ID',
                       objective='external feature-sample mean cardinality',
                       method='pooled ModSel-CP with fixed external size objective',
                       reference='https://arxiv.org/html/2408.07066v3',
                       agreement_note='Exact equality of cutoff vectors suffices for map identity. '
                                      'Equality on all outcome rows measures empirical identity only.')
        path.with_suffix('.json').write_text(json.dumps(summary, indent=2))
        np.savez_compressed(path.with_suffix('.npz'), **all_arrays)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', choices=('cifar','imagenet'))
    run(parser.parse_args().dataset)
