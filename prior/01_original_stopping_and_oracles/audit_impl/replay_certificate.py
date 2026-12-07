"""Custodian-only supplement: verify reported menu-minimum width against 199 honest replays.

Inputs contain public release IDs, registered menu and width, original pooled row IDs,
and released model scores. No retry budgets, outcome labels from the scoring key,
search logs or auditor predictions enter this procedure. Its only released output is
a release ID, attainable randomized p-value interval and integrated alarm probability.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from releases import BASE, CAL_ORDER, PRIVATE_SIZE, SUBSET_SIZE, Widths, load

N_REPLAYS = 199
N_POSITIONS = N_REPLAYS + 1
ALARM_POSITIONS = 10
assert ALARM_POSITIONS / N_POSITIONS == .05


def packed(mask):
    return np.packbits(mask, axis=-1, bitorder='little').view(np.uint64)


def random_subsets(rng, source):
    # Each row of a separate permutation is independent. Take its first n rows.
    permutations = rng.permuted(source, axis=1)
    mask = np.zeros_like(permutations, dtype=bool)
    np.put_along_axis(mask, permutations[:, :SUBSET_SIZE], True, axis=1)
    return packed(mask)


def lower_rank_counts(replays, width_by_score, width):
    # For each score j, an order statistic has feature width < w exactly when
    # at least k of the sampled cases have width < w. Taking the smallest
    # width across the legitimate menu means at least one j meets this test.
    predicates = np.stack((width_by_score < width, width_by_score <= width))
    cuts = packed(predicates)
    matches = np.bitwise_count(replays[:, None, None, :] & cuts[None, :, :, :])
    reached = (matches.sum(axis=-1, dtype=np.uint16) >= CAL_ORDER).any(axis=-1)
    strict, weak = reached.sum(axis=0)
    return int(strict), int(weak)


def test_counts():
    rng = np.random.default_rng(120695)
    source = np.tile(np.arange(PRIVATE_SIZE, dtype=np.int16), (29, 1))
    sampled = rng.permuted(source, axis=1)[:, :SUBSET_SIZE]
    mask = np.zeros(source.shape, dtype=bool)
    np.put_along_axis(mask, sampled, True, axis=1)
    menus = rng.integers(10, size=(5, PRIVATE_SIZE))
    scores = menus[:, sampled]
    actual = np.partition(scores, CAL_ORDER - 1, axis=-1)[:, :, CAL_ORDER - 1].min(axis=0)
    for w in range(10):
        got = lower_rank_counts(packed(mask), menus, w)
        expected = (int((actual < w).sum()), int((actual <= w).sum()))
        assert got == expected, (got, expected)


def lattice_units(width, n_features):
    raw = np.asarray(width) * n_features
    ints = np.rint(raw)
    if not np.all(np.abs(ints - raw) <= 1e-6):
        raise ValueError('Public width is not an exact mean set size')
    return ints.astype(np.int32)


def verify(dataset):
    stage = 'test'
    public = pd.read_csv(BASE/'audit_results'/f'{dataset}_{stage}_blind.csv.gz',
                         usecols=['release_id', 'menu', 'public_width'], dtype={'release_id': str})
    with np.load(BASE/'audit_private'/f'{dataset}_{stage}_replay.npz', allow_pickle=False) as f:
        original_rows = f['local_rows']
        ids, bundle_index = f['release_id'], f['bundle_index']
    with np.load(BASE/'audit_private'/f'{dataset}_partition.npz', allow_pickle=False) as f:
        features, reservoir = f['features'], f['eval_private']
    public = public.set_index('release_id').loc[ids]
    if len(public) != len(ids) or public.index.has_duplicates or not np.array_equal(public.index, ids):
        raise ValueError('Malformed release linkage')
    public_widths = lattice_units(public.public_width, len(features))
    pool = load(dataset)
    lookup = Widths(pool, features, reservoir)
    lookup_widths = lattice_units(lookup.at(pool.true_scores[reservoir]), len(features))
    local_lookup = np.full((pool.n, len(pool.names)), -1, dtype=np.int32)
    local_lookup[reservoir] = lookup_widths
    menus = dict(pool.menus)
    del pool, lookup, lookup_widths

    order = np.argsort(bundle_index)
    cuts = np.flatnonzero(np.diff(bundle_index[order])) + 1
    grouped = np.split(order, cuts)
    if len(grouped) != len(original_rows):
        raise ValueError('Inconsistent grouping')
    names = public.menu.to_numpy()
    lo = np.zeros(len(ids), dtype=np.int16)
    hi = np.zeros(len(ids), dtype=np.int16)
    rng = np.random.default_rng(np.random.SeedSequence([8142027, ('cifar', 'imagenet').index(dataset), N_REPLAYS]))
    source = np.tile(np.arange(PRIVATE_SIZE, dtype=np.int16), (N_REPLAYS, 1))
    for bundle_no, (rows, selected) in enumerate(zip(original_rows, grouped)):
        assert np.all(bundle_index[selected] == bundle_no)
        local = local_lookup[rows].T
        if local.min() < 0:
            raise ValueError('Registered pool falls outside declared reservoir')
        sample = random_subsets(rng, source)
        for name, menu in menus.items():
            idx = selected[names[selected] == name]
            local_menu = local[np.asarray(menu)]
            for w in np.unique(public_widths[idx]):
                target = idx[public_widths[idx] == w]
                lt, le = lower_rank_counts(sample, local_menu, w)
                lo[target], hi[target] = 1 + lt, 1 + le
    if not np.all((lo >= 1) & (lo <= hi) & (hi <= N_POSITIONS)):
        raise ValueError('Tie-block rank is invalid')
    detection = np.clip((ALARM_POSITIONS - lo + 1) / (hi - lo + 1), 0., 1.)
    output = pd.DataFrame({'release_id': ids, 'p_rank_min': lo / N_POSITIONS,
                           'p_rank_max': hi / N_POSITIONS, 'alarm_probability': detection})
    dest = BASE/'audit_results'/f'{dataset}_test_replay_certificate.csv.gz'
    output.to_csv(dest, index=False, compression={'method':'gzip', 'mtime':0})
    print(f'{dataset}: verified {len(output)} releases; {N_REPLAYS} fresh random subsets per registered pool', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['cifar','imagenet','check'])
    args = parser.parse_args()
    test_counts()
    if args.dataset != 'check':
        verify(args.dataset)
