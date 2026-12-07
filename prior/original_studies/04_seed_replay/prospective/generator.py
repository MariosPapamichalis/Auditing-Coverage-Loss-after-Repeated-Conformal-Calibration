"""Generate matched conformal releases without evaluating held-out coverage.

Each generation stage reads public width and private calibration data only. A separate
command looks up coverage after predictions have been frozen. Inputs need one
multiclass output vector and one original class index per example.
"""
from __future__ import annotations

import argparse
import ctypes
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from numpy.ctypeslib import ndpointer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'pilot_impl'))
from scores import ScorePool

MENU_NAMES = ('lac', 'lac_t2', 'aps', 'raps_05', 'saps')
COLUMNS = ['bundle', 'first_score', 'first_cutoff', 'first_width', 'first_rank',
           'score', 'cutoff', 'width', 'rank']
ENROLLED = 700
N_SCORES = len(MENU_NAMES)


def load_predictions(path, kind, prediction_key=None, label_key=None):
    keys = ([prediction_key] if prediction_key else
            (['logits', 'raw', 'scores'] if kind == 'logits' else
             ['probabilities', 'probs', 'prob', 'raw', 'scores']))
    labels = [label_key] if label_key else ['labels', 'y', 'targets']
    if path.is_dir():
        def read(options):
            for k in options:
                f = path / (k + '.npy')
                if f.is_file():
                    return np.load(f, mmap_mode='r', allow_pickle=False)
            raise FileNotFoundError(f'Expected one of {options} in {path}')
        return read(keys), read(labels)
    with np.load(path, allow_pickle=False) as archive:
        pk = next((k for k in keys if k in archive), None)
        lk = next((k for k in labels if k in archive), None)
        if pk is None or lk is None:
            raise ValueError(f'No matching model outputs/labels in {archive.files}.')
        return archive[pk], archive[lk]


def prepare(input_path, kind, output_dir, split_seed, prediction_key=None, label_key=None):
    raw, labels = load_predictions(input_path, kind, prediction_key, label_key)
    labels = np.asarray(labels).reshape(-1)
    if raw.ndim != 2 or raw.shape[1] < 2 or raw.shape[0] != len(labels):
        raise ValueError('A multiclass prediction matrix and a label vector are required.')
    if not np.issubdtype(labels.dtype, np.integer) and not np.all(labels == np.floor(labels)):
        raise ValueError('Labels must be integer class indices.')
    pool = ScorePool(raw, labels, input_kind=kind, seed=777)
    menu = [pool.names.index(name) for name in MENU_NAMES]

    # One seeded random partition of image identities. Stratifying or selecting a
    # split by observed coverage could make the outcome pool part of training.
    ids = np.random.default_rng(split_seed).permutation(len(labels))
    cuts = [len(ids) * percent // 100 for percent in (10, 30, 50, 65)]
    public, development, evaluation, dev_outcome, final_outcome = np.split(ids, cuts)
    if min(len(development), len(evaluation)) < ENROLLED:
        raise ValueError('Each private calibration source must contain at least 700 cases.')
    truth = pool.true_scores[:, menu]
    public_bank = pool.widths(public)
    both = np.r_[development, evaluation]
    private_scores = np.ascontiguousarray(truth[both])
    sizes = np.column_stack([public_bank.mean(j, private_scores[:, k])
                             for k, j in enumerate(menu)])
    ndev = len(development)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / 'bank.npz',
                        dev_scores=private_scores[:ndev], dev_widths=sizes[:ndev],
                        eval_scores=private_scores[ndev:], eval_widths=sizes[ndev:],
                        menu=np.asarray(MENU_NAMES))
    for ids_out, name in [(dev_outcome, 'development_outcomes'), (final_outcome, 'outcomes')]:
        np.savez_compressed(output_dir / (name + '.npz'),
                            sorted_scores=np.sort(truth[ids_out], axis=0), menu=np.asarray(MENU_NAMES))
    np.savez_compressed(output_dir / 'partitions.npz', public=public, dev_private=development,
                        eval_private=evaluation, dev_outcome=dev_outcome, eval_outcome=final_outcome)
    print('Number of cases: public, dev private, eval private, dev outcome, final outcome',
          [len(x) for x in (public, development, evaluation, dev_outcome, final_outcome)], flush=True)


def sampler():
    # Build the unchanged 400-of-700 finite-population kernel per process so that
    # parallel jobs cannot race to create the shared object.
    with tempfile.TemporaryDirectory() as temp:
        libfile = Path(temp) / 'sample.so'
        subprocess.run(['g++', '-O3', '-std=c++17', '-shared', '-fPIC',
                        str(ROOT / 'hidden' / 'sample.cpp'), '-o', str(libfile)], check=True)
        lib = ctypes.CDLL(str(libfile))
    fn = lib.sample
    array = ndpointer(np.int32, flags='C_CONTIGUOUS')
    fn.argtypes = [ctypes.c_uint64, ctypes.c_int, array, array]
    fn.restype = None
    return fn


def generate(bank_path, stage, bundles, seed, budget=20, replays=3, honest_only=False):
    if stage not in ('dev', 'eval') or bundles < 1 or budget < 1 or replays < 3 or (1+replays) % 4:
        raise ValueError('Require dev/eval, positive sample sizes, and (K+1) divisible by four.')
    with np.load(bank_path, allow_pickle=False) as bank:
        scores = bank[stage + '_scores']
        widths = bank[stage + '_widths']
    if scores.shape != widths.shape or scores.shape[1] != N_SCORES:
        raise ValueError('Require five aligned nonconformity scores and mean public widths.')
    sample = sampler()
    seeds = np.random.SeedSequence(seed).spawn(2)
    pool_rng, trial_rng = (np.random.default_rng(s) for s in seeds)
    draws = 1 if honest_only else replays + 1
    quantiles = np.empty((draws, N_SCORES), dtype=np.int32)
    score_axis = np.arange(N_SCORES)
    replay_axis = np.arange(draws)
    records = []
    for bundle in range(bundles):
        ids = pool_rng.choice(scores.shape[0], ENROLLED, replace=False)
        local = scores[ids]
        descending = np.ascontiguousarray(np.argsort(local.T, kind='stable', axis=1)[:, ::-1],
                                          dtype=np.int32)
        for attempt in range(1 if honest_only else budget):
            sample(int(trial_rng.bit_generator.random_raw()), draws, descending, quantiles)
            candidates = ids[quantiles]
            all_widths = widths[candidates, score_axis]
            best_scores = np.argmin(all_widths, axis=1)
            best_widths = all_widths[replay_axis, best_scores]
            if honest_only:
                qualifies = False
            else:
                tie = trial_rng.random(draws)
                preceding = ((best_widths[1:] < best_widths[0]) |
                             ((best_widths[1:] == best_widths[0]) & (tie[1:] < tie[0])))
                qualifies = int(preceding.sum()) < draws // 4
            if attempt == 0 or qualifies:
                j = int(best_scores[0])
                cutoff = local[quantiles[0, j], j]
                verified_rank = int(np.count_nonzero(local[:, j] <= cutoff))
                rule = (j, float(cutoff), float(best_widths[0]), verified_rank)
                if attempt == 0:
                    first = published = rule
                if qualifies:
                    published = rule
                    break
        records.append((bundle, *first, *published))
    return pd.DataFrame.from_records(records, columns=COLUMNS)


def score_releases(outcome_path, releases):
    with np.load(outcome_path, allow_pickle=False) as archive:
        scores = archive['sorted_scores']
    keys = pd.DataFrame({'bundle': releases.bundle.to_numpy()})
    for prefix in ('first_', ''):
        which = releases[prefix + 'score'].to_numpy()
        cutoff = releases[prefix + 'cutoff'].to_numpy()
        if np.any((which < 0) | (which >= scores.shape[1])) or not np.all(np.isfinite(cutoff)):
            raise ValueError('Invalid published score or cutoff.')
        hit_rates = np.empty(len(releases))
        for j in range(N_SCORES):
            is_j = which == j
            hit_rates[is_j] = np.searchsorted(scores[:, j].astype(np.float64),
                                               cutoff[is_j], side='right') / len(scores)
        keys[prefix + 'coverage'] = hit_rates
    keys['loss_pp'] = 100 * (keys.first_coverage - keys.coverage)
    return keys


def main():
    p = argparse.ArgumentParser(__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    q = sub.add_parser('prepare')
    q.add_argument('--input', type=Path, required=True)
    q.add_argument('--kind', choices=['logits', 'probabilities'], required=True)
    q.add_argument('--out', type=Path, required=True)
    q.add_argument('--split-seed', type=int, default=20261206)
    q.add_argument('--prediction-key')
    q.add_argument('--label-key')
    q = sub.add_parser('generate')
    q.add_argument('--bank', type=Path, required=True)
    q.add_argument('--stage', choices=['dev','eval'], required=True)
    q.add_argument('--out', type=Path, required=True)
    q.add_argument('--bundles', type=int, required=True)
    q.add_argument('--seed', type=int, required=True)
    q.add_argument('--budget', type=int, default=20)
    q.add_argument('--replays', type=int, default=3)
    q.add_argument('--honest-only', action='store_true')
    q = sub.add_parser('score')
    q.add_argument('--outcomes', type=Path, required=True)
    q.add_argument('--releases', type=Path, required=True)
    q.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if args.command == 'prepare':
        prepare(args.input, args.kind, args.out, args.split_seed, args.prediction_key, args.label_key)
        return
    if args.command == 'generate':
        result = generate(args.bank, args.stage, args.bundles, args.seed, args.budget,
                          args.replays, args.honest_only)
    else:
        releases = pd.read_csv(args.releases, float_precision='round_trip')
        result = score_releases(args.outcomes, releases)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    compression = {'method':'gzip', 'mtime':0} if args.out.suffix == '.gz' else None
    result.to_csv(args.out, index=False, compression=compression)


if __name__ == '__main__':
    main()
