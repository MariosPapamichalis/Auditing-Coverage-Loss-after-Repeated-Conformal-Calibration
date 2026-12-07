"""Reproduce the post-review WikiText-2 next-byte experiment."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from urllib.request import urlopen

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "pilot_impl"))
sys.path.insert(0, str(HERE.parent / "sensitivity"))
from scores import ScorePool
from sensitivity import run_design

BASE = "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/"
HASHES = {
    "train": "9e9fa1ad55b1c2c95b08e37dd8e653f638fac2c6de904b79e813611eefbc985f",
    "test": "d790b833ef8cf03a90db7bf1271b7520b83c45ce07ba3c1a9699df81e239eca0",
}


def load_part(folder, part):
    path = folder / (part + ".txt")
    if not path.exists():
        with urlopen(BASE + part + ".txt", timeout=60) as response:
            path.write_bytes(response.read())
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != HASHES[part]:
        raise ValueError("WikiText source digest changed: " + part)
    return data


def test_windows(raw):
    pairs = {}
    for line in raw.splitlines():
        for start in range(0, len(line) - 16, 17):
            context = line[start:start + 16]
            pairs.setdefault(context, line[start + 16])
    selected = np.random.default_rng(138821).choice(len(pairs),9000,replace=False)
    contexts = list(pairs)
    keys = [contexts[i] for i in selected]
    return np.asarray([list(k) for k in keys], dtype=np.uint64), np.array([pairs[k] for k in keys]), len(pairs)


def predict(train_data, contexts):
    train = np.frombuffer(train_data, dtype=np.uint8)
    weights = np.bincount(train, minlength=256) + 1 / 256
    prob = np.broadcast_to(weights / weights.sum(), (len(contexts), 256)).copy()
    keys = train.astype(np.uint64)
    byte_values = np.arange(256, dtype=np.uint64)
    for length in range(1, 5):
        keys = (keys[:-1] << 8) + train[length:]
        values, counts = np.unique(keys, return_counts=True)
        prefix = np.zeros(len(contexts), dtype=np.uint64)
        for column in contexts[:, -length:].T:
            prefix = (prefix << 8) + column
        query = (prefix[:, None] << 8) + byte_values[None, :]
        idx = np.searchsorted(values, query)
        idx = np.minimum(idx, len(values) - 1)
        matching = np.where(values[idx] == query, counts[idx], 0)
        prob = (matching + 10 * prob) / (matching.sum(axis=1, keepdims=True) + 10)
    np.testing.assert_allclose(prob.sum(axis=1), 1, rtol=1e-12, atol=1e-12)
    return prob


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache",type=Path, default=Path("/tmp/rank-audit-wiki2"))
    cache = parser.parse_args().cache
    cache.mkdir(parents=True, exist_ok=True)
    train, test = (load_part(cache, part) for part in ["train","test"])
    x, y, n_contexts = test_windows(test)
    prob = predict(train,x)
    models = ScorePool(prob, y, input_kind="probabilities", seed=7742)
    menu = [models.names.index(k) for k in ["lac","lac_t2","aps","raps_05","saps"]]
    public, reservoir, outcomes = np.split(np.arange(len(y)), [1500,5000])
    scores = models.true_scores[reservoir][:,menu]
    ref = models.widths(public)
    widths = np.column_stack([ref.mean(j, scores[:,i]) for i,j in enumerate(menu)])
    ordered = np.sort(models.true_scores[outcomes][:,menu],axis=0)
    np.savez_compressed(HERE/"tables.npz",scores=scores,widths=widths,outcomes=ordered)
    rows = run_design((scores,widths,ordered),700,400,[5],[20],4000,542671)
    for row in rows:
        row.update(dataset="WikiText-2",fit="4-byte interpolated context",
                   unique_test_contexts=n_contexts,
                   top1=float(np.mean(prob.argmax(1)[outcomes]==y[outcomes])),
                   outcome_bits_per_byte=float(-np.log2(prob[outcomes,y[outcomes]]).mean()))
    with (HERE/"results.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows[1],indent=2))


if __name__=="__main__":
    main()
