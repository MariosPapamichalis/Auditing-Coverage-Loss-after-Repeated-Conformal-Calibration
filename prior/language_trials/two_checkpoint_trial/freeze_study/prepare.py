"""Prepare disjoint development and outcome inputs under the frozen row split."""
from argparse import ArgumentParser
from hashlib import file_digest
from pathlib import Path
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "support"))
from scores import ScorePool

MENU = ("lac", "lac_t2", "aps", "raps_05", "saps")
MENU_INDEX = [ScorePool.names.index(j) for j in MENU]
CONFIG = {
    "cifar100": (10000, 100, 71402607),
    "imagenet": (50000, 1000, 71402608),
}
CIFAR_SHA256 = "49edb1a3a10d4b0bc1568c243aa052a126106687aa4182c9e65e11fca78155b6"


def digest(path):
    with path.open("rb") as fd:
        return file_digest(fd, "sha256").hexdigest()


def source(path, dataset):
    if path.is_dir():
        return (
            np.load(path / "logits.npy", mmap_mode="r", allow_pickle=False),
            np.load(path / "labels.npy", mmap_mode="r", allow_pickle=False),
        )
    if dataset == "cifar100" and digest(path) != CIFAR_SHA256:
        raise ValueError("CIFAR checksum does not match the frozen source")
    with np.load(path, allow_pickle=False) as data:
        return data["logits"], data["labels"]


def partitions(dataset):
    n, _, seed = CONFIG[dataset]
    ids = np.random.default_rng(seed).permutation(n)
    return np.split(ids, [n * p // 100 for p in (10, 30, 50, 65)])


def build_scores(logits, labels, ids, keys):
    return ScorePool(logits[ids], labels[ids], row_keys=keys[ids])


def menu_truth(model):
    return model.true_scores[:, MENU_INDEX]


def width_lookup(model, public_rows, thresholds):
    counter = model.widths(public_rows)
    return np.column_stack(
        [counter.mean(j, thresholds[:, c]) for c, j in enumerate(MENU_INDEX)]
    )


def prepare(stage, dataset, raw_path, root):
    logits, labels = source(raw_path, dataset)
    n, classes, _ = CONFIG[dataset]
    labels = labels.reshape(-1)
    if logits.shape != (n, classes) or labels.shape != (n,):
        raise ValueError(f"Unexpected source shapes {logits.shape}, {labels.shape}")
    public, dev, eval_, dev_out, eval_out = partitions(dataset)
    keys = np.random.default_rng(777).random(n)
    run = root / dataset
    run.mkdir(parents=True, exist_ok=True)
    if stage == "development":
        ids = np.concatenate((public, dev, eval_, dev_out))
        # The public width sample never uses its labels.
        clean_labels = np.zeros_like(labels)
        authorized = np.concatenate((dev, eval_, dev_out))
        clean_labels[authorized] = labels[authorized]
        model = build_scores(logits, clean_labels, ids, keys)
        q = len(public)
        private = menu_truth(model)[q:q + len(dev) + len(eval_)]
        sizes = width_lookup(model, np.arange(q), private)
        np.savez_compressed(run / "bank.npz", menu=MENU,
                            dev_scores=private[:len(dev)], dev_widths=sizes[:len(dev)],
                            eval_scores=private[len(dev):], eval_widths=sizes[len(dev):])
        np.savez_compressed(run / "development_outcomes.npz", menu=MENU,
                            sorted_scores=np.sort(menu_truth(model)[-len(dev_out):], axis=0))
        np.savez_compressed(run / "partitions.npz", public=public, dev_private=dev,
                            eval_private=eval_, dev_outcome=dev_out, eval_outcome=eval_out)
    else:
        if not (run / "auditors_frozen.json").exists():
            raise RuntimeError("Freeze fitted audit artifacts before opening outcome scores")
        model = build_scores(logits, labels, eval_out, keys)
        with np.load(run / "bank.npz", allow_pickle=False) as d:
            thresholds = d["eval_scores"]
        widths = width_lookup(model, np.arange(len(eval_out)), thresholds)
        np.savez_compressed(run / "outcomes.npz", menu=MENU,
                            sorted_scores=np.sort(menu_truth(model), axis=0),
                            mean_width_at_eval_cutoff=widths)
    print(json.dumps({"dataset": dataset, "stage": stage, "rows": [len(v) for v in partitions(dataset)]}), flush=True)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["development", "outcomes"])
    p.add_argument("dataset", choices=CONFIG)
    p.add_argument("raw_path", type=Path)
    p.add_argument("--root", type=Path, default=Path("/tmp/audit_freeze_input"))
    a = p.parse_args()
    prepare(a.stage, a.dataset, a.raw_path, a.root)


if __name__ == "__main__":
    main()
