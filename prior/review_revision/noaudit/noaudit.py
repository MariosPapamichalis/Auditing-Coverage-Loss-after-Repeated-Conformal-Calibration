"""Same twenty within-draw winners as the rank-audit game, with every submission passed."""
import argparse
import json
from pathlib import Path

import numpy as np

from sampler import Simulator

HERE = Path(__file__).resolve().parent
DATASETS = ("cifar100", "imagenet")
SIZES = {"cifar100": 3500, "imagenet": 17500}
SEEDS = {"cifar100": (37541215001, 37541215002), "imagenet": (37541215011, 37541215012)}
AUDITED = {"cifar100": (1.8408093748831909, 1.9823681043514894),
           "imagenet": (1.5556648749087048, 1.8263766933272318)}
# Ten two-sided bounds (five means on each fixed benchmark).
DELTA_ONE_TAIL = .001 / 20
LISTS = 1_000_000
REFERENCES = 250_000
BLOCK = 2000


def problem(name):
    directory = HERE / "data" / name
    sim = Simulator(directory)
    with np.load(directory / "bank.npz") as bank, np.load(directory / "outcomes.npz") as final, np.load(directory / "development_outcomes.npz") as dev:
        development = np.sort(np.vstack((bank["dev_scores"], dev["sorted_scores"])), axis=0)
        outcomes = final["sorted_scores"]
        assert development.shape == outcomes.shape == (SIZES[name], 5)
        assert np.array_equal(bank["menu"], final["menu"])
        assert np.array_equal(bank["menu"], dev["menu"])
        scores = bank["eval_scores"]
        widths = bank["eval_widths"]
        def coverage(table):
            return np.concatenate([100 * np.searchsorted(table[:, j], scores[:, j], side="right") / len(table) for j in range(5)])
        # No candidate cutoff can exceed the 40th largest eligible score in its family.
        highest = np.partition(scores, -40, axis=0)[-40]
        width_bound = min(widths[scores[:, j] <= highest[j], j].max() for j in range(5))
        return sim, coverage(development), coverage(outcomes), float(width_bound)


def symmetric_interval(x, span):
    z = np.log(2 / DELTA_ONE_TAIL)
    n = len(x)
    var = x.var(ddof=1)
    radius = np.sqrt(2 * z * var / n) + 7 * span * z / (3 * (n - 1))
    return {"estimate": float(x.mean()), "range_span": float(span), "variance": float(var),
            "interval": [float(x.mean() - radius), float(x.mean() + radius)]}


def evaluate(name, threads):
    sim, proxy, coverage, width_bound = problem(name)
    list_seed, reference_seed = SEEDS[name]
    records = []
    for off in range(0, LISTS, BLOCK):
        n = min(BLOCK, LISTS - off)
        ids = sim.bank(n, list_seed, 20, threads, off)[:, :, 0]
        c, p, w = coverage[ids], proxy[ids], sim.width[ids]
        assert w.max() <= width_bound
        oracle_min = (c == c.min(axis=1, keepdims=True))
        proxy_min = (p == p.min(axis=1, keepdims=True))
        # Average the first position and tie breaking over all permutations of this list.
        first = c.mean(axis=1)
        def tied_mean(values, mask):
            return (values * mask).sum(axis=1) / mask.sum(axis=1)
        records.append(np.column_stack([first-c.min(axis=1), first-tied_mean(c, proxy_min),
                                        tied_mean(w, oracle_min), tied_mean(w, proxy_min)]))
    outcomes = np.vstack(records)
    rates = []
    for off in range(0, REFERENCES, BLOCK):
        n = min(BLOCK, REFERENCES - off)
        reference_ids = sim.draw(n, reference_seed, threads, off)[:, 2]
        rates.append(sim.width[reference_ids])
    original_width = np.concatenate(rates)
    assert original_width.max() <= width_bound
    metrics = {key: symmetric_interval(outcomes[:, j], span) for j, (key, span) in enumerate([
        ("oracle_loss", 100), ("development_loss", 200), ("oracle_width", width_bound), ("development_width", width_bound)])}
    metrics["width_reference"] = symmetric_interval(original_width, width_bound)
    for kind in ["oracle", "development"]:
        assert metrics[kind + "_width"]["interval"][1] < metrics["width_reference"]["interval"][0]
    l0, u0 = metrics["oracle_loss"]["interval"]
    la, ua = AUDITED[name]
    return {"benchmark": name, "simulated_lists": LISTS, "reference_pools": REFERENCES,
            "seeds": [list_seed, reference_seed], "width_support": [0, width_bound],
            "metrics": metrics, "audited_minimax_interval": [la, ua],
            "minimax_reduction_pp": [l0 - ua, u0 - la],
            "minimax_fraction_removed": [1 - ua / l0, 1 - la / u0]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    result = {"new_certificate_joint_confidence": 0.999, "law": "previously fixed finite benchmark populations"}
    for dataset in DATASETS:
        result[dataset] = evaluate(dataset, args.threads)
        print(json.dumps(result[dataset]), flush=True)
    (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n")
