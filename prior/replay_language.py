"""Regenerate the WikiText-2 release-level sweep from the bundled score tables."""
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
LANGUAGE = ROOT / "review_revision" / "language"
sys.path.insert(0, str(ROOT / "review_revision" / "sensitivity"))
from sensitivity import run_design

with np.load(LANGUAGE / "tables.npz") as table:
    result = run_design((table["scores"], table["widths"], table["outcomes"]), 700, 400, [5], [20], 4000, 542671)
with (LANGUAGE / "results.csv").open() as saved:
    reference = list(csv.DictReader(saved))
assert len(result) == len(reference)
for generated, archived in zip(result, reference):
    for key, value in generated.items():
        if not np.isclose(value, float(archived[key]), rtol=2e-11, atol=2e-11):
            raise RuntimeError(f"Disagreement at {key}: {value} vs {archived[key]}")
    print(f"size {generated['alpha']:.0%}, pass {generated['pass_probability']:.6f}, loss among passes {generated['passed_loss']:.6f} points")
