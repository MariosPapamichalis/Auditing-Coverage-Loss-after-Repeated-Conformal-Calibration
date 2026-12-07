"""Simultaneous outer bounds for service-constrained scalar rescalings."""
import json
from pathlib import Path

here = Path(__file__).resolve().parent
results = {}
for name in ("cifar100", "imagenet"):
    source = json.loads((here / (name + "_service.json")).read_text())
    cells = source["cells"]
    # All grid entries attain their unconstrained value with a width-feasible response.
    assert max(cell["width"]["upper"] for cell in cells) < source["cap"]
    assert source["fresh"]["width"]["upper"] < source["cap"]
    results[name] = {}
    for margin in (0, 0.01):
        # A feasible pair of maximizing tie choices implies that the minimum rank
        # withholding minus the maximum fresh withholding is at most this margin.
        outer = [cell for cell in cells if cell["less"]["lower"] <= margin]
        best = max(outer, key=lambda cell: cell["gain"]["upper"])
        results[name][str(margin)] = {
            "number_possibly_feasible": len(outer),
            "maximizing_multiplier": best["multiplier"],
            "simultaneous_gain_upper_pp": best["gain"]["upper"],
        }
print(json.dumps(results, indent=2))
