"""Simultaneous bounds from sealed Monte Carlo estimates; fractions use positive numerators."""
from pathlib import Path
import json
p = Path(__file__).resolve().parent / "results"
trial = json.loads((p / "precision.json").read_text())
arms = trial["arms"]
lower = trial["fresh_optimum_lower"]
upper = arms["refit_fresh"]["loss"]["interval"][1]
no_lower, no_upper = arms["none"]["loss"]["interval"]
out = {"fresh_optimum_interval_pp": [lower, upper]}
for tag in ("frozen_rank", "refit_rank"):
    rank_lower, rank_upper = arms[tag]["loss"]["interval"]
    gain = [lower - rank_upper, upper - rank_lower]
    # A negative lower endpoint takes the smaller denominator.
    saving = [no_lower - rank_upper, no_upper - rank_lower]
    ratios = [n / d for n in gain for d in saving]
    out[tag] = {"incremental_points": gain, "rank_fraction_of_total_protection": [min(ratios),max(ratios)]}
(p / "certified_report.json").write_text(json.dumps(out, indent=2)+"\n")
