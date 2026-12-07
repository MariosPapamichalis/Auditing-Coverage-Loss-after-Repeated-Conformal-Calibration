"""Full-pool selection and the four-list example. Requires NumPy and SciPy."""
from __future__ import annotations

from fractions import Fraction as F
from itertools import product
import json
from math import ceil

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, linprog
from scipy.stats import beta


def pool_search(population: int, attempts: int, size: float) -> dict:
    order = ceil(.9 * (population + 1))
    coverage_law = beta(order, population + 1 - order)
    cutoff = coverage_law.ppf(size)
    cuts = [coverage_law.ppf(p) for p in (.5, .99) if p > size]

    def mean_after_passing(number_of_pools):
        tail = quad(lambda u: (coverage_law.sf(u) / (1 - size)) ** number_of_pools,
                    cutoff, 1, points=cuts, epsabs=1e-13, epsrel=1e-13)[0]
        return cutoff + tail

    first = mean_after_passing(1)
    published = mean_after_passing(attempts)
    # Independent integration of the two truncated order-statistic densities.
    def density_moment(t):
        survival = coverage_law.sf(t) / (1 - size)
        return (t * coverage_law.pdf(t) / (1 - size)
                * (1 - attempts * survival ** (attempts - 1)))

    difference = quad(density_moment, cutoff, 1, points=cuts,
                      epsabs=2e-13, epsrel=2e-13)[0]
    assert abs(difference - (first - published)) < 1e-9
    return dict(N=population, k=order, M=attempts, audit_size=size,
                search_pass_probability=(1 - size)**attempts,
                first_coverage_on_passes_pct=100 * first,
                published_coverage_on_passes_pct=100 * published,
                paired_loss_on_passes_pp=100 * (first - published))


def tiny_game():
    # x is the chance of returning the second candidate on an HL list;
    # y is the chance of returning the second candidate on an LH list.
    # Width <= 31/20 is equivalent to x-y <= 1/5.
    choices = [(F(0), F(0)), (F(1, 5), F(0)), (F(1), F(4, 5)),
               (F(1), F(1)), (F(0), F(1))]
    # First coordinate: pass probability on H, second on L.
    audits = [(F(1), F(1)), (F(1), F(9, 10)), (F(9, 10), F(1))]
    value = F(10, 21)

    def ratio(audit, choice):
        h, l = audit
        x, y = choice
        pass_mass = (h + l) / 2 + (l - h) * (x - y) / 4
        harm_mass = 10 * (l * x - h * y) / 4
        return harm_mass / pass_mass

    # Each fixed-player objective is linear-fractional with positive denominator
    # over the opponent's polytope. An extremum occurs at a listed vertex.
    assert max(ratio(audits[1], c) for c in choices) == value
    assert min(ratio(a, choices[1]) for a in audits) == value
    assert ratio(audits[1], choices[1]) == value

    # Independent calculation from the listwise dual:
    # variables (a_H, a_L, mu, z_HH, z_HL, z_LH, z_LL).
    coverage = [55., 45.]
    width = [1., 2.]
    width_cap = 31 / 20
    lists = list(product(range(2), repeat=2))

    def centered(r, report=False):
        rows = [[-.5, -.5, 0., 0., 0., 0., 0.]]
        rhs = [-.95]
        for pos, seq in enumerate(lists):
            for submitted in seq:
                row = np.zeros(7)
                row[submitted] = coverage[seq[0]] - coverage[submitted] - r
                row[2] = width_cap - width[submitted]
                row[3 + pos] = -1.
                rows.append(row)
                rhs.append(0.)
        res = linprog([0., 0., 0., .25, .25, .25, .25], A_ub=rows, b_ub=rhs,
                      bounds=[(0, 1)] * 2 + [(0, None)] + [(None, None)] * 4,
                      method="highs")
        if not res.success:
            raise ValueError(res.message)
        return res if report else res.fun

    root = brentq(centered, -10, 10)
    res = centered(root, report=True)
    assert abs(root - float(value)) < 1e-9
    assert np.allclose(res.x[:3], [1., .9, 190 / 21], atol=1e-8, rtol=0)
    return dict(list_count=len(lists), alpha=.05, width_cap=width_cap,
                primal_value_pp=str(value), no_audit_value_pp=str(max(
                    ratio(audits[0], c) for c in choices)),
                dual_root_pp=root, dual_width_price=res.x[2],
                saddle_auditor=[1., .9], saddle_switch_probabilities=[.2, 0.],
                honest_size=.05, search_pass_probability=.945)


if __name__ == "__main__":
    print(json.dumps({"pool_search": [pool_search(700, m, alpha)
                                       for m in (1, 2, 5, 20) for alpha in (0., .05)],
                      "finite_game": tiny_game()}, indent=2))
