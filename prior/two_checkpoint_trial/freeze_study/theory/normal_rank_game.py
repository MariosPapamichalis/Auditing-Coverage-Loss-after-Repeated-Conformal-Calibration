"""Matching feasible bounds for the scalar Gaussian protection limit."""
from __future__ import annotations
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import json
import numpy as np
from scipy.integrate import quad
from scipy.optimize import linprog
from scipy.stats import norm


def rank_best_response(points, mass, passes, attempts):
    """Integrate the B-1 alternative draws exactly, conditional on the first."""
    loss = points[:, None] - points
    payoff = loss * passes
    order = np.argsort(payoff, axis=1, kind="stable")
    sorted_payoff = np.take_along_axis(payoff, order, axis=1)
    maxima_cdf = mass[order].cumsum(axis=1).clip(0, 1) ** (attempts - 1)
    chosen_mass = np.diff(maxima_cdf, axis=1, prepend=0)
    chosen_mass *= (sorted_payoff > 0) * mass[:, None]
    sorted_loss = np.take_along_axis(loss, order, axis=1)
    coefficients = np.bincount(order.ravel(), weights=(chosen_mass * sorted_loss).ravel(),
                               minlength=len(points))
    return float(coefficients @ passes), coefficients


def audit_against_fixed_response(coefficients, mass, alpha):
    """Optimal protection against a single analyst policy or feasible mixture."""
    order = np.argsort(-coefficients / mass, kind="stable")
    honest = mass[order]
    previous = np.r_[0., honest.cumsum()[:-1]]
    spent = np.minimum(honest, np.maximum(0., alpha - previous))
    return float(coefficients.sum() - (coefficients[order] / honest) @ spent)


def bounds(points, mass, alpha, attempts, iterations):
    """Upper value of an explicit audit and lower value of a mixed response."""
    passes = np.repeat(1-alpha, len(mass))
    coefficients = []
    upper, lower = np.inf, -np.inf
    for step in range(iterations):
        value, policy = rank_best_response(points, mass, passes, attempts)
        upper = min(upper, value)
        coefficients.append(policy)
        A = np.array(coefficients)
        constraint = np.vstack([np.r_[mass, 0], np.column_stack((-A, -np.ones(len(A))))])
        result = linprog(np.r_[np.zeros(len(mass)), 1.], A_ub=constraint,
                         b_ub=np.r_[alpha, -A.sum(axis=1)],
                         bounds=[(0.,1.)]*len(mass)+[(None,None)], method="highs")
        if not result.success:
            raise RuntimeError(result.message)
        mix = np.maximum(0., -result.ineqlin.marginals[1:])
        mixed = (mix/mix.sum()) @ A
        lower = max(lower, audit_against_fixed_response(mixed, mass, alpha))
        flags = np.clip(result.x[:-1], 0, 1)
        budget = mass @ flags
        passes = 1. - flags * min(1., alpha/budget) if budget > 0 else 1.-flags
        if upper - lower < 1.e-4:
            break
    return lower, upper, step+1


def gaussian_value(attempts, alpha, clip, bins, iterations):
    edges = np.linspace(-clip, clip, bins + 1)
    points = (edges[:-1] + edges[1:]) / 2
    mass = np.diff(norm.cdf(np.r_[-np.inf, edges[1:-1], np.inf]))
    lo, hi, steps = bounds(points, mass, alpha, attempts, iterations)
    mesh = 2 * clip / bins
    tail = 2 * (norm.pdf(clip) - clip * norm.sf(clip))
    rounding = mesh + (attempts+1)*tail + 2.e-7
    mean, _ = quad(lambda t: t*attempts*norm.pdf(t)*norm.cdf(t)**(attempts-1),
                   -12, 12, epsabs=2e-12)
    # For B=2 the lower-tail audit is exactly optimal at every Gaussian rank.
    if attempts == 2:
        q = norm.ppf(alpha)
        exact, _ = quad(lambda z: (norm.pdf(z)-z*norm.sf(z))*norm.pdf(z),
                        q, 12, epsabs=2e-12)
        assert lo-rounding <= exact <= hi+rounding
        rank = [exact-1.e-9, exact+1.e-9]
    else:
        rank = [max(0., lo-rounding), hi+rounding]
    fresh = (1-alpha) * mean
    return dict(B=attempts, fresh=fresh, rank=rank,
                advantage=[fresh-rank[1],fresh-rank[0]],
                computation=dict(bins=bins, clip=clip, steps=steps, rounding_and_slack=rounding,
                                 discrete_rank=[lo,hi]))


def enumeration_check():
    points = np.array([-1.,.3,2.]); mass = np.array([.1,.3,.6])
    passes = np.array([.5,.85,1.]); B = 4
    exact = 0.
    for ids in product(range(len(points)), repeat=B):
        idx = np.array(ids)
        exact += np.prod(mass[idx]) * np.max(passes[idx]*(points[idx[0]]-points[idx]))
    calc, coefficients = rank_best_response(points, mass, passes, B)
    assert abs(exact-calc) < 1.e-12
    assert calc == coefficients @ passes


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--bins",type=int,default=240)
    p.add_argument("--clip",type=float,default=5.)
    p.add_argument("--iterations",type=int,default=220)
    p.add_argument("--attempts",type=int,nargs="+",default=[2,5,20])
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    enumeration_check()
    results=[]
    for B in args.attempts:
        rec=gaussian_value(B,.05,args.clip,args.bins,args.iterations)
        results.append(rec)
        print(json.dumps(rec),flush=True)
    if args.output:
        args.output.write_text(json.dumps(results,indent=2)+"\n")
