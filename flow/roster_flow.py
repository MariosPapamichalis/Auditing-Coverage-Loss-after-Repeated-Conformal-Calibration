"""Check the weighted flow dual of the full-record, zero-flag-cost enrollment game.

Run from the original replication project's root:
    python roster_flow.py --rosters final_revision/joint --data prospective/runs --output flow_results.json
With no input arguments, run the independent small-graph checks only.
"""
import argparse
import importlib.util
import itertools
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

ALPHA = Fraction(1, 20)


def checked_lp(c, a, b, bounds):
    sol = linprog(c, A_ub=a, b_ub=b, bounds=bounds, method="highs")
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol


def analyst_lp(p, src, dst, drop, alpha):
    """Maximize damage carried by allowed edges minus the cost of the cap."""
    n, m = len(p), len(src)
    j = np.arange(m)
    a = coo_matrix((np.r_[np.ones(m), drop, -p],
                    (np.r_[src, n+dst, n+np.arange(n)], np.r_[j, j, np.full(n, m)])),
                   shape=(2*n, m+1)).tocsr()
    sol = checked_lp(np.r_[-drop, alpha], a, np.r_[p, np.zeros(n)], (0, None))
    return -sol.fun, sol.x[:-1]


def auditor_lp(p, src, dst, drop, alpha):
    """Independent auditor formulation, using flag probabilities."""
    n, m = len(p), len(src)
    j = np.arange(m)
    a = coo_matrix((np.r_[-drop, -np.ones(m), p],
                    (np.r_[j, j, np.full(n, m)], np.r_[dst, n+src, np.arange(n)])),
                   shape=(m+1, 2*n)).tocsr()
    sol = checked_lp(np.r_[np.zeros(n), p], a, np.r_[-drop, alpha],
                     [(0,1)]*n+[(0,None)]*n)
    return sol.fun


def mincut_oracle(p, src, dst, alpha):
    """Enumerate source subsets; independent of both primal and dual flow programs."""
    active = np.unique(src)
    cap = p[active].sum()
    coeff, rhs = [], []
    for mask in itertools.product((False, True), repeat=len(active)):
        s = active[np.array(mask, dtype=bool)]
        neighbors = np.unique(dst[np.isin(src, s)])
        coeff.append([1, -p[neighbors].sum()])
        rhs.append(cap-p[s].sum())
    sol = checked_lp([-1, alpha], coeff, rhs, (0,None))
    return -sol.fun


def flag_menu_value(p, src, dst, masks, alpha):
    """Allow mixtures of a finite menu of deterministic flags."""
    costs, losses = [], []
    for mask in masks:
        costs.append(p[mask].sum())
        vulnerable = np.unique(src[~mask[dst]])
        losses.append(p[vulnerable].sum())
    # Eliminating the mixing weights gives the lower hull of the cost/loss pairs.
    sol = linprog(losses, A_ub=[costs], b_ub=[alpha], A_eq=[np.ones(len(costs))],
                  b_eq=[1], bounds=(0,None), method="highs")
    if not sol.success:
        raise RuntimeError(sol.message)
    value = sol.fun
    assert np.count_nonzero(sol.x>1e-8)<=2
    return value


def small_graphs():
    rng = np.random.default_rng(176210)
    max_error, max_lower_error = 0., 0.
    for _ in range(100):
        h, l = rng.integers(1, 7, size=2)
        raw = rng.integers(1, 13, size=h+l)
        p = raw/raw.sum()
        x, y = np.where(rng.uniform(size=(h,l)) < rng.uniform(.15,.95))
        y = y+h
        unit = np.ones(len(x))
        alpha = rng.uniform(.01,.45)
        auditor = auditor_lp(p,x,y,unit,alpha)
        flow, _ = analyst_lp(p,x,y,unit,alpha)
        cut = mincut_oracle(p,x,y,alpha)
        all_masks = [np.r_[np.zeros(h,dtype=bool), choice].astype(bool)
                     for choice in itertools.product((False,True),repeat=l)]
        hull = flag_menu_value(p,x,y,all_masks,alpha)
        max_error = max(max_error, abs(auditor-flow), abs(auditor-cut), abs(auditor-hull))
        # A single roster with arbitrary swaps and a non-increasing width cap.
        widths = rng.integers(0, 5, size=h+l)
        i,j = np.where(widths[:h,None] >= widths[None,h:])
        j = j+h
        threshold_menu = [(np.arange(h+l)>=h) & (widths<=z)
                          for z in np.r_[-1,np.unique(widths[h:])]]
        width_hull = flag_menu_value(p,i,j,threshold_menu,alpha)
        unrestricted = auditor_lp(p,i,j,np.ones(len(i)),alpha)
        max_error=max(max_error,abs(width_hull-unrestricted))
        coverage = rng.integers(10, 30, size=h+l)
        i, j = np.where((coverage[:,None] > coverage[None,:]) &
                        (rng.uniform(size=(h+l,h+l)) < .5))
        damage = coverage[i]-coverage[j]
        auditor = auditor_lp(p, i,j,damage,alpha)
        weighted, _ = analyst_lp(p,i,j,damage,alpha)
        max_error = max(max_error,abs(auditor-weighted))
        lower = 0.
        for t in np.unique(damage):
            keep = damage>=t
            v,_ = analyst_lp(p,i[keep],j[keep],np.ones(keep.sum()),alpha)
            lower = max(lower,t*v)
        max_lower_error = max(max_lower_error,lower-auditor)
        # Complete bipartite graphs admit proportional routing from every origin.
        i,j = np.indices((h,l))
        i,j = i.ravel(),j.ravel()+h
        formula = p[:h].sum()*max(0, 1-alpha/p[h:].sum())
        balanced = auditor_lp(p,i,j,np.ones(len(i)),alpha)
        max_error = max(max_error,abs(formula-balanced))
    assert max(max_error,max_lower_error) < 1e-9
    return dict(graphs=100,seed=176210,max_equality_error=float(max_error),
                max_threshold_violation=float(max_lower_error))


def rational_lower(p, src, dst, drops, flow):
    """Round the attack down and compute its required damage cap with rational arithmetic."""
    grid = 2**32
    mass = [Fraction(float(q)) for q in p]  # dyadic by construction
    conditional = np.maximum(0., flow)/p[src]
    units = np.floor(conditional*grid).astype(np.int64)
    for s in np.unique(src):
        idx = np.flatnonzero(src == s)
        excess = int(units[idx].sum()) - grid
        if excess > 0:
            largest = idx[np.argmax(units[idx])]
            units[largest] -= excess
            assert units[largest] >= 0
    inflow = [Fraction(0) for _ in p]
    for x, y, damage, k in zip(src, dst, drops, units):
        if k:
            inflow[y] += (mass[x]*int(k)/grid)*damage
    cap = max(a/b for a,b in zip(inflow,mass))
    return max(Fraction(0),sum(inflow)-ALPHA*cap)


def roster_results(source, data):
    spec=importlib.util.spec_from_file_location("original_joint_roster",source/"joint_roster.py")
    original=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    design=json.loads((source/"design.json").read_text())
    prior=json.loads((source/"results.json").read_text())
    assert design["size"]==float(ALPHA)
    out={}
    for d,name in enumerate(("cifar100","imagenet")):
        with np.load(data/name/"bank.npz") as f:
            scores, widths=f["eval_scores"],f["eval_widths"]
        with np.load(data/name/"outcomes.npz") as f: target=f["sorted_scores"]
        m,k,R=design["pairs"],design["order"],design["rosters"]
        n_target=len(target)
        rng=np.random.default_rng(design["seed"]+d)
        masses,sources,destinations,hit_gaps=[],[],[],[]
        offset=0
        for _ in range(R):
            use=rng.choice(len(scores),size=design["anchors"]+2*m,replace=False)
            idx,hits,ws=original.score_releases(scores[use],widths[use],target,m,k)
            kinds,mass=original.reduced(original.records(idx,hits,ws,5))
            x,y=original.legal(kinds,False)
            gap=kinds[x,1].astype(int)-kinds[y,1].astype(int)
            keep=gap>0
            sources.append(x[keep]+offset); destinations.append(y[keep]+offset)
            hit_gaps.append(gap[keep]); masses.append(mass/R)
            offset+=len(mass)
        p,x,y,diff=map(np.concatenate,(masses,sources,destinations,hit_gaps))
        step=Fraction(100,n_target)
        unit=float(step); alpha=float(ALPHA)
        val,flow=analyst_lp(p,x,y,diff*unit,alpha)
        weighted_cert=rational_lower(p,x,y,[int(v)*step for v in diff],flow)
        exact0=prior[name]["any_winning_score"]["0"]
        assert abs(val-exact0["upper"])<1e-7
        assert float(weighted_cert)<=exact0["upper"]+1e-12
        threshold_tests=[]
        for hit in np.unique(diff):
            keep=diff>=hit
            t=int(hit)*step
            value,flow=analyst_lp(p,x[keep],y[keep],np.ones(keep.sum()),alpha)
            bound=rational_lower(p,x[keep],y[keep],[t]*int(keep.sum()),flow)
            assert float(bound)<=value*float(t)+1e-9
            threshold_tests.append((bound,t))
        best,t=max(threshold_tests)
        out[name]=dict(rosters=R,records=offset,positive_edges=len(x),honest_size=alpha,
                       weighted_primal=val,weighted_feasible=str(weighted_cert),
                       weighted_feasible_decimal=float(weighted_cert),
                       enumerated_thresholds=len(threshold_tests),best_threshold_pp=str(t),
                       best_threshold_pp_decimal=float(t),threshold_feasible=str(best),
                       threshold_feasible_decimal=float(best),earlier_rational_bounds=exact0["rational_bounds"])
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rosters",type=Path)
    parser.add_argument("--data",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    r={"random_graphs":small_graphs()}
    if args.rosters and args.data:
        r["fixed_rosters"]=roster_results(args.rosters,args.data)
    output=json.dumps(r,indent=2)+"\n"
    print(output,end="")
    if args.output:
        args.output.write_text(output)
