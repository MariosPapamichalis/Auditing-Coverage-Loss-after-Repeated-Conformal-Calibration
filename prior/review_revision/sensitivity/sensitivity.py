"""Run the fixed-width selection sensitivity on archived scores and two local datasets.

Calibration always uses the same rows for every score. Reported intervals are
Monte Carlo intervals conditional on held-out outcomes, a fit and a reference bank.
"""
import argparse
import csv
import json
import warnings
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "pilot_impl"))


def benchmark_tables(name):
    folder = ROOT / "prospective" / "runs" / name
    with np.load(folder / "bank.npz") as bank, np.load(folder / "outcomes.npz") as outcomes:
        return bank["eval_scores"], bank["eval_widths"], outcomes["sorted_scores"]


def digits_tables(seed):
    from sklearn.datasets import load_digits
    from sklearn.neural_network import MLPClassifier
    from sklearn.exceptions import ConvergenceWarning
    from scores import ScorePool
    x, y = load_digits(return_X_y=True)
    rows = np.random.default_rng(8916).permutation(len(y))
    train, public, reservoir, outcomes = np.split(rows, [600, 750, 1450])
    clf = MLPClassifier(hidden_layer_sizes=(64,), max_iter=120,
                        random_state=seed, batch_size=64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        clf.fit(x[train]/16, y[train])
    model = ScorePool(clf.predict_proba(x/16), y, input_kind="probabilities", seed=777)
    menu = [model.names.index(k) for k in ["lac","lac_t2","aps","raps_05","saps"]]
    scores = model.true_scores[reservoir][:,menu]
    reference = model.widths(public)
    widths = np.column_stack([reference.mean(j,scores[:,i]) for i,j in enumerate(menu)])
    return scores, widths, np.sort(model.true_scores[outcomes][:,menu],axis=0)


def regression_tables():
    from sklearn.datasets import load_diabetes
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge
    x,y = load_diabetes(return_X_y=True, scaled=False)
    rows=np.random.default_rng(52707).permutation(len(y))
    train,enrolled,outcomes=np.split(rows,[160,310])
    regressor=make_pipeline(StandardScaler(),Ridge(alpha=1.)).fit(x[train],y[train])
    residual=np.abs(y-regressor.predict(x))
    scores=residual[enrolled,None]
    return scores, 2*scores, np.sort(residual[outcomes,None],axis=0)


def run_design(tables,N,n,menus,budgets,tests,seed):
    scores,widths,outcomes=tables
    k=int(np.ceil(.9*(n+1)))
    rng=np.random.default_rng(seed)
    B=max(budgets)
    J=scores.shape[1]
    cover = np.column_stack([100*np.searchsorted(outcomes[:,j], scores[:,j], side="right") /
                            len(outcomes) for j in range(J)])
    settings=[(menu,budget) for menu in menus for budget in budgets]
    bank=999
    rows=np.empty((bank+tests,len(settings),5))
    # All menu prefixes and attempt budgets share the same pool and candidate draws.
    for it in range(bank+tests):
        pool=rng.choice(len(scores),N,replace=False)
        # Independent random permutations of the pool, one per attempt.
        if n==N:
            ix=np.broadcast_to(pool,(B,N))
        else:
            perm=rng.random((B,N)).argpartition(n-1,axis=1)[:,:n]
            ix=pool[perm]
        vs=scores[ix]
        pos=np.argpartition(vs,k-1,axis=1)[:,k-1,:]
        ids=ix[np.arange(B)[:,None],pos]
        axis=np.arange(J)
        w=widths[ids,axis]
        for menu in menus:
            j=w[:,:menu].argmin(1)
            winner=ids[np.arange(B),j]
            honest=winner[0],j[0]
            for budget in budgets:
                c=w[np.arange(budget),j[:budget]].argmin()
                reported=winner[c],j[c]
                hit=lambda key: np.count_nonzero(scores[pool,key[1]]<=scores[key])
                rows[it,settings.index((menu,budget))]=[
                    hit(honest),hit(reported),cover[honest]-cover[reported],
                    widths[reported],cover[reported]]
    out=[]
    for col,(menu,budget) in enumerate(settings):
        r=rows[:,col]
        key=r[:bank,0]+np.random.default_rng(seed+111).random(bank)
        for alpha in [.01,.05,.10]:
            order=int(round(alpha*(bank+1)))
            cutoff=np.partition(key,order-1)[order-1]
            honest,rank,loss,width,cov=r[bank:].T
            passes=1-np.clip(cutoff-rank,0,1)
            ratio=np.average(loss,weights=passes)
            se=np.std(passes*(loss-ratio),ddof=1)/np.sqrt(tests)/passes.mean()
            out.append(dict(N=N,n=n,menu=menu,B=budget,alpha=alpha,n_pools=tests,
                no_audit=loss.mean(),no_audit_se=loss.std(ddof=1)/np.sqrt(tests),
                passed_loss=ratio,passed_se=se,pass_probability=passes.mean(),
                honest_flags=np.clip(cutoff-honest,0,1).mean(),width=width.mean(),
                submitted_coverage=cov.mean()))
    return out


def main():
    ap=argparse.ArgumentParser();ap.add_argument("component",choices=["sweep","checkpoints","regression"])
    mode=ap.parse_args().component
    rows=[]
    if mode=="sweep":
        for tableid,name in enumerate(["cifar100","imagenet","imdb"]):
            tables=benchmark_tables(name)
            for cfg,(N,n) in enumerate([(700,200),(700,400),(700,600),(500,400),(1000,400),(700,700)]):
                res=run_design(tables,N,n,[1,3,5],[5,20],1500,72100+cfg+100*tableid)
                rows.extend(dict(dataset=name,fit="archive",**r) for r in res)
    if mode=="checkpoints":
        for fit_seed in range(10):
            res=run_design(digits_tables(fit_seed),500,300,[5],[20],2000,81213)
            rows.extend(dict(dataset="digits",fit=str(fit_seed),**r) for r in res)
    if mode=="regression":
        res=run_design(regression_tables(),120,80,[1],[5,20],20000,92731)
        rows.extend(dict(dataset="diabetes",fit="ridge",**r) for r in res)
    with (HERE / (mode+".csv")).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(mode,len(rows),flush=True)
if __name__=="__main__":
    main()
