"""Generate blind simulated releases and a separate scoring key on real benchmark outputs.

The split, public feature pool, score menus, calibration budgets, and protocol
are frozen. Each dataset uses one shared partition. Reference and final
experiments draw independently, conditional on the same evaluation reservoirs.
The finite evaluation population's exact empirical coverage is available only
in the scoring key. Nothing in the public file encodes the bundle or budget.
"""
import argparse
import gzip
import hashlib
import hmac
import io
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / 'pilot_impl'))
from scores import ScorePool

DATASETS = ('cifar', 'imagenet')
STAGES = ('dev', 'valid', 'reference', 'test')
COUNTS = dict(dev=2200, valid=1200, reference=2500, test=4000)
PRIVATE_SIZE, SUBSET_SIZE, AUDIT_SIZE, CAL_ORDER = 700, 400, 1000, 361
SHARES = [.06, .17, .24, .13, .18, .22]
PHASES = ['features','dev_private','eval_private','dev_fresh','eval_fresh','eval_outcomes']
PUBLIC_FIELDS = ['release_id','dataset','stage','menu','score_id','cutoff','public_width','audit_hits','verified_rank']
PRIVATE_FIELDS = ['release_id','dataset','stage','menu','bundle','B','heldout_coverage','oneshot_coverage','oneshot_score_id','changed_score']


def stream(dataset,stage,component):
    return np.random.default_rng(np.random.SeedSequence([6152027,DATASETS.index(dataset),STAGES.index(stage),component]))


def load(dataset):
    if dataset == 'cifar':
        base = BASE/'pilot_data/cifar'
        raw = np.load(base/'cifar100_test_set_pyx.npy',mmap_mode='r')
        labels = np.load(base/'cifar100_test_set_original_labels.npy')
        return ScorePool(raw,labels,'probabilities',seed=777)
    base = BASE/'pilot_data/imagenet'
    raw = np.load(base/'logits.npy',mmap_mode='r')
    labels = np.load(base/'labels.npy')
    return ScorePool(raw,labels,'logits',seed=777)


def partition(n,dataset):
    rng = np.random.default_rng(77115 + DATASETS.index(dataset))
    cuts = np.rint(n*np.cumsum(SHARES[:-1])).astype(int)
    parts = np.split(rng.permutation(n),cuts)
    if np.unique(np.concatenate(parts)).size != n:
        raise AssertionError('Partition is not disjoint')
    return dict(zip(PHASES,parts))


def id_salt():
    private = BASE/'audit_private'
    private.mkdir(exist_ok=True)
    path = private/'release_id.salt'
    try:
        fd = os.open(path,os.O_EXCL|os.O_WRONLY|os.O_CREAT,0o600)
    except FileExistsError:
        return path.read_bytes()
    with os.fdopen(fd,'wb') as f:
        f.write(os.urandom(32))
    return path.read_bytes()


class Widths:
    def __init__(self,pool,feat_ids,private_ids,bank=None):
        bank = bank if bank is not None else pool.widths(feat_ids)
        # Sorted score→width addresses only accelerate evaluations. No labels
        # of the common feature sample are required to compute any width.
        self.support = []
        self.values = []
        for j in range(len(pool.names)):
            q = np.unique(pool.true_scores[private_ids,j])
            self.support.append(q)
            self.values.append(bank.mean(j,q))

    def at(self,thresholds):
        out = np.empty(thresholds.shape)
        for j,(q,w) in enumerate(zip(self.support,self.values)):
            pos = np.searchsorted(q,thresholds[:,j])
            if not np.all(q[pos] == thresholds[:,j]):
                raise AssertionError('Unexpected threshold outside fixed score support')
            out[:,j] = w[pos]
        return out


def put_table(path,rows,cols):
    frame = pd.DataFrame(rows,columns=cols)
    if frame.release_id.duplicated().any():
        raise AssertionError('Release identifiers are not unique')
    temp = path.with_suffix('.pending')
    with open(temp,'wb') as dest:
        with gzip.GzipFile(filename='',mode='wb',fileobj=dest,mtime=0) as zipped:
            with io.TextIOWrapper(zipped,encoding='utf8',newline='') as stream_:
                frame.to_csv(stream_,index=False)
    temp.replace(path)


def generate(dataset,stage,pool,parts,look,salt):
    stage_type = 'dev' if stage in ('dev','valid') else 'eval'
    private_ids = parts[stage_type+'_private']
    fresh_ids = parts[stage_type+'_fresh']
    outcome_ids = parts['eval_outcomes']
    sorted_out = None if stage_type == 'dev' else np.sort(pool.true_scores[outcome_ids],axis=0)
    budgets = (1,) if stage == 'reference' else (1,5,20)
    nr = max(budgets)
    private_rng = stream(dataset,stage,1)
    subset_rng = stream(dataset,stage,2)
    audit_rng = stream(dataset,stage,3)
    perm_rng = stream(dataset,stage,4)
    public_rows, key_rows = [],[]
    for bundle in range(COUNTS[stage]):
        local = private_rng.choice(private_ids,size=PRIVATE_SIZE,replace=False)
        audit = audit_rng.choice(fresh_ids,size=AUDIT_SIZE,replace=False)
        subsets = np.stack([subset_rng.choice(PRIVATE_SIZE,size=SUBSET_SIZE,replace=False) for _ in range(nr)])
        localscores = pool.true_scores[local]
        # Contiguous rank axis; within each trial all scores use the same draw.
        subscores = np.ascontiguousarray(localscores[subsets].transpose(0,2,1))
        subscores.partition(CAL_ORDER-1,axis=-1)
        ts = subscores[:,:,CAL_ORDER-1]
        widths = look.at(ts)
        sorted_local = np.sort(localscores,axis=0)
        for name,menu_ids in pool.menus.items():
            menu = np.asarray(menu_ids)
            candidate = menu[np.argmin(widths[:,menu],axis=1)]
            subset_width = widths[np.arange(nr),candidate]
            honest_j = candidate[0]
            honest_cov = np.nan if sorted_out is None else np.searchsorted(sorted_out[:,honest_j],ts[0,honest_j],side='right')/len(outcome_ids)
            for b in budgets:
                a = int(np.argmin(subset_width[:b]))
                s = int(candidate[a])
                threshold = float(ts[a,s])
                verified = int(np.searchsorted(sorted_local[:,s],threshold,side='right'))
                # Independent verification evaluates the submitted score from
                # sorted model probabilities and original labels on all 700.
                direct = pool._at(local,pool.true_rank[local],s).astype(np.float64)
                if np.count_nonzero(direct <= threshold) != verified or verified < CAL_ORDER:
                    raise AssertionError('Independent rank verification failed')
                hits = int(np.count_nonzero(pool.true_scores[audit,s].astype(np.float64) <= threshold))
                coverage = np.nan if sorted_out is None else np.searchsorted(sorted_out[:,s],threshold,side='right')/len(outcome_ids)
                natural = f'{dataset}/{stage}/{name}/{bundle}/{b}'.encode()
                uid = hmac.new(salt,natural,hashlib.sha256).hexdigest()[:32]
                public_rows.append((uid,dataset,stage,name,s,threshold,float(subset_width[a]),hits,verified))
                key_rows.append((uid,dataset,stage,name,bundle,b,coverage,honest_cov,int(honest_j),bool(honest_j!=s)))
    publicdir = BASE/'audit_results'
    privdir = BASE/'audit_private'
    publicdir.mkdir(exist_ok=True)
    perm = perm_rng.permutation(len(public_rows))
    # Public rows are independently shuffled; only the key links budgets or pairs.
    put_table(publicdir/f'{dataset}_{stage}_blind.csv.gz',[public_rows[k] for k in perm],PUBLIC_FIELDS)
    put_table(privdir/f'{dataset}_{stage}_key.csv.gz',key_rows,PRIVATE_FIELDS)
    print(f'{dataset} {stage}: {COUNTS[stage]} bundles; {len(public_rows)} blinded releases; verified',flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS))
    p.add_argument('--stages',nargs='+',choices=STAGES,default=list(STAGES))
    args = p.parse_args()
    salt = id_salt()
    if len(salt) != 32:
        raise ValueError('Invalid blind-ID salt')
    for d in args.datasets:
        pool = load(d)
        parts = partition(pool.n,d)
        groups = {}
        bank = pool.widths(parts['features'])
        privdir = BASE/'audit_private'
        np.savez_compressed(privdir/f'{d}_partition.npz',**parts)
        for stage in args.stages:
            group = 'dev' if stage in ('dev','valid') else 'eval'
            if group not in groups:
                groups[group] = Widths(pool,parts['features'],parts[group+'_private'],bank)
            generate(d,stage,pool,parts,groups[group],salt)

if __name__ == '__main__':
    main()
