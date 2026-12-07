"""Lower-quarter gate sensitivity. The generation and scoring steps are separate commands."""
from pathlib import Path
import argparse
import ctypes
import hashlib
import sys

import numpy as np
import pandas as pd
from numpy.ctypeslib import ndpointer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/'audit_impl'))
from releases import partition

GATES = np.array([3, 19, 199])
BUDGETS = (5, 20)
DATASETS = ('cifar', 'imagenet')
NPOOL = 4000


def data(dataset):
    bank = np.load(ROOT / 'hidden' / 'data' / f'{dataset}_lookup.npz')
    scores = bank['true_scores']
    return scores, bank['widths'], bank['menu'], partition(len(scores), dataset)


def generate(dataset):
    scores, widths, menu, parts = data(dataset)
    columns = np.arange(len(menu))
    sample = ctypes.CDLL(str(ROOT/'hidden'/'sample.so')).sample
    array = ndpointer(np.int32, flags='C_CONTIGUOUS')
    sample.argtypes = [ctypes.c_uint64, ctypes.c_int, array, array]
    sample.restype = None
    raw_rng = np.random.default_rng(np.random.SeedSequence([68104517, DATASETS.index(dataset)]))
    gate_rng = np.random.default_rng(np.random.SeedSequence([36380879, DATASETS.index(dataset)]))
    quantile_rows = np.empty((200,len(menu)), dtype=np.int32)
    records = []
    for pool_id in range(NPOOL):
        private = raw_rng.choice(parts['eval_private'], 700, replace=False)
        descending = np.ascontiguousarray(
            np.argsort(scores[private].T, axis=1, kind='stable')[:,::-1], dtype=np.int32)
        found = np.zeros(len(GATES), dtype=bool)
        candidates = []
        for idx in range(20):
            sample(int(gate_rng.bit_generator.random_raw()), 200, descending, quantile_rows)
            global_rows = private[quantile_rows]
            sizes = widths[global_rows, columns]
            winners = sizes.argmin(axis=1)
            chosen_width = sizes[np.arange(200),winners]
            key = gate_rng.random(200)
            smaller = ((chosen_width[1:]<chosen_width[0]) |
                       ((chosen_width[1:]==chosen_width[0]) & (key[1:]<key[0])))
            ranks = 1+np.cumsum(smaller)[GATES-1]
            qualifies = ranks <= (GATES+1)//4
            score = winners[0]
            cutoff = scores[global_rows[0,score],score]
            candidates.append((int(score), float(cutoff), float(chosen_width[0]), qualifies))
            found |= qualifies
            if found.all(): break
        j0,q0,w0,_ = candidates[0]
        for g_idx,g in enumerate(GATES):
            for budget in BUDGETS:
                selected = next((i for i,row in enumerate(candidates[:budget]) if row[3][g_idx]), None)
                spent = budget if selected is None else selected+1
                selected = 0 if selected is None else selected
                j,q,w,_ = candidates[selected]
                records.append((dataset,pool_id,g,budget,j0,q0,w0,j,q,w,spent))
    df = pd.DataFrame(records, columns=['dataset','pool','replays','budget','first_score','first_cutoff',
                      'first_width','score','cutoff','width','attempts_used'])
    path = HERE/f'{dataset}_decisions.csv.gz'
    df.to_csv(path,index=False,compression={'method':'gzip','mtime':0})
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    (HERE/f'{dataset}_decisions.sha256').write_text(f'{digest}  {path.name}\n')


def score(dataset):
    path = HERE/f'{dataset}_decisions.csv.gz'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (HERE/f'{dataset}_decisions.sha256').read_text().split()[0]
    s,w,menu,parts = data(dataset)
    outcomes = np.sort(s[parts['eval_outcomes']],axis=0)
    df = pd.read_csv(path,float_precision='round_trip')
    for prefix in ['', 'first_']:
        cov = np.zeros(len(df))
        for j in range(len(menu)):
            mask = df[prefix+'score'] == j
            cov[mask] = np.searchsorted(outcomes[:,j],df.loc[mask,prefix+'cutoff'],side='right')/len(outcomes)
        df[prefix+'coverage'] = cov
    df['loss_pp'] = 100*(df.first_coverage-df.coverage)
    df['shrink'] = df.first_width-df.width
    df['changed'] = df.first_score!=df.score
    df['ge_2'] = df.loss_pp>=2-1e-10
    records=[]
    for (g,b),cell in df.groupby(['replays','budget']):
        cell=cell.set_index('pool').sort_index()
        ref=df[(df.replays==199)&(df.budget==b)].set_index('pool').sort_index()
        diff=ref.loss_pp-cell.loss_pp
        est=cell.loss_pp.mean(); half=1.96*cell.loss_pp.sem()
        dd=diff.mean(); ddhalf=1.96*diff.sem()
        means=cell[['first_width','width','shrink','changed','ge_2','attempts_used','first_coverage','coverage']].mean().to_dict()
        records.append(dict(dataset=dataset,replays=g,budget=b,loss_pp=est,lo=est-half,hi=est+half,
                            diff_vs_199_pp=dd,diff_lo=dd-ddhalf,diff_hi=dd+ddhalf,
                            computed_attempts=cell.attempts_used.mean()*(g+1),**means))
    ans=pd.DataFrame(records)
    ans.to_csv(HERE/f'{dataset}_results.csv',index=False)
    print(ans.to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['generate','score']);p.add_argument('ds',choices=DATASETS)
    a=p.parse_args();(generate if a.action=='generate' else score)(a.ds)
