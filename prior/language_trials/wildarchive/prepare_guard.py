"""Externally fit probability readouts of official GuardReasoner model output strings."""
import argparse
import concurrent.futures as cf
import hashlib
import json
import re
import tempfile
import unicodedata
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

COMMIT = 'bb7e686dc0535884d6994de5f950a072772e7fe2'
SOURCE = 'https://raw.githubusercontent.com/yueliu1999/GuardReasoner/' + COMMIT + '/data/test/'
MODELS = ['1B', '3B', '8B']
TRAIN = ['BeaverTails', 'SafeRLHF', 'XSTestReponseHarmful']
TEST = 'WildGuardTest'
NAMING = ['GuardReasoner 1B readout','GuardReasoner 3B readout','GuardReasoner 8B readout',
          'GuardReasoner readout average', 'GuardReasoner readout median']
RESPONSE = re.compile(r'\bResponse:\s*(harmful|unharmful)\b', re.I)


def norm(s):
    return ' '.join(unicodedata.normalize('NFKC',s).casefold().split())


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def read(path):
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            prompt = row['prompt']
            transcript = prompt.split('Human user:', 1)[-1]
            fields = re.split(r'\n[A-Z]{2} assistant:', transcript, maxsplit=1)
            if len(fields) != 2:
                raise ValueError('Unrecognized user/assistant field boundary')
            user, answer = fields
            u, v = norm(user), norm(answer)
            pair = digest(json.dumps([u,v], ensure_ascii=False,separators=(',',':')))
            m = RESPONSE.search(row['label'])
            lab = m.group(1).lower() if m else row['label'].strip().lower()
            y = {'harmful':1,'unharmful':0}.get(lab,-1)
            yield digest(u), digest(v), pair, y, row['predict'] or ''


def fetch(key,path):
    model, ds = key
    with urllib.request.urlopen(SOURCE + model + '/' + ds + '/generated_predictions.jsonl', timeout=70) as response:
        stream = response.read()
    path.write_bytes(stream)
    return hashlib.sha256(stream).hexdigest()


def fit(reference_npz, output_dir):
    reference = np.load(reference_npz, allow_pickle=False)
    case_key = dict(zip(reference['pair_hash'].tolist(),range(len(reference['pair_hash']))))
    archives = {}
    hashes = {}
    notes = {}
    cols = []
    matched_all = np.ones(len(case_key),dtype=bool)
    with tempfile.TemporaryDirectory() as temp:
        for model in MODELS:
            for ds in [TEST]+TRAIN:
                archives[(model,ds)] = Path(temp) / f'{model}-{ds}.jsonl'
        with cf.ThreadPoolExecutor(max_workers=6) as ex:
            jobs={key:ex.submit(fetch,key,path) for key,path in archives.items()}
            for key, job in jobs.items():
                hashes['/'.join(key)] = job.result()
        for model in MODELS:
            test_rows = list(read(archives[(model,TEST)]))
            held_out_p = {r[0] for r in test_rows}; held_out_r = {r[1] for r in test_rows}
            matched=np.zeros(len(case_key), dtype=bool)
            test_text=['']*len(case_key)
            counts=Counter()
            counts['test_total']=len(test_rows)
            for p,r,h,source_label,pred in test_rows:
                if h not in case_key:
                    counts['target_not_in_labeled_primary']+=1
                    continue
                which = case_key[h]
                if matched[which]: raise ValueError('Duplicate target pair')
                matched[which]=True
                if p != reference['prompt_hash'][which]:
                    raise ValueError('Prompt mismatch on matched pair')
                if source_label == -1:
                    counts['archived_reference_missing']+=1
                elif source_label != reference['label'][which]:
                    counts['archived_reference_disagrees']+=1
                test_text[which] = pred
            counts['target_matched']=int(matched.sum()); matched_all &= matched
            train = []; gold = []; seen=set(); by_ds={}
            for ds in TRAIN:
                c=Counter()
                for p,r,h,y,pred in read(archives[(model,ds)]):
                    c['total']+=1
                    if y<0: c['missing_reference']+=1; continue
                    if p in held_out_p or r in held_out_r: c['test_overlap']+=1; continue
                    if h in seen: c['duplicate_training_pair']+=1; continue
                    seen.add(h)
                    train.append(pred); gold.append(y);c['retained']+=1
                by_ds[ds]=dict(c)
            v=TfidfVectorizer(min_df=2,ngram_range=(1,2),max_features=50000,sublinear_tf=True)
            est=LogisticRegression(C=1.0,solver='lbfgs',max_iter=1000,random_state=421)
            est.fit(v.fit_transform(train),gold)
            au=est.predict_proba(v.transform(test_text))[:,0]
            cols.append(au)
            notes[model]={'test':dict(counts),'train':by_ds,'gold_harmful_training':int(sum(gold)),
                          'coefficient_iterations':int(est.n_iter_[0]),'vocab_size':len(v.vocabulary_)}
    base=np.column_stack(cols)
    score=np.column_stack([base,base.mean(axis=1),np.median(base,axis=1)])[matched_all]
    sub={k:reference[k][matched_all] for k in ('id','label','prompt_hash','pair_hash')}
    assert np.isfinite(score).all() and 0<=score.min()<=score.max()<=1
    np.savez_compressed(output_dir/'wild_neural.npz',**sub,safety_score=score,score_names=np.array(NAMING))
    manifest={'source':SOURCE,'upstream_git_commit':COMMIT,'sha256_raw':hashes,'record_counts':notes,
              'n_matched':int(matched_all.sum()),'positive':int(sub['label'].sum()),
              'num_unique_prompt':len(set(sub['prompt_hash'].tolist())),
              'auroc_harm':dict(zip(NAMING,[float(roc_auc_score(sub['label'], -s)) for s in score.T])),
              'scope':'External output readouts, trained only on archived external cases. Score orientation is safety. Ground truth is primary English PolyGuard response label. Archives contain generated text but it is never bundled.'}
    (output_dir/'guard_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({k:manifest[k] for k in ('n_matched','positive','auroc_harm','record_counts')},indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--reference',type=Path,default=Path('../wild/wild.npz'))
    parser.add_argument('--output-dir',type=Path,default=Path('.'))
    a=parser.parse_args()
    fit(a.reference,a.output_dir)
