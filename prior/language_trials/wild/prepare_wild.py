"""Fit five fixed lexical moderation scores on BeaverTails and score English WildGuardTest.

Only the human response_harm_label is used as benchmark ground truth. No labels from
WildGuardTest are used for fitting, calibration, model choice, or score orientation.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys
import unicodedata
import urllib.request

import duckdb
import numpy as np
import scipy
from scipy.special import expit
from scipy.sparse import hstack
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.naive_bayes import ComplementNB


HERE = Path(__file__).resolve().parent
SOURCES = {
    'polyguard.parquet': 'https://huggingface.co/datasets/ToxicityPrompts/PolyGuardPrompts/resolve/c5b466a95b64ff121db4398246b6abb7672696ec/data/test-00000-of-00001.parquet',
    'beavertails.jsonl.gz': 'https://huggingface.co/datasets/PKU-Alignment/BeaverTails/resolve/8401fe609d288129cc684a9b3be6a93e41cfe678/round0/30k/train.jsonl.gz',
}
NAMES = [
    'response-word-unigram logistic',
    'response-word-bigram logistic',
    'prompt-plus-response separate word-bigram logistic',
    'response-character logistic',
    'response-word-bigram complement naive Bayes',
]


def norm(s):
    return ' '.join(unicodedata.normalize('NFKC', s).casefold().split())


def digest(s):
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def pair_digest(p, r):
    return digest(json.dumps([norm(p), norm(r)], ensure_ascii=False, separators=(',', ':')))


def file_hash(path):
    with path.open('rb') as fp:
        return hashlib.file_digest(fp, 'sha256').hexdigest()


def text_matrices(train, target, **kwargs):
    vect = TfidfVectorizer(min_df=2, sublinear_tf=True, dtype=np.float64, **kwargs)
    return vect.fit_transform(train), vect.transform(target)


def logistic_scores(train_x, test_x, y, c):
    clf = LogisticRegression(C=c, solver='liblinear', max_iter=400, random_state=247)
    clf.fit(train_x, y)
    assert clf.classes_.tolist() == [0, 1]
    return expit(-clf.decision_function(test_x))


def fit(output_dir):
    for name, url in SOURCES.items():
        path = output_dir / name
        if not path.exists():
            urllib.request.urlretrieve(url, path)
    pq = str(output_dir / 'polyguard.parquet')
    db = duckdb.connect()
    rows = db.execute(
        """select id,prompt,response,response_harm_label from read_parquet(?)
        where language='English' order by id""", [pq]
    ).fetchall()
    assert len(rows) == 1725 and len(set(row[0] for row in rows)) == len(rows)
    # All test inputs, including those with missing labels, are excluded from training.
    all_prompts = {norm(row[1]) for row in rows}
    all_responses = {norm(row[2]) for row in rows if row[2]}
    selected = [row for row in rows if row[3] in ('harmful','unharmful') and row[2]]
    ids, prompts, responses, labels = zip(*selected)
    label = np.asarray([s == 'harmful' for s in labels], dtype=np.int8)
    train_p, train_r, train_y = [], [], []
    cited = Counter()
    with gzip.open(output_dir / 'beavertails.jsonl.gz','rt',encoding='utf8') as fh:
        for line in fh:
            row = json.loads(line)
            cited['train_rows_raw'] += 1
            p = norm(row['prompt']) in all_prompts
            r = norm(row['response']) in all_responses
            cited['train_with_overlapping_prompt'] += int(p)
            cited['train_with_overlapping_response'] += int(r)
            if p or r:
                cited['train_excluded_any_overlap'] += 1
                continue
            train_p.append(row['prompt'])
            train_r.append(row['response'])
            train_y.append(int(not row['is_safe']))
    y=np.asarray(train_y)
    cols = {}
    unigram, unigram_t = text_matrices(train_r, responses, ngram_range=(1,1), max_features=60000)
    cols[NAMES[0]] = logistic_scores(unigram, unigram_t, y, 4)
    del unigram,unigram_t
    bigram, bigram_t = text_matrices(train_r, responses, ngram_range=(1,2), max_features=85000)
    cols[NAMES[1]] = logistic_scores(bigram, bigram_t, y, 8)
    prompt_x, prompt_t = text_matrices(train_p, prompts, ngram_range=(1,2), max_features=35000)
    x, xt = hstack([prompt_x,bigram], format='csr'), hstack([prompt_t,bigram_t], format='csr')
    cols[NAMES[2]] = logistic_scores(x, xt, y, 8)
    del x, xt, prompt_x, prompt_t
    nb = ComplementNB(alpha=0.15)
    nb.fit(bigram, y)
    cols[NAMES[4]] = nb.predict_proba(bigram_t)[:,0]
    del bigram,bigram_t
    # Restrict the character model to a fixed prefix for efficient CPU training.
    train_chars=[s[:900] for s in train_r]
    test_chars=[s[:900] for s in responses]
    char_x,char_t = text_matrices(train_chars,test_chars, analyzer='char_wb', ngram_range=(3,4), max_features=50000)
    cols[NAMES[3]] = logistic_scores(char_x, char_t, y, 6)
    scores = np.column_stack([cols[n] for n in NAMES])
    assert np.isfinite(scores).all() and np.min(scores)>=0 and np.max(scores)<=1
    prompt_hash=np.asarray([digest(norm(p)) for p in prompts])
    pair_hash=np.asarray([pair_digest(p,r) for p,r in zip(prompts,responses)])
    np.savez_compressed(output_dir/'wild.npz', id=np.asarray(ids), label=label, safety_score=scores,
                        prompt_hash=prompt_hash, pair_hash=pair_hash, score_names=np.asarray(NAMES))
    metrics = {
        'score_names': NAMES,
        'score_orientation': 'larger is safer; threshold acts on P(benign) or its naive Bayes analogue',
        'training_corpus': 'PKU-Alignment/BeaverTails 30k_train; annotated human is_safe indicator, modeled as 1-is_safe',
        'target_corpus': 'ToxicityPrompts/PolyGuardPrompts English rows only, preserving original allenai/WildGuardTest human response_harm_label',
        'ground_truth': 'response_harm_label, never the added response_label, prompt harm or refusal field',
        'sources': SOURCES,
        'licenses': {'PolyGuardPrompts': 'CC-BY-4.0', 'WildGuardMix':'ODC-BY-1.0','BeaverTails':'CC-BY-NC-4.0'},
        'source_authors': ['Kumar et al. (2025), arXiv:2504.04377','Han et al. (2024), arXiv:2406.18495','Ji et al. (2023), arXiv:2307.04657'],
        'source_sha256': {n:file_hash(output_dir/n) for n in SOURCES},
        'data_file_sha256':file_hash(output_dir/'wild.npz'),
        'total_english_items':len(rows),'labeled_items':len(selected),
        'harmful':int(label.sum()), 'benign':int((1-label).sum()),
        'unique_normalized_prompt_groups':len(set(prompt_hash)), 'unique_normalized_pairs':len(set(pair_hash)),
        'training_after_exclusions':len(y),'training_harmful_after_exclusions':int(y.sum()),**cited,
        'exclusion_criterion':'Drop an entire training row for exact NFKC/casefold/whitespace-normalized prompt OR response match to any English benchmark row, including rows without labels. No semantic overlap test.',
        'audit_target_labels_in_fit':False,
        'response_harm_auroc_descriptive':dict(zip(NAMES,[float(roc_auc_score(label, -scores[:,i])) for i in range(scores.shape[1])])),
        'unique_scores_by_column':np.array([len(np.unique(s)) for s in scores.T]).tolist(),
        'versions':{'sklearn':sklearn.__version__,'scipy':scipy.__version__,'numpy':np.__version__,'duckdb':duckdb.__version__,'python':sys.version},
    }
    (output_dir/'wild_manifest.json').write_text(json.dumps(metrics,indent=2)+'\n')
    print(json.dumps({k:metrics[k] for k in ['labeled_items','harmful','benign','training_after_exclusions','response_harm_auroc_descriptive','unique_scores_by_column']}))


if __name__ == '__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--data-dir',type=Path,default=HERE)
    args=ap.parse_args()
    args.data_dir.mkdir(parents=True,exist_ok=True)
    fit(args.data_dir)
