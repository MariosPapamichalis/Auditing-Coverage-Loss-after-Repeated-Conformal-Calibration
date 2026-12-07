"""Assemble original ImageNet-1k scores for the baseline comparison described in Appendix F.1."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import tempfile
import urllib.request

import numpy as np

COMMIT = '5392f6c71473055060be3044becdde1cbc18284d'
REPO = 'cleanlab/label-errors'
FILES = [f'cross_validated_predicted_probabilities/imagenet_val_set_pyx.part{i}_of_4.npy'
         for i in range(1, 5)] + ['original_test_labels/imagenet_val_set_original_labels.npy']


def get_file(rel, cache):
    path = cache / Path(rel).name
    if not path.is_file():
        urllib.request.urlretrieve(f'https://raw.githubusercontent.com/{REPO}/{COMMIT}/{rel}', path)
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as directory:
        cache = args.cache or Path(directory)
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
            files = list(pool.map(lambda rel: get_file(rel, cache), FILES))
        tree_path = args.out / 'source_tree.json'
        if not tree_path.exists():
            urllib.request.urlretrieve(f'https://api.github.com/repos/{REPO}/git/trees/{COMMIT}?recursive=1', tree_path)
        tree = {v['path']:v for v in json.loads(tree_path.read_text())['tree']}
        for rel, path in zip(FILES, files):
            git = hashlib.sha1()
            git.update(f'blob {path.stat().st_size}\0'.encode())
            with path.open('rb') as fh:
                for block in iter(lambda: fh.read(2**20), b''):
                    git.update(block)
            if git.hexdigest() != tree[rel]['sha']:
                raise ValueError(f'Unverified input bytes in {rel}')
        labels = np.load(files[-1], allow_pickle=False).astype('int64')
        if labels.shape != (50000,) or not np.all(np.bincount(labels) == 50):
            raise ValueError('Unexpected ImageNet labels')
        np.save(args.out / 'labels.npy', labels)
        output = np.lib.format.open_memmap(args.out / 'logits.npy', mode='w+', dtype='float32', shape=(50000, 1000))
        n_correct = n_in_five = 0
        lo, hi = np.inf, -np.inf
        for i, path in enumerate(files[:-1]):
            a = np.load(path, mmap_mode='r', allow_pickle=False)
            if a.shape != (12500, 1000) or not np.isfinite(a).all():
                raise ValueError(f'Unexpected logits {path.name}')
            start = i*12500
            output[start:start+12500] = a
            lo, hi = min(lo,float(a.min())), max(hi,float(a.max()))
            for j in range(0, 12500, 500):
                rows = a[j:j+500]
                y = labels[start+j:start+j+len(rows)]
                n_correct += np.count_nonzero(rows.argmax(1) == y)
                n_in_five += np.any(np.argpartition(rows,-5,axis=1)[:,-5:] == y[:,None],axis=1).sum()
        output.flush()
        metadata = dict(repository=REPO, commit=COMMIT, files={rel:tree[rel]['sha'] for rel in FILES}, rows=len(labels), classes=1000, examples_per_class=50, top1=n_correct/len(labels), top5=float(n_in_five/len(labels)), logits_min=lo, logits_max=hi, score_type='pre-softmax logits; stored output uses float32')
        (args.out / 'source.json').write_text(json.dumps(metadata,indent=2)+'\n')
        print(json.dumps(metadata))


if __name__ == '__main__':
    main()
