"""Build the test-only CIFAR-100 DenseNet-40 score table from the original logits."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import pickle
import urllib.request

import numpy as np

COMMIT = '91f056361d65b972c9defd7193fe393f3018ebd5'
REPOSITORY = 'markus93/NN_calibration'
RELATIVE = 'logits/probs_densenet40_c100_logits.p'
URL = f'https://media.githubusercontent.com/media/{REPOSITORY}/{COMMIT}/{RELATIVE}'
SOURCE_HASH = '1af41c11e73417d4c9d30209863cbf025ea94057b520c45056e645ba2c27cd91'
DIRECTORY = Path(__file__).resolve().parent
class NumpyArrayUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {('numpy.core.multiarray', '_reconstruct'): np._core.multiarray._reconstruct,
                   ('numpy', 'dtype'): np.dtype, ('numpy', 'ndarray'): np.ndarray}
        return allowed[(module, name)]

def main():
    args = argparse.ArgumentParser(__doc__)
    args.add_argument('--cache', type=Path, help='Optional local copy of the original verified pickle')
    props = args.parse_args()
    if props.cache:
        raw = props.cache.read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=90) as reply:
            raw = reply.read()
    if sha256(raw).hexdigest() != SOURCE_HASH:
        raise ValueError('The source pickle failed its SHA-256 check')
    validation, test = NumpyArrayUnpickler(io.BytesIO(raw)).load()
    logits, labels = test
    labels = labels.reshape(-1)
    assert logits.shape == (10_000, 100) and np.array_equal(np.unique(labels), np.arange(100))
    assert validation[0].shape == (5_000, 100) and np.isfinite(logits).all()
    logit64 = np.asarray(logits, dtype=np.float64)
    weights = np.exp(logit64 - logit64.max(axis=1, keepdims=True))
    probs = (weights / weights.sum(axis=1, keepdims=True)).astype(np.float32)
    assert np.allclose(probs.sum(1), 1) and np.array_equal(probs.argmax(1), logits.argmax(1))
    dest = DIRECTORY/'scores.npz'
    np.savez_compressed(dest, probs=probs, labels=labels, logits=logits)
    report = {'dataset': 'CIFAR-100', 'classifier': 'DenseNet-40', 'source_commit': COMMIT,
              'source': URL, 'upstream_sha256': SOURCE_HASH, 'source_size': len(raw),
              'included_split': 'test', 'included_n': len(labels), 'excluded_validation_n': len(validation[1]),
              'n_classes': probs.shape[1], 'top1_accuracy': float(np.mean(probs.argmax(1)==labels)),
              'array_format': 'NumPy npz, probs are row-softmax(float64(logits)) cast to float32',
              'probabilities_sha256': sha256(probs.tobytes()).hexdigest(),
              'labels_sha256': sha256(labels.tobytes()).hexdigest(),
              'citation': 'Kull et al., Beyond temperature scaling: Obtaining well-calibrated multiclass probabilities with Dirichlet calibration, NeurIPS 2019'}
    (DIRECTORY/'source.json').write_text(json.dumps(report, indent=2)+'\n')
    print(dest, report['top1_accuracy'])

if __name__ == '__main__':
    main()
