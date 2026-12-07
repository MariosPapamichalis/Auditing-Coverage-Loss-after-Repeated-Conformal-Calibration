"""Secondary precision follow-up to the already-completed frozen transfer test."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import imagenet_transfer.upper as upper
from imagenet_transfer.study import flags, load_problem, phi_oracle


def main():
    upper.SEED = 5829657313
    upper.NUM_BUNDLES = 2_000_000
    upper.NUM_HONEST = 2_000_000
    upper.PIVOTS = np.array([1.82,1.85])
    upper.DELTA = 0.002
    directory = ROOT/'imagenet_transfer'
    plan = directory/'upper_precision_plan.md'
    digest = hashlib.sha256(plan.read_bytes()).hexdigest()
    assert digest == (directory/'upper_precision_plan.sha256').read_text().split()[0]
    s, _, cov = load_problem()
    auditor = phi_oracle()
    threshold = json.loads((directory/'calibration.json').read_text())['oracle']

    def reject(ids, ranks):
        return np.clip(flags(auditor, ids, ranks, cov[ids], s.nrows)-threshold, 0., 1.)

    result = upper.certificate(s, cov, reject, threads=3)
    result['plan_sha256']=digest
    (directory/'upper_precision_result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
