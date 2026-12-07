"""Time warm file-cache opening and decompression of the two replay lookup arrays."""
from pathlib import Path
import json
import time
import numpy as np

root=Path(__file__).resolve().parents[1]
result={}
for dataset in ('cifar100','imagenet'):
    path=root/'prospective/runs'/dataset/'bank.npz'
    times=[]
    for rep in range(32):
        start=time.perf_counter_ns()
        with np.load(path) as archive:
            scores=archive['eval_scores']
            widths=archive['eval_widths']
        elapsed=time.perf_counter_ns()-start
        assert scores.shape==widths.shape
        if rep:
            times.append(elapsed/1e6)
    result[dataset]=dict(n=len(times),median_ms=float(np.median(times)),p10_p90_ms=np.quantile(times,[.1,.9]).tolist(),measurements_ms=times)
(root/'seed_replay/prep_load.json').write_text(json.dumps(result,indent=2))
print({d:x['median_ms'] for d,x in result.items()})
