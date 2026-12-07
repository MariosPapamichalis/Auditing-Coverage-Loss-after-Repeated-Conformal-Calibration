"""Paired exploratory comparison of signed loss among releases passed by the fitted monitors."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
base = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(base/'audit_impl'))
from inference import fit_operating_point, alarm_probabilities

def run(dataset):
    folder = base/'hidden'
    cases = pd.read_csv(folder/'private'/f'{dataset}_test_key.csv.gz').merge(
        pd.read_csv(folder/'pred'/f'{dataset}_test.csv.gz'), on='release_id', validate='one_to_one')
    honest = cases[cases.B==1].set_index('bundle').sort_index()
    search = cases[(cases.B==20)&(cases.tau==.25)].set_index('bundle').loc[honest.index]
    cols = ['t25b20_fresh','t25b20_rank']
    controls = honest[cols].to_numpy()
    monitors = search[cols].to_numpy()
    D = 100*(search.oneshot_coverage-search.heldout_coverage).to_numpy()
    def loss_among_passes(sample):
        results=[]
        for j in range(2):
            op=fit_operating_point(controls[sample,j],.05)
            passes=1-alarm_probabilities(monitors[sample,j],op)
            results.append(np.average(D[sample],weights=passes))
        return np.array(results)
    size=len(D); point=loss_among_passes(np.arange(size))
    rng=np.random.default_rng(77029)
    deltas=[np.diff(loss_among_passes(rng.integers(size,size=size)))[0] for _ in range(4000)]
    lo,hi=np.quantile(deltas,[.025,.975])
    return dict(dataset=dataset,fresh=point[0],with_rank=point[1],difference=np.diff(point)[0],low=lo,high=hi)
if __name__=='__main__':
    df=pd.DataFrame([run(d) for d in ['cifar','imagenet']])
    df.to_csv(Path(__file__).with_name('results.csv'),index=False); print(df.to_string(index=False))
