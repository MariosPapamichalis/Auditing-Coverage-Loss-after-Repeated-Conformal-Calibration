"""Independent direct bound with variance envelope on 14 million complete pairs."""
import json
from pathlib import Path
import numpy as np
from sim import Simulator
from dual_bound import streaming_certificate

N=14_000_000
SEED=69_091_333
HERE=Path(__file__).resolve().parent

class Stream:
    """Rebuild bundles on request without having to archive or allocate the full stream."""
    def __init__(self,simulator):
        self.simulator=simulator
    def __len__(self):
        return N
    def __getitem__(self,slice_):
        return self.simulator.draw(min(N,slice_.stop)-slice_.start,SEED,threads=2,offset=slice_.start)

if __name__=='__main__':
    s=Simulator()
    folder=HERE/'baseline_outputs'
    result=json.loads((folder/'result.json').read_text())['finite']
    with np.load(folder/'rank_flags.npz') as b:
        lo,hi=b['finite_lower'],b['finite_upper']
    rr=[result['risk_lower'],result['risk_upper']]
    cert=streaming_certificate(Stream(s),s.coverage,.938,2.30,lo,hi,rr)
    cert.update(seed=SEED,baseline_rr=rr)
    (HERE/'paired_result.json').write_text(json.dumps(cert,indent=2)+'\n')
    print(json.dumps(cert,indent=2))
