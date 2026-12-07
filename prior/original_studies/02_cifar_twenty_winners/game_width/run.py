"""Compute a nonasymptotic confidence bound for the width of the original comparator."""
import json
from pathlib import Path
import sys
import math
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'oracle_harm'))
from sim import Simulator
n = 500000
delta = 0.001
seed = 0x9B004891
s = Simulator()
widths = np.empty(n)
for start in range(0,n,10000):
    batch = s.draw(10000,seed,threads=2,offset=start)
    widths[start:start+10000] = s.width[batch[:,2]]
mean = float(np.mean(widths))
var = float(np.var(widths,ddof=1))
log = math.log(4/delta)
widthmax = float(np.max(s.width) - np.min(s.width))
radius = math.sqrt(2*var*log/n) + 7*widthmax*log/(3*(n-1))
result=dict(n=n,seed=seed,delta=delta,mean=mean,var=var,range=widthmax,empirical_bernstein_radius=radius,interval=[mean-radius,mean+radius])
(ROOT/'game_width'/'result.json').write_text(json.dumps(result,indent=2)+'\n')
print(result)
