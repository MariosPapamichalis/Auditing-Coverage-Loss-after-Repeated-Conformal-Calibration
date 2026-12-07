"""Sensitivity calculation for the feasible width of the unchanged lower-bound witness."""
from pathlib import Path
import json,math,numpy as np
base=Path(__file__).resolve().parent
with np.load(base.parent/'prospective/runs/imagenet/bank.npz') as bank:
    s,w=bank['eval_scores'],bank['eval_widths']
    threshold=np.partition(s,-40,axis=0)[-40,:]
    max_by_score=np.array([w[s[:,j]<=threshold[j],j].max() for j in range(5)])
    bound=float(max_by_score.min())
certificate=json.loads((base/'lower_outputs/certificate.json').read_text())
n=certificate['n'];z=math.log(2/certificate['delta_width'])
width_upper=certificate['mean_width']+math.sqrt(2*z*certificate['width_sample_var']/n)+7*bound*z/(3*(n-1))
out=dict(score_maxima=max_by_score.tolist(),uniform_width_max=bound,
         max_width_derivation='The 361st of 400 is the 40th largest, even with ties; each available score cutoff is no greater than the corresponding 40th largest among all eligible rows. Take the minimum of these per-score width maxima across the menu.',
         witness_width_upper=float(width_upper),inference='post-freeze analytic sensitivity on same moments, primary nominal [0,1000] retained')
# The primary two-sided intervals use log(4/.001) in study.summarize.
# Removing the old range term from their archived radius preserves the identical
# empirical standard-deviation term; no fresh draws or optimizer are involved.
primary=json.loads((base/'primary_result.json').read_text())
zp=math.log(4/.001)
def tighten(mean,ci,n):
    old_radius=(ci[1]-ci[0])/2
    new_radius=old_radius-7*(1000-bound)*zp/(3*(n-1))
    assert new_radius>0
    return [float(mean-new_radius),float(mean+new_radius)]
out['original_search_mean_width_CI']=tighten(primary['comparator_width'], primary['comparator_width_ci'],300000)
for instrument in ('oracle','practical'):
    r=primary[instrument]
    out[instrument+'_mean_width_CI']=tighten(r['width'],r['width_ci'],1000000)
out['all_mean_widths_certifiably_feasible']=max(out['witness_width_upper'],
             out['oracle_mean_width_CI'][1],out['practical_mean_width_CI'][1])<=out['original_search_mean_width_CI'][0]
print(out)
(base/'lower_outputs/width_support.json').write_text(json.dumps(out,indent=2)+'\n')
