"""Check the archived Monte Carlo summaries against the frozen quantitative decision."""
from pathlib import Path
import json,hashlib
import numpy as np
base=Path(__file__).resolve().parent
def read(name):return json.loads((base/name).read_text())
def sha(name):return hashlib.sha256((base/name).read_bytes()).hexdigest()
assert sha('delivery/ImageNet_Transfer_Freeze.md')=='68ed6da49682c00a7e3aa3a627c69e9851291d1f3a3b9b0863d50ffe8d55c07b'
assert sha('../strategic_game/score_auditor.npz')=='8ae7e83f0d412e849c907f238207b0e2e60c80283b848e70ad52f9ad49afcebe'
assert sha('../strategic_game/shadow_score.npz')=='e63fe37a62d4213502439f1eb9c83c4bd86826b8eadfc803a5da76c88f6797c3'
primary=read('primary_result.json')
for k in ('oracle','practical'):
 d=primary[k];m=np.array(d['means']);v=np.array(d['variances']);rad=np.array(d['radii'])
 assert np.isclose(d['passing_loss'],d['first_coverage_on_passes']-d['published_coverage_on_passes'])
 assert np.isclose(d['passing_loss'],1.95+m[1]/m[0]);assert np.isclose(d['pass_probability'],m[0])
 assert np.allclose(rad,np.sqrt(2*np.log(4000)*v/1000000)+7*np.array([1,200,1000,100,100,200,1])*np.log(4000)/(3*999999))
 ll=m[1]-rad[1];uu=m[1]+rad[1];den=np.array([m[0]-rad[0],m[0]+rad[0]])
 assert np.allclose(d['passing_loss_ci'],[1.95+min(ll/den),1.95+max(uu/den)])
assert 1<primary['oracle']['passing_loss_ci'][0]<primary['oracle']['passing_loss_ci'][1]<1.8408
assert primary['oracle']['width_ci'][1]>primary['comparator_width_ci'][0]
assert read('lower_outputs/width_support.json')['all_mean_widths_certifiably_feasible']
assert np.isclose(read('duplicate_result.json')['original_passing_loss'],primary['oracle']['passing_loss'])
print('Verified the frozen numerical miss, the one-point loss result and width sensitivity.')
lower=read('lower_outputs/certificate.json')
u=read('upper_precision_result.json')
assert 1.55<lower['lower']<1.56
assert u['interpolated_upper_pp']<1.8408093748831909
assert sha('upper_precision_plan.md')==u['plan_sha256']
print('Verified the post-primary precision receipt and the direction of minimax separation.')
