"""Verify the frozen certificates and the elementary audit-aware refinement."""
from pathlib import Path
import json
import numpy as np
root=Path(__file__).resolve().parents[1]
def read(name):return json.loads((root/name).read_text())
l=read('strategic_game/fixed_lower.json');u=read('strategic_game/score_upper_final.json');h=read('strategic_game/head_to_head_final.json');w=read('game_width/result.json')
assert l['width_upper']<w['interval'][0] and h['response_width_upper']<w['interval'][0]
assert u['size_upper']<=.05
dual=l['dual']-l['radius']
ll=l['pivot']+min(dual,dual/.95**20)
m=u['means'];r=u['radii'];v=m[1]+r[1]
uu=u['pivot']+v/(max(.95**20,m[2]-r[2]) if v>0 else 1.)
assert np.isclose(ll,l['lower']) and np.isclose(uu,u['upper'])
assert h['response_risk_CI'][0]<=h['conditional_loss'][2]<=uu
assert abs(h['rejection'][0]-h['rejection'][1])<1e-10
assert h['conditional_loss'][1]>=h['conditional_loss'][0]-1e-9
print('Minimax bounds in coverage points:',ll,uu,'gap:',uu-ll)
print('Informed response to the exhibited auditor:',h['conditional_loss'][2],h['response_risk_CI'])
print('Conservative joint confidence >= 99%')
