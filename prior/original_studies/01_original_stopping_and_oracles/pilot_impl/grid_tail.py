"""Attribute the observed mean size to trials that crossed the 90% public grid point."""
import sys
import json
import numpy as np
from run_pilot import OUT, LEVELS, Outcome, build_curves, dump, load_pool, local_samples, partition, Rules
def run(d):
    p=load_pool(d); parts=partition(p.n,d); local=local_samples(p,parts,'eval',d); out=Outcome(p,parts['eval_out'])
    ref=p.widths(parts['features'])
    anchors=np.repeat(np.sort(p.true_scores[local['pilots']],axis=1)[:,359,:],local['pairs']*2,axis=0)
    locks=json.loads((OUT/f'{d}_locked.json').read_text()); result={}
    for menu in ('near','diverse'):
        cfg=locks[menu]['replicable']; t=json.loads((OUT/f'{d}_{menu}_matched.json').read_text())['table']['replicable']
        curves=build_curves(p,ref,local,menu); rule=curves[cfg['key']]; mass=sabove=sbelow=0.
        for weight,prob in zip([1-t['fraction_upper'],t['fraction_upper']],t['rank_levels']):
            k=np.argmin(abs(LEVELS-prob)); sub=Rules(rule.j[:,k],rule.t[:,k]); _,size=out.evaluate(sub)
            above=sub.t>anchors[np.arange(len(sub.j)),sub.j]
            mass+=weight*above.mean(); sabove+=weight*(size*above).mean(); sbelow+=weight*(size*~above).mean()
        result[menu]=dict(probability_above_pilot_90=mass,mean_size_above=sabove/mass if mass else None,mean_size_at_or_below=sbelow/(1-mass))
    dump(OUT/f'{d}_grid_tail.json',result)
if __name__=='__main__':run(sys.argv[1])
