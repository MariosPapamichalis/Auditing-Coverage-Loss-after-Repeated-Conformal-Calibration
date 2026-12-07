"""Service gain for a mixture of honest and searched submissions at an always-paid verification fee."""
import json
from pathlib import Path
D=Path(__file__).resolve().parent
q=json.loads((D/'results.json').read_text()); d=.01;v=.0001;out={}
for name,suffix in [('priced',''),('_plain','_plain')]:
    c=q['grid']['0.01'][name]; hf=q['honest']['fresh'+suffix]; hr=q['honest']['rank'+suffix]
    gain_s=c['gain']
    # Bounds from simultaneous component endpoints retain their original coverage.
    gain_h={'mean':d*(hf['mean']-hr['mean']),'lo':d*(max(0,hf['lo'])-min(1,hr['hi'])),'hi':d*(min(1,hf['hi'])-max(0,hr['lo']))}
    x={}
    for pi in [.1,.5,1.]:
        entry={k:pi*gain_s[k]+(1-pi)*gain_h[k] for k in ['mean','lo','hi']}
        entry['net_lower']=entry['lo']-v
        entry['net_upper']=entry['hi']-v
        entry['net_mean']=entry['mean']-v
        for mode,fpr in [('fresh',hf),('rank',hr)]: entry[mode+'_delivery_lower']=pi*c[mode]['timely_delivery_lower']+(1-pi)*(1-fpr['hi'])
        x[str(pi)]=entry
    x['sufficient_search_fraction']=(v-gain_h['lo'])/(gain_s['lo']-gain_h['lo'])
    x['point_search_fraction']=(v-gain_h['mean'])/(gain_s['mean']-gain_h['mean'])
    out[name]=x
(D/'break_even.json').write_text(json.dumps(out,indent=2)+'\n')
