"""Generate the announced table, plus a mixture calculation with the honest reference."""
from pathlib import Path
import json,csv,math
root=Path(__file__).resolve().parent
x=json.loads((root/'results.json').read_text());fields=[]
for typ,rows in x['trial'].items():
    h=x['honest'][typ]
    for g, z in rows.items():
        arms=z['arms']; gain=z['paired']['value_gain']
        for pi in [0.,.1,.5,1.]:
            lower = pi*gain['lo']*100 + (1-pi)*float(g)*h['fresh_minus_rank']['lo']
            upper = pi*gain['hi']*100 + (1-pi)*float(g)*h['fresh_minus_rank']['hi']
            reachF=1-(pi*arms['freshworst']['flag']['hi']+(1-pi)*h['fresh']['hi'])
            reachR=1-(pi*arms['rank']['flag']['hi']+(1-pi)*h['rank']['hi'])
            fields.append(dict(fit=typ,delay_pp=g,search_fraction=pi,
                break_even_lower_pp=lower,break_even_upper_pp=upper,
                net_lower_pp_v_0_01=lower-.01,immediate_fresh_lower=reachF,immediate_rank_lower=reachR,
                meets=(lower>.01 and min(reachF,reachR)>=.8)))
with (root/'mixtures.csv').open('w') as f:
    cr=csv.DictWriter(f,fields[0]);cr.writeheader();cr.writerows(fields)
for key in ('plain','service'):
 for c,z in x['trial'][key].items():
    a,b=z['arms']['fresh'],z['arms']['rank'];paired=z['paired'];gain=paired['value_gain'];print(key,c,'gain L/M/U',*[round(100*gain[k],4) for k in ('lo','mean','hi')], 'hold F/R',*[round(j['flag']['mean']*100,3) for j in (a,b)],'F/R delivered cov',*[round(j['delivered_cov']*100,3) for j in (a,b)],'width',*[round(j['delivered_width'],3) for j in (a,b)],'F/R harm',*[round(j['physical_harm']*100,3) for j in (a,b)],'met',z['passes_at_fixed_fee_and_rate'])
print('mixtures',*[l for l in fields if l['fit']=='service' and l['delay_pp']=='1'],sep='\n')
