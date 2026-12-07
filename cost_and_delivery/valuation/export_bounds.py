"""Make the operator calculator's input from the frozen reports. All rates are fractions."""
import csv,json
from pathlib import Path
w=Path(__file__).resolve().parents[1]
bank=json.loads((w/'bank/results.json').read_text())
img=json.loads((w/'imagenetv2/results.json').read_text())
rows=[]
for k,img_key,bank_key,post in [('service','service','priced',''),('plain','plain','_plain','_plain')]:
    for price,x in img['trial'][img_key].items():
        h=img['honest'][img_key];r=x['paired']['value_gain'];y=x['arms']
        rows.append(dict(benchmark='imagenetv2',fit=k,g_pp=price,searched_gain_lo_pp=100*r['lo'],searched_gain_hi_pp=100*r['hi'],
                 honest_flag_difference_lo=h['fresh_minus_rank']['lo'],honest_flag_difference_hi=h['fresh_minus_rank']['hi'],
                 fresh_honest_flag_hi=h['fresh']['hi'],rank_honest_flag_hi=h['rank']['hi'],
                 fresh_searched_flag_hi=y['freshworst']['flag']['hi'],rank_searched_flag_hi=y['rank']['flag']['hi']))
    for price,arms in bank['grid'].items():
        x=arms[bank_key];r=x['gain'];h=bank['honest']
        f,hR=h['fresh'+post],h['rank'+post]
        rows.append(dict(benchmark='bank',fit=k,g_pp=100*float(price),searched_gain_lo_pp=100*r['lo'],searched_gain_hi_pp=100*r['hi'],
                 honest_flag_difference_lo=max(0,f['lo'])-min(1,hR['hi']),honest_flag_difference_hi=min(1,f['hi'])-max(0,hR['lo']),
                 fresh_honest_flag_hi=f['hi'],rank_honest_flag_hi=hR['hi'],
                 fresh_searched_flag_hi=x['fresh']['withholding']['hi'],rank_searched_flag_hi=x['rank']['withholding']['hi']))
with (w/'valuation/bounds.csv').open('w') as o:
    writer=csv.DictWriter(o,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
