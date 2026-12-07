"""Price the frozen benchmark audits at an available delay price and search prevalence."""
import argparse
import csv
from decimal import Decimal
from pathlib import Path

def read_cell(path, benchmark, price, fit):
    with path.open() as stream:
        rows = [r for r in csv.DictReader(stream) if r['benchmark']==benchmark
                and r['fit']==fit and Decimal(r['g_pp'])==price]
    if len(rows)!=1:
        raise ValueError('Choose one of the pre-evaluated prices for this benchmark. Recompute the analyst response for a new delay price.')
    return {k:Decimal(v) for k,v in rows[0].items() if k not in ('benchmark','fit')}

def value(cell, prevalence, fee, delivery):
    one = Decimal(1)
    if not 0 <= prevalence <= 1 or not 0 <= delivery <= 1 or fee < 0:
        raise ValueError('Prevalence and delivery must be probabilities, and the verification fee must be nonnegative.')
    honest = one - prevalence
    cap = prevalence*cell['searched_gain_lo_pp'] + honest*cell['g_pp']*cell['honest_flag_difference_lo']
    cap_upper = prevalence*cell['searched_gain_hi_pp'] + honest*cell['g_pp']*cell['honest_flag_difference_hi']
    def minimum_delivery(j):
        return one - prevalence*cell[j+'_searched_flag_hi'] - honest*cell[j+'_honest_flag_hi']
    fresh_delivery=minimum_delivery('fresh')
    rank_delivery=minimum_delivery('rank')
    return dict(break_even_lower_pp=cap, break_even_upper_pp=cap_upper, net_lower_pp=cap-fee, net_upper_pp=cap_upper-fee, fresh_delivery_lower=fresh_delivery,
                rank_delivery_lower=rank_delivery, joint_success=cap>fee and min(fresh_delivery,rank_delivery)>=delivery)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('benchmark',choices=['bank','imagenetv2'])
    p.add_argument('--fit',choices=['service','plain'],default='service')
    p.add_argument('--g',type=Decimal,default=Decimal(1),help='Incremental delay cost in error percentage points per delayed release')
    p.add_argument('--fee',type=Decimal,default=Decimal('.01'),help='Incremental rank fee per submission in error percentage points')
    p.add_argument('--prevalence',type=Decimal,default=Decimal(1),help='Externally specified probability a release is searched')
    p.add_argument('--delivery',type=Decimal,default=Decimal('.80'),help='Minimum immediate-delivery probability')
    p.add_argument('--bounds',type=Path,default=Path(__file__).with_name('bounds.csv'))
    a=p.parse_args()
    for k,v in value(read_cell(a.bounds,a.benchmark,a.g,a.fit),a.prevalence,a.fee,a.delivery).items(): print(k,v)
