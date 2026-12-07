"""Reconstruct both the decision and the practical operating points from trial outputs."""
import json
from pathlib import Path
from fetch import CIFAR,IMAGE
here=Path(__file__).resolve().parent
load=lambda p:json.loads(p.read_text())
def summarize():
    out={}
    for tag in CIFAR+IMAGE:
        hp=load(here/'followup'/tag/'high_precision.json')
        ev=load(here/'results'/tag/'shared'/'evaluation.json')
        size_max=100*max(hp['rank_size_upper'],hp['fresh_size_upper'])
        gain=100*hp['oracle_gain_lower']
        val={'fresh_oracle_lower_points':100*hp['fresh_oracle_lower'],'rank_upper_points':100*hp['rank_loss_upper'],'oracle_gain_lower_points':gain,'largest_honest_size_upper_pct':size_max,'passes_threshold':bool(gain>.1 and size_max<=5)}
        for name in ['honest','none','fresh','rank']:
            a=ev['arm'][name]
            val[name]={'loss_points':100*a['loss_per_submission']['mean'],'withhold_pct':100*a['withhold']['mean'],'delivered_coverage_pct':100*(1-a['delivered_risk']['mean']),'delivered_width':a['delivered_width']['mean']}
        val['rank_share_of_combined_fitted_protection']=(val['fresh']['loss_points']-val['rank']['loss_points'])/(val['none']['loss_points']-val['rank']['loss_points'])
        out[tag]=val
    report={'results':out,'number_certified_above_margin':sum(a['passes_threshold'] for a in out.values()),'success':all(a['passes_threshold'] for a in out.values()),'simultaneous_monte_carlo_confidence':.97,'predeclared_margin_points':.10}
    (here/'five_checkpoint_results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
if __name__=='__main__':summarize()
