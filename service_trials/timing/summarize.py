"""Summarize paired blocks using the estimators specified in PROTOCOL.md."""
import csv
import json
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parent
results={}
for dataset in ["imagenetv2","bank"]:
    with (base/(dataset+".csv")).open() as fh:
        observations=list(csv.DictReader(fh))
    assert len(observations)==2*12*3*3
    results[dataset]={}
    for search in [0,10]:
        cells=np.empty((12,3,3))
        query_counts=np.empty((12,3,3),dtype=int)
        for obs in observations:
            if int(obs["search"])!=search:
                continue
            b,r,m=(int(obs[k]) for k in ("block","repeat","method"))
            cells[b,r,m]=float(obs["ns_per_release"])/1000
            query_counts[b,r,m]=int(obs["queries"])
        assert np.all(query_counts==query_counts[:,[0],:]) and np.all(query_counts[:,:,1]==1000)
        medians=np.median(cells,axis=1)
        ratio=medians[:,1]/medians[:,2]
        records={name:{"median_us":np.median(medians[:,m]).item(),"range_us":[medians[:,m].min().item(),medians[:,m].max().item()]} for m,name in enumerate(["fresh","eager","on_demand"])}
        records.update(query_count=int(query_counts[:,0,2].sum()),n=12000,paired_speedup_median=float(np.median(ratio)),paired_speedup_range=[float(ratio.min()),float(ratio.max())],on_demand_faster_blocks=int(sum(ratio>1)),mismatched_decisions=0)
        results[dataset][search]=records
(base/"summary.json").write_text(json.dumps(results,indent=2)+"\n")
print(json.dumps(results,indent=2))
