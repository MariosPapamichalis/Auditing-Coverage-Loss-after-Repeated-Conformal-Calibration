"""Score the independently committed target-reservoir sensitivity."""
import hashlib,json
import numpy as np
import pandas as pd
from inference import bootstrap_stratum
from releases import BASE,DATASETS

def main():
    out=BASE/'audit_results'; private=BASE/'audit_private'
    meth=['fresh','augmented','width_only','hits_only']
    rec=[]
    for d in DATASETS:
        hashes=json.loads((out/f'{d}_targetsim_commitment.json').read_text())
        for s in ('reference','test'):
            f=out/f'{d}_targetsim_{s}_pred.csv.gz'
            assert hashlib.sha256(f.read_bytes()).hexdigest()==hashes[f.name]
        frames={}
        for s in ('reference','test'):
            pred=pd.read_csv(out/f'{d}_targetsim_{s}_pred.csv.gz')
            key=pd.read_csv(private/f'{d}_{s}_key.csv.gz',usecols=['release_id','menu','bundle','B'])
            frames[s]=pred.merge(key,on=['release_id','menu'],validate='1:1')
        for menu in ('near','diverse'):
            ref=frames['reference'].query('menu==@menu').sort_values('bundle')
            trial=[]
            for b in (1,5,20):
                a=frames['test'].query('menu==@menu and B==@b').sort_values('bundle')
                trial.append(a[meth].to_numpy())
            result=bootstrap_stratum(ref[meth].to_numpy(),np.stack(trial,axis=1),
                n_boot=1000,seed=66710+DATASETS.index(d),resample_reference=True)
            for mode in ['locked','matched']:
                p=result[mode+'_rates']; draws=result[mode+'_draws']
                for idx,b in enumerate((1,5,20)):
                    row={'dataset':d,'menu':menu,'point':mode,'B':b}
                    for jj,m in enumerate(meth):
                        row[m]=p[idx,jj]
                    gap=draws[:,idx,1]-draws[:,idx,0]
                    row['gain']=p[idx,1]-p[idx,0]
                    row['lo'],row['hi']=np.quantile(gap,[.025,.975])
                    rec.append(row)
    tab=pd.DataFrame(rec);tab.to_csv(out/'targetsim_sensitivity.csv',index=False)
    print(tab.query('B==20').to_string(index=False,float_format=lambda x:f'{x:.4f}'))
if __name__=='__main__':main()
