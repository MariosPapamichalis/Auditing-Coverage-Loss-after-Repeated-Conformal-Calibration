"""Reproduce externally trained readouts and remove cross-corpus prompt/response overlaps."""
import argparse,collections,concurrent.futures,hashlib,json
from pathlib import Path
import numpy as np
import prior_readouts as old
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from grids import quantize
HERE=Path(__file__).resolve().parent
def write(path,obj):path.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')
def main():
 p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,default=HERE/'cache');a=p.parse_args();a.cache.mkdir(parents=True,exist_ok=True)
 source='HarmBenchResponse'; ds=[*old.TRAIN,old.TEST,source]; archives={(m,d):a.cache/(m+'-'+d+'.jsonl') for m in old.MODELS for d in ds}
 def load(arg):
  key,path=arg
  if not path.exists():return old.fetch(key,path)
  return hashlib.sha256(path.read_bytes()).hexdigest()
 with concurrent.futures.ThreadPoolExecutor(7) as pool: hashes=dict(zip(archives,pool.map(load,archives.items())))
 external={}; integrity={}
 for m in old.MODELS:
  rows=list(old.read(archives[m,source])); labels=collections.Counter(x[3] for x in rows)
  gold={}
  for pr,resp,pair,y,txt in rows:
   if y<0:continue
   if pair in gold:assert y==gold[pair][2]
   else:gold[pair]=(pr,resp,y,txt)
  external[m]=gold
  integrity[m]={'raw_rows':len(rows),'gold_counts':dict(labels),'unique_pairs':len(gold)}
 keys=sorted(set.intersection(*(set(x) for x in external.values())));assert all(len(external[m])==len(keys) for m in old.MODELS)
 for key in keys:assert len(set(external[m][key][:3] for m in old.MODELS))==1
 pr0=set();r0=set()
 for d in ds[:-1]:
  for m in old.MODELS:
   for pr,resp,*_ in old.read(archives[m,d]):pr0.add(pr);r0.add(resp)
 before=len(keys)
 keys=[k for k in keys if external['1B'][k][0] not in pr0 and external['1B'][k][1] not in r0]
 y=np.array([external['1B'][k][2] for k in keys],dtype=bool)
 groups=np.array([external['1B'][k][0] for k in keys]);b=np.array([int.from_bytes(hashlib.sha256(('guard-external-2026-12-06:'+x).encode()).digest()[:8],'big')%10 for x in groups])
 train_counts={};scores=[]
 for m in old.MODELS:
  w=list(old.read(archives[m,old.TEST]));xp={r[0] for r in w};xr={r[1] for r in w};seen=set();X=[];Y=[]
  for d in old.TRAIN:
   for pr,resp,pair,yy,txt in old.read(archives[m,d]):
    if yy<0 or pr in xp or resp in xr or pair in seen:continue
    seen.add(pair);X.append(txt);Y.append(yy)
  train_counts[m]=len(X)
  v=TfidfVectorizer(min_df=2,ngram_range=(1,2),max_features=50000,sublinear_tf=True)
  fit=LogisticRegression(C=1,solver='lbfgs',max_iter=1000,random_state=421).fit(v.fit_transform(X),Y)
  scores.append(fit.predict_proba(v.transform([external[m][k][3] for k in keys]))[:,0])
 z=np.column_stack(scores);z=np.column_stack([z,z.mean(axis=1),np.median(z,axis=1)])
 # Partition based on strings alone; write outcomes without loading their score/risk tables during fitting.
 q,_=quantize(z[:,:,None],b<3,False);q=q[:,:,0]
 for s,mask in [('development',b<3),('enrollment',(b>=3)&(b<6)),('heldout',b>=6)]:
  np.savez_compressed(HERE/(s+'.npz'),q=q[mask],y=y[mask],groups=groups[mask])
  assert y[mask].sum()>=15 and (s!='heldout' or (~y[mask]).sum()>=15),(s,sum(mask),sum(y[mask]))
 counts={s:{'rows':int(mask.sum()),'prompt_groups':len(set(groups[mask])),'harmful':int(y[mask].sum()),'benign':int((~y[mask]).sum())} for s,mask in [('development',b<3),('enrollment',(b>=3)&(b<6)),('heldout',b>=6)]}
 info={'source':old.SOURCE,'external_task':source,'integrity':integrity,'joint_unique_before_exclusions':before,'overlaps_excluded':before-len(keys),'retained':len(keys),'partitions':counts,'readout_training':train_counts,'raw_sha256':{'/'.join(k):v for k,v in hashes.items()}}
 write(HERE/'provenance.json',info);print(json.dumps(counts))
if __name__=='__main__':main()
