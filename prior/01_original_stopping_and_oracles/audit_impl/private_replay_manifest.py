"""Make a verifier-only manifest without release statuses or outcomes.

Use the local_rows for a release to replay the declared calibration algorithm
with fresh independently chosen random seeds. The original subsample draws and
search budget are withheld. Public feature rows come from each dataset's saved
partition. Release IDs are ordered lexicographically, independent of protocol.
"""
import hashlib
import hmac
import numpy as np

from releases import BASE, DATASETS, STAGES, COUNTS, PRIVATE_SIZE, stream

def main():
    root=BASE/'audit_private'
    salt=(root/'release_id.salt').read_bytes()
    for dataset in DATASETS:
        with np.load(root/f'{dataset}_partition.npz') as parts:
            for stage in STAGES:
                source=parts['dev_private' if stage in ('dev','valid') else 'eval_private']
                rng=stream(dataset,stage,1)
                rows=np.stack([rng.choice(source,size=PRIVATE_SIZE,replace=False)
                               for _ in range(COUNTS[stage])]).astype(np.int32)
                ids=[]; bundles=[]
                for bundle in range(len(rows)):
                    for menu in ('near','diverse'):
                        for b in ((1,) if stage=='reference' else (1,5,20)):
                            msg=f'{dataset}/{stage}/{menu}/{bundle}/{b}'.encode()
                            ids.append(hmac.new(salt,msg,hashlib.sha256).hexdigest()[:32])
                            bundles.append(bundle)
                ids=np.asarray(ids)
                perm=np.argsort(ids)
                np.savez_compressed(root/f'{dataset}_{stage}_replay.npz',
                                   local_rows=rows,release_id=ids[perm],
                                   bundle_index=np.asarray(bundles,dtype=np.int32)[perm])
    print('Wrote 8 private manifests with original local rows; no status or outcome fields')

if __name__=='__main__':
    main()
