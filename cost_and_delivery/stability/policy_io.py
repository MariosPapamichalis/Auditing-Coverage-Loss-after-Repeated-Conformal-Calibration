import hashlib
import json
import numpy as np

def read_policy(root,tag):
    if tag=="bank":
        name="fitted.npz"
        seal=json.loads((root/"SEAL.json").read_text())
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==seal["record"][name]
        keys={r:r for r in ("fresh","rank")}
    else:
        name="policies.npz"
        seal=json.loads((root/"seal.json").read_text())
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==seal["sources"][name]
        keys={r:r+"_service" for r in ("fresh","rank")}
    pars={r:{k:np.asarray(v) for k,v in seal["pars"].items()} for r in keys}
    with np.load(root/name) as f:
        return pars,{r:f[key] for r,key in keys.items()}
