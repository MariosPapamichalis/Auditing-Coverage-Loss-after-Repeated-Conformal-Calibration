from pathlib import Path
import sys,numpy as np
from types import SimpleNamespace
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'engine'))
import audit
class FeatureGame(audit.Game):
    def __init__(self,args):
        super().__init__(args)
        self.family=np.repeat(np.arange(5,dtype=np.int32),256)
        self.feature_risk=np.load(args.data)['feature_risk']
    def coordinates(self,ids,ranks,pars,mode):
        oracle=self.risk
        try:
            self.risk=self.feature_risk
            return super().coordinates(ids,ranks,pars,mode)
        finally:
            self.risk=oracle
def cfg(file):
    return SimpleNamespace(data=HERE/file,N=160,n=96,k=91,B=20,threads=2,design='shared')
